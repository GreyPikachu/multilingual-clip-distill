#!/usr/bin/env python3
"""
Recall Visual TriKD v2 — CLI для оценки на официальном бенчмарке XTD-10 (1 000 изображений) и 20-фото HD Gallery.

Поддерживает оценку:
1. Чекпоинтов PyTorch RecallStudent (.pt, с автоопределением головы v1 mlp или v2 linear)
2. Квантованных и FP32 моделей ONNX (.onnx) через ONNX Runtime
3. Базовой линии замороженного CLIP Teacher (--eval-clip-teacher)

Формирует структурированный JSON, строго соответствующий схеме XTD10BenchmarkResult.
"""

import os
import sys
import json
import time
import logging
import argparse
import importlib.util
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _load_v2_contract():
    """Загружает модуль контракта Visual TriKD v2 из `.memory_bank/contracts`."""
    contract_path = os.path.join(PROJECT_ROOT, ".memory_bank", "contracts", "visual_trikd_v2_contract.py")
    if os.path.exists(contract_path):
        spec = importlib.util.spec_from_file_location("visual_trikd_v2_contract", contract_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["visual_trikd_v2_contract"] = mod
            spec.loader.exec_module(mod)
            return mod
    return None


_v2_contract = _load_v2_contract()
if _v2_contract is not None:
    XTD10_LANGUAGES = _v2_contract.XTD10_LANGUAGES
    LanguageRetrievalMetrics = _v2_contract.LanguageRetrievalMetrics
    XTD10BenchmarkResult = _v2_contract.XTD10BenchmarkResult
else:
    XTD10_LANGUAGES = ("en", "ru", "es", "it", "pl", "tr", "ko", "zh")

    @dataclass
    class LanguageRetrievalMetrics:  # type: ignore
        """Метрики поиска текст-изображение для одного языка."""

        language: str
        num_queries: int
        num_images: int
        recall_at_1: float
        recall_at_5: float
        recall_at_10: float
        mrr: float
        mean_diag_cos: float
        mean_offdiag_query_cos: float
        mean_cos_with_teacher_en: Optional[float] = None

    @dataclass
    class XTD10BenchmarkResult:  # type: ignore
        """Итоговая структура результатов оценки на XTD-10 и HD Gallery."""

        model_name: str
        checkpoint_tag: str
        total_params: int
        trainable_params: int
        xtd10_by_lang: Dict[str, LanguageRetrievalMetrics]
        gallery_by_lang: Dict[str, LanguageRetrievalMetrics]

try:
    from src.student_model import (
        count_parameters,
        get_student_tokenizer,
        load_student_from_checkpoint,
        safe_torch_load,
        select_device,
    )
    from src.epoch_evaluator import (
        compute_t2i_retrieval_metrics,
        load_gallery_manifest,
        normalize_yo_text,
    )
    from src.export_onnx import encode_onnx_queries
except ImportError:
    from student_model import (
        count_parameters,
        get_student_tokenizer,
        load_student_from_checkpoint,
        safe_torch_load,
        select_device,
    )
    from epoch_evaluator import (
        compute_t2i_retrieval_metrics,
        load_gallery_manifest,
        normalize_yo_text,
    )
    from export_onnx import encode_onnx_queries

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("EvalXTD10")


def _encode_images_with_clip(
    image_paths: Sequence[str],
    clip_model_name: str,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Кодирует список путей к изображениям в L2-нормализованные float32-эмбеддинги [N, 512] через CLIP Vision."""
    from transformers import CLIPProcessor, CLIPVisionModelWithProjection

    processor = CLIPProcessor.from_pretrained(clip_model_name)
    vision_model = CLIPVisionModelWithProjection.from_pretrained(clip_model_name).to(device)
    vision_model.eval()

    embs_list: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            pil_images = []
            for p in batch_paths:
                with Image.open(p) as im:
                    pil_images.append(im.convert("RGB"))
            inputs = processor(images=pil_images, return_tensors="pt").to(device)
            out = vision_model(**inputs)
            normed = F.normalize(out.image_embeds.float(), p=2, dim=-1).cpu()
            embs_list.append(normed)
    return torch.cat(embs_list, dim=0) if embs_list else torch.empty((0, 512), dtype=torch.float32)


def _encode_texts_with_clip(
    texts: Sequence[str],
    clip_model_name: str,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Кодирует тексты через CLIP TextModelWithProjection в L2-нормализованные float32-эмбеддинги [N, 512]."""
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
    text_model = CLIPTextModelWithProjection.from_pretrained(clip_model_name).to(device)
    text_model.eval()

    embs_list: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [t if isinstance(t, str) and t.strip() else " " for t in texts[start : start + batch_size]]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            out = text_model(**inputs)
            normed = F.normalize(out.text_embeds.float(), p=2, dim=-1).cpu()
            embs_list.append(normed)
    return torch.cat(embs_list, dim=0) if embs_list else torch.empty((0, 512), dtype=torch.float32)


def _unwrap_tensor_cache(loaded: Any) -> Optional[torch.Tensor]:
    """Извлекает тензор эмбеддингов из загруженного кеша (.pt) и переводит его в float32 на CPU."""
    if isinstance(loaded, torch.Tensor):
        return loaded.float().cpu()
    if isinstance(loaded, dict):
        for key in ("img_embs", "image_embs", "embeddings", "teacher_en_embs", "text_embs"):
            if key in loaded and isinstance(loaded[key], torch.Tensor):
                return loaded[key].float().cpu()
    return None


def load_xtd10_dataset(
    xtd10_dir: str,
    languages: Sequence[str] = XTD10_LANGUAGES,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    compute_teacher_en_ref: bool = True,
    cache_embeddings: bool = True,
) -> Tuple[torch.Tensor, Dict[str, List[str]], Optional[torch.Tensor]]:
    """
    Загружает официальные эмбеддинги изображений XTD-10 и подписи по языкам.
    При наличии использует кеш `xtd10_clip_vitb32_img_embs.pt`, иначе кодирует JPG-файлы из `XTD10_dataset`.
    """
    if device is None:
        device = torch.device("cpu")

    names_path = os.path.join(xtd10_dir, "test_image_names.txt")
    if not os.path.exists(names_path):
        raise FileNotFoundError(f"XTD-10 image list not found: '{names_path}'")

    with open(names_path, "r", encoding="utf-8") as f:
        image_names = [line.strip() for line in f if line.strip()]
    n_images = len(image_names)
    if n_images == 0:
        raise ValueError(f"XTD-10 image list is empty: '{names_path}'")

    captions_by_lang: Dict[str, List[str]] = {}
    for lang in languages:
        cand_paths = [os.path.join(xtd10_dir, f"captions_{lang}.txt")]
        if lang == "ko":
            cand_paths.append(os.path.join(xtd10_dir, "captions_kr.txt"))
        cap_path = next((p for p in cand_paths if os.path.exists(p)), None)
        if cap_path is None:
            logger.warning("XTD-10 caption file missing for lang '%s' in '%s'; skipping.", lang, xtd10_dir)
            continue
        with open(cap_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\r\n") for line in f]
        while len(lines) > n_images and not lines[-1].strip():
            lines.pop()
        if len(lines) != n_images:
            raise ValueError(
                f"XTD-10 caption count mismatch for '{lang}': {len(lines)} lines vs {n_images} images in '{names_path}'"
            )
        captions_by_lang[lang] = [line.strip() for line in lines]

    if not captions_by_lang:
        raise FileNotFoundError(f"No XTD-10 captions_*.txt files found in '{xtd10_dir}'")

    img_cache_path = os.path.join(xtd10_dir, "xtd10_clip_vitb32_img_embs.pt")
    img_embs: Optional[torch.Tensor] = None
    if os.path.exists(img_cache_path):
        try:
            cached = _unwrap_tensor_cache(safe_torch_load(img_cache_path, map_location="cpu"))
            if cached is not None and cached.shape[0] == n_images:
                img_embs = F.normalize(cached, p=2, dim=-1)
                logger.info("Loaded cached XTD-10 image embeddings: %s (%s)", img_cache_path, tuple(img_embs.shape))
        except Exception as exc:
            logger.warning("Failed loading XTD-10 image cache '%s': %s", img_cache_path, exc)

    if img_embs is None:
        img_paths: List[str] = []
        for name in image_names:
            cands = [
                os.path.join(xtd10_dir, "XTD10_dataset", name),
                os.path.join(xtd10_dir, name),
            ]
            found = next((p for p in cands if os.path.exists(p)), None)
            if found is None:
                raise FileNotFoundError(f"XTD-10 image '{name}' not found under '{xtd10_dir}'")
            img_paths.append(found)
        logger.info("Encoding %d XTD-10 images with '%s'...", len(img_paths), clip_model_name)
        img_embs = _encode_images_with_clip(img_paths, clip_model_name, device=device, batch_size=batch_size)
        if cache_embeddings:
            try:
                torch.save(img_embs.half(), img_cache_path)
                logger.info("Cached XTD-10 image embeddings to '%s'", img_cache_path)
            except Exception as exc:
                logger.warning("Could not write XTD-10 image cache '%s': %s", img_cache_path, exc)

    teacher_en_embs: Optional[torch.Tensor] = None
    if compute_teacher_en_ref and "en" in captions_by_lang:
        en_cache_path = os.path.join(xtd10_dir, "xtd10_clip_vitb32_en_embs.pt")
        if os.path.exists(en_cache_path):
            try:
                cached_en = _unwrap_tensor_cache(safe_torch_load(en_cache_path, map_location="cpu"))
                if cached_en is not None and cached_en.shape[0] == n_images:
                    teacher_en_embs = F.normalize(cached_en, p=2, dim=-1)
            except Exception as exc:
                logger.warning("Failed loading XTD-10 Teacher EN cache '%s': %s", en_cache_path, exc)
        if teacher_en_embs is None:
            try:
                teacher_en_embs = _encode_texts_with_clip(
                    captions_by_lang["en"], clip_model_name, device=device, batch_size=batch_size
                )
                if cache_embeddings:
                    try:
                        torch.save(teacher_en_embs.half(), en_cache_path)
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning("Could not compute Teacher EN reference for XTD-10: %s", exc)
                teacher_en_embs = None

    return img_embs, captions_by_lang, teacher_en_embs


def load_gallery_dataset(
    gallery_dir: str,
    manifest_path: Optional[str] = None,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    compute_teacher_en_ref: bool = True,
) -> Tuple[torch.Tensor, Dict[str, List[str]], Optional[torch.Tensor]]:
    """
    Загружает изображения 20-фото HD Gallery и мультиязычные запросы из `gallery_manifest.json`.
    Выравнивает `image_embs[i]` 1-к-1 с `query[i]` по языкам EN, RU, MIX, BE.
    """
    if device is None:
        device = torch.device("cpu")

    concepts = load_gallery_manifest(manifest_path)
    valid_concepts = []
    img_paths = []
    for c in concepts:
        fname = c.get("filename", f"{c.get('id', 'concept')}.jpg")
        p = os.path.join(gallery_dir, fname)
        if os.path.exists(p):
            valid_concepts.append(c)
            img_paths.append(p)

    if not valid_concepts:
        raise FileNotFoundError(f"No gallery images matching manifest found in '{gallery_dir}'")

    img_embs = _encode_images_with_clip(img_paths, clip_model_name, device=device, batch_size=batch_size)
    captions_by_lang: Dict[str, List[str]] = {
        "en": [c["en"] for c in valid_concepts],
        "ru": [c["ru"] for c in valid_concepts],
        "mix": [c.get("mix", c["ru"]) for c in valid_concepts],
        "be": [c.get("be", c["ru"]) for c in valid_concepts],
    }

    teacher_en_embs: Optional[torch.Tensor] = None
    if compute_teacher_en_ref:
        try:
            teacher_en_embs = _encode_texts_with_clip(
                captions_by_lang["en"], clip_model_name, device=device, batch_size=batch_size
            )
        except Exception as exc:
            logger.warning("Could not compute Teacher EN reference for Gallery: %s", exc)

    return img_embs, captions_by_lang, teacher_en_embs


def evaluate_split_retrieval(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    image_embs: torch.Tensor,
    captions_by_lang: Dict[str, List[str]],
    teacher_en_embs: Optional[torch.Tensor] = None,
    normalize_yo: bool = False,
) -> Dict[str, LanguageRetrievalMetrics]:
    """
    Запускает оценку поиска Text-to-Image по всем языкам выборки.
    При `normalize_yo=True` и наличии `ru` дополнительно оценивает `ru_yo_norm`.
    """
    results: Dict[str, LanguageRetrievalMetrics] = {}
    for lang, queries in captions_by_lang.items():
        q_embs = encode_fn(queries)
        raw_metrics = compute_t2i_retrieval_metrics(
            query_embs=q_embs,
            image_embs=image_embs,
            language=lang,
            teacher_en_embs=teacher_en_embs,
        )
        results[lang] = LanguageRetrievalMetrics(**raw_metrics)

        if normalize_yo and lang == "ru":
            yo_queries = [normalize_yo_text(q) for q in queries]
            yo_embs = encode_fn(yo_queries)
            yo_metrics = compute_t2i_retrieval_metrics(
                query_embs=yo_embs,
                image_embs=image_embs,
                language="ru_yo_norm",
                teacher_en_embs=teacher_en_embs,
            )
            results["ru_yo_norm"] = LanguageRetrievalMetrics(**yo_metrics)

    return results


def _count_onnx_params(onnx_path: str) -> int:
    """Подсчитывает общее число параметров в инициализаторах ONNX-модели."""
    try:
        import onnx

        proto = onnx.load(onnx_path, load_external_data=False)
        total = 0
        for init in proto.graph.initializer:
            if init.dims:
                prod = 1
                for d in init.dims:
                    prod *= int(d)
                total += prod
        return int(total)
    except Exception as exc:
        logger.warning("Could not inspect ONNX parameters for '%s': %s", onnx_path, exc)
        return 0


def build_text_encoder(
    checkpoint: Optional[str] = None,
    onnx_path: Optional[str] = None,
    eval_clip_teacher: bool = False,
    backbone: str = "cointegrated/rubert-tiny2",
    head_type: str = "auto",
    pooling: str = "mean",
    clip_model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    max_length: int = 64,
) -> Tuple[Callable[[Sequence[str]], torch.Tensor], str, str, int, int]:
    """
    Создаёт унифицированную функцию кодирования текста и возвращает метаданные модели:
    `(encode_fn, model_name, checkpoint_tag, total_params, trainable_params)`.
    """
    if device is None:
        device = torch.device("cpu")

    if eval_clip_teacher:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        clip_tok = CLIPTokenizer.from_pretrained(clip_model_name)
        clip_txt = CLIPTextModelWithProjection.from_pretrained(clip_model_name).to(device)
        clip_txt.eval()
        total_params = sum(p.numel() for p in clip_txt.parameters())

        def _encode_clip(texts: Sequence[str]) -> torch.Tensor:
            """Кодирует батч текстов через замороженный CLIP Teacher."""
            out_list: List[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, len(texts), batch_size):
                    batch = [t if isinstance(t, str) and t.strip() else " " for t in texts[start : start + batch_size]]
                    enc = clip_tok(batch, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                    res = clip_txt(**enc)
                    out_list.append(F.normalize(res.text_embeds.float(), p=2, dim=-1).cpu())
            return torch.cat(out_list, dim=0)

        return _encode_clip, clip_model_name, "clip_teacher_baseline", int(total_params), 0

    if onnx_path:
        import onnxruntime as ort

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: '{onnx_path}'")
        tokenizer = get_student_tokenizer(backbone_name=backbone)
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        total_params = _count_onnx_params(onnx_path)
        tag = os.path.basename(onnx_path)

        def _encode_onnx(texts: Sequence[str]) -> torch.Tensor:
            """Кодирует батч текстов через сессию ONNX Runtime."""
            arr = encode_onnx_queries(
                session=session,
                queries=list(texts),
                tokenizer=tokenizer,
                batch_size=batch_size,
                max_length=max_length,
            )
            return torch.from_numpy(arr).float()

        return _encode_onnx, backbone, tag, total_params, 0

    if not checkpoint:
        raise ValueError("Provide one of --checkpoint, --onnx-path, or --eval-clip-teacher.")

    tokenizer = get_student_tokenizer(backbone_name=backbone)
    model, load_info = load_student_from_checkpoint(
        model_path=checkpoint,
        backbone_name=backbone,
        pooling=pooling,  # type: ignore
        head_type=head_type,
        device=device,
    )
    param_stats = count_parameters(model)
    tag = f"{os.path.basename(checkpoint)}[{load_info['head_type']}]"

    def _encode_student(texts: Sequence[str]) -> torch.Tensor:
        """Кодирует батч текстов через PyTorch-модель RecallStudent."""
        return model.encode_texts(
            list(texts),
            tokenizer=tokenizer,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
        )

    return _encode_student, backbone, tag, int(param_stats["total"]), int(param_stats["trainable"])


def evaluate_xtd10_and_gallery(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    model_name: str,
    checkpoint_tag: str,
    total_params: int,
    trainable_params: int,
    xtd10_dir: Optional[str] = "data/xtd10",
    gallery_dir: Optional[str] = "data/benchmark_gallery",
    manifest_path: Optional[str] = None,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    normalize_yo: bool = False,
    compute_teacher_en_ref: bool = True,
    xtd10_data: Optional[Tuple[torch.Tensor, Dict[str, List[str]], Optional[torch.Tensor]]] = None,
    gallery_data: Optional[Tuple[torch.Tensor, Dict[str, List[str]], Optional[torch.Tensor]]] = None,
) -> XTD10BenchmarkResult:
    """Оценивает любой текстовый энкодер на XTD-10 и/или 20-фото HD Gallery."""
    xtd10_by_lang: Dict[str, LanguageRetrievalMetrics] = {}
    if xtd10_data is not None:
        img_embs, cap_dict, t_en = xtd10_data
        xtd10_by_lang = evaluate_split_retrieval(
            encode_fn=encode_fn,
            image_embs=img_embs,
            captions_by_lang=cap_dict,
            teacher_en_embs=t_en,
            normalize_yo=normalize_yo,
        )
    elif xtd10_dir and os.path.exists(xtd10_dir):
        img_embs, cap_dict, t_en = load_xtd10_dataset(
            xtd10_dir=xtd10_dir,
            clip_model_name=clip_model_name,
            device=device,
            batch_size=batch_size,
            compute_teacher_en_ref=compute_teacher_en_ref,
        )
        xtd10_by_lang = evaluate_split_retrieval(
            encode_fn=encode_fn,
            image_embs=img_embs,
            captions_by_lang=cap_dict,
            teacher_en_embs=t_en,
            normalize_yo=normalize_yo,
        )
    else:
        logger.warning("XTD-10 directory '%s' not found; skipping XTD-10 evaluation.", xtd10_dir)

    gallery_by_lang: Dict[str, LanguageRetrievalMetrics] = {}
    if gallery_data is not None:
        g_imgs, g_caps, g_ten = gallery_data
        gallery_by_lang = evaluate_split_retrieval(
            encode_fn=encode_fn,
            image_embs=g_imgs,
            captions_by_lang=g_caps,
            teacher_en_embs=g_ten,
            normalize_yo=normalize_yo,
        )
    elif gallery_dir and os.path.exists(gallery_dir):
        g_imgs, g_caps, g_ten = load_gallery_dataset(
            gallery_dir=gallery_dir,
            manifest_path=manifest_path,
            clip_model_name=clip_model_name,
            device=device,
            batch_size=min(32, batch_size),
            compute_teacher_en_ref=compute_teacher_en_ref,
        )
        gallery_by_lang = evaluate_split_retrieval(
            encode_fn=encode_fn,
            image_embs=g_imgs,
            captions_by_lang=g_caps,
            teacher_en_embs=g_ten,
            normalize_yo=normalize_yo,
        )
    else:
        logger.warning("Gallery directory '%s' not found; skipping Gallery evaluation.", gallery_dir)

    return XTD10BenchmarkResult(
        model_name=model_name,
        checkpoint_tag=checkpoint_tag,
        total_params=total_params,
        trainable_params=trainable_params,
        xtd10_by_lang=xtd10_by_lang,
        gallery_by_lang=gallery_by_lang,
    )


def _format_summary_table(title: str, metrics_by_lang: Dict[str, LanguageRetrievalMetrics]) -> str:
    """Форматирует сводную текстовую таблицу метрик поиска по языкам."""
    if not metrics_by_lang:
        return f"\n[{title}] (no results)\n"
    lines = [
        f"\n=== {title} ===",
        f"{'Lang':<12} {'N':>5} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'MRR':>8} {'DiagCos':>8} {'OffDiag':>8} {'Cos(T)':>8}",
        "-" * 82,
    ]
    for lang, m in metrics_by_lang.items():
        cos_t = f"{m.mean_cos_with_teacher_en:.4f}" if m.mean_cos_with_teacher_en is not None else "N/A"
        lines.append(
            f"{lang:<12} {m.num_queries:>5d} {m.recall_at_1:>7.2f}% {m.recall_at_5:>7.2f}% "
            f"{m.recall_at_10:>7.2f}% {m.mrr:>8.4f} {m.mean_diag_cos:>8.4f} {m.mean_offdiag_query_cos:>8.4f} {cos_t:>8}"
        )
    return "\n".join(lines)


def parse_args():
    """Разбирает аргументы командной строки для оценки на XTD-10 и HD Gallery."""
    parser = argparse.ArgumentParser(description="Evaluate Recall Student / ONNX / CLIP Teacher on XTD-10 & HD Gallery")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to PyTorch student checkpoint (.pt)")
    parser.add_argument("--onnx-path", type=str, default=None, help="Path to ONNX student model (.onnx)")
    parser.add_argument("--eval-clip-teacher", action="store_true", help="Evaluate frozen CLIP Teacher baseline")
    parser.add_argument("--backbone", type=str, default="cointegrated/rubert-tiny2", help="Student HuggingFace backbone ID")
    parser.add_argument("--head-type", type=str, default="auto", choices=["auto", "linear", "mlp"], help="Projection head type")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls"], help="Pooling method")
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-base-patch32", help="CLIP Teacher model ID")
    parser.add_argument("--xtd10-dir", type=str, default="data/xtd10", help="Path to XTD-10 directory")
    parser.add_argument("--gallery-dir", type=str, default="data/benchmark_gallery", help="Path to 20-photo HD gallery")
    parser.add_argument("--manifest-path", type=str, default=None, help="Optional path to gallery_manifest.json")
    parser.add_argument("--skip-xtd10", action="store_true", help="Skip XTD-10 benchmark")
    parser.add_argument("--skip-gallery", action="store_true", help="Skip 20-photo HD Gallery benchmark")
    parser.add_argument("--skip-teacher-ref", action="store_true", help="Skip computing Cos(S, Teacher_EN)")
    parser.add_argument("--normalize-yo", action="store_true", help="Also evaluate ё->е normalized RU split ('ru_yo_norm')")
    parser.add_argument("--batch-size", type=int, default=64, help="Encoding batch size")
    parser.add_argument("--max-length", type=int, default=64, help="Max token length for Student")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Compute device")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save XTD10BenchmarkResult JSON")
    return parser.parse_args()


def main():
    """Точка входа CLI для запуска оценки и сохранения отчёта XTD10BenchmarkResult."""
    args = parse_args()
    device = select_device(args.device)
    t0 = time.time()

    encode_fn, model_name, ckpt_tag, total_params, trainable_params = build_text_encoder(
        checkpoint=args.checkpoint,
        onnx_path=args.onnx_path,
        eval_clip_teacher=args.eval_clip_teacher,
        backbone=args.backbone,
        head_type=args.head_type,
        pooling=args.pooling,
        clip_model_name=args.clip_model,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    result = evaluate_xtd10_and_gallery(
        encode_fn=encode_fn,
        model_name=model_name,
        checkpoint_tag=ckpt_tag,
        total_params=total_params,
        trainable_params=trainable_params,
        xtd10_dir=None if args.skip_xtd10 else args.xtd10_dir,
        gallery_dir=None if args.skip_gallery else args.gallery_dir,
        manifest_path=args.manifest_path,
        clip_model_name=args.clip_model,
        device=device,
        batch_size=args.batch_size,
        normalize_yo=args.normalize_yo,
        compute_teacher_en_ref=not args.skip_teacher_ref,
    )

    elapsed = time.time() - t0
    print(f"\nModel: {result.model_name} | Tag: {result.checkpoint_tag} | Params: {result.total_params:,} | Time: {elapsed:.2f}s")
    if result.xtd10_by_lang:
        print(_format_summary_table("XTD-10 (1,000 Images)", result.xtd10_by_lang))
    if result.gallery_by_lang:
        print(_format_summary_table("HD Gallery (20 Photos)", result.gallery_by_lang))

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)
        logger.info("Saved XTD10BenchmarkResult JSON to '%s'", args.output_json)


if __name__ == "__main__":
    main()
