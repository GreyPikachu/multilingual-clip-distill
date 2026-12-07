#!/usr/bin/env python3
"""
Recall Distillation v2 — подготовка двойного кеша Visual COCO v2 без утечек данных.

Формирует дедуплицированный по изображениям мультиязычный визуальный корпус
без утечек с XTD-10, а также выровненные FP16-кеши эмбеддингов Vision и Teacher Text
из `romrawinjp/multilingual-coco` без использования библиотеки HuggingFace `datasets`:
1. Разбирает файл XTD-10 `test_image_names.txt` (`(\\d+)\\.jpg$`) и строго исключает
   все совпадающие `cocoid` из выборок train и val.
2. Находит и скачивает parquet-шарды (`restval`, `train`) через
   `huggingface_hub` (`HfFileSystem` + `hf_hub_download`).
3. Потоково читает шарды через `pyarrow.parquet.ParquetFile.iter_batches`,
   выполняет дедупликацию по `cocoid`, очищает списки подписей `(en, ru, it, de)`
   (включая `ru_yo_clean` с заменой `ё -> е`) и декодирует корректные RGB-изображения.
4. Предвычисляет L2-нормализованные FP16-эмбеддинги замороженной моделью
   `openai/clip-vit-base-patch32` (`CLIPVisionModelWithProjection` + `CLIPTextModelWithProjection`).
5. Выполняет детерминированное разбиение на `train` / `val`, отсортированное по `cocoid`
   с `seed=42`, сохраняет построчно выровненные `{split}_captions.parquet` и `.pt`-кеши,
   а также записывает `manifest.json`, соответствующий `VisualPrepSummary`.
"""

import argparse
import contextlib
from dataclasses import asdict, dataclass
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    CLIPProcessor,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
)

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("VisualCocoPrep")

DEFAULT_REPO_ID = "romrawinjp/multilingual-coco"
DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"
SUPPORTED_SPLITS = ("restval", "train")
TARGET_LANGUAGES = ("en", "ru", "it", "de")
MAX_EN_CAPTIONS = 5
EMBEDDING_DIM = 512

XTD10_COCOID_RE = re.compile(r"(\d+)\.jpg$", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

CAPTION_PARQUET_SCHEMA = pa.schema(
    [
        ("cocoid", pa.int64()),
        ("filename", pa.string()),
        ("en", pa.list_(pa.string())),
        ("ru", pa.list_(pa.string())),
        ("ru_yo_clean", pa.list_(pa.string())),
        ("it", pa.list_(pa.string())),
        ("de", pa.list_(pa.string())),
        ("num_en", pa.int32()),
        ("num_ru", pa.int32()),
    ]
)


def _load_visual_prep_summary_cls():
    """Загружает frozen-датакласс `VisualPrepSummary` из контрактов (с резервной реализацией)."""
    contract_path = PROJECT_ROOT / ".memory_bank" / "contracts" / "visual_trikd_v2_contract.py"
    if contract_path.exists():
        try:
            spec = importlib.util.spec_from_file_location("visual_trikd_v2_contract", str(contract_path))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module.VisualPrepSummary
        except Exception as exc:
            logger.warning("Failed to import VisualPrepSummary from %s: %s", contract_path, exc)

    @dataclass
    class _FallbackVisualPrepSummary:
        """Резервная структура сводки подготовки Visual COCO v2 при отсутствии контракта."""

        total_raw_images: int
        excluded_xtd10_overlap: int
        train_images: int
        val_images: int
        available_languages: List[str]
        train_captions_per_lang: Dict[str, int]
        img_emb_dtype: str = "float16"
        teacher_emb_dtype: str = "float16"
        embedding_dim: int = 512

    return _FallbackVisualPrepSummary


VisualPrepSummary = _load_visual_prep_summary_cls()


def _resolve_existing_path(path_str: str) -> Path:
    """Разрешает путь относительно текущей директории, а затем относительно PROJECT_ROOT."""
    candidate = Path(path_str)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        root_candidate = PROJECT_ROOT / candidate
        if root_candidate.exists():
            return root_candidate
    return candidate


def parse_xtd10_cocoids(names_file: str) -> Set[int]:
    """Извлекает все целочисленные `cocoid` тестовой выборки XTD-10 из `test_image_names.txt`."""
    resolved = _resolve_existing_path(names_file)
    if not resolved.exists():
        raise FileNotFoundError(
            f"XTD-10 test names file not found: '{names_file}' (resolved: '{resolved}'). "
            "Refusing to run without XTD-10 zero-leakage exclusion list."
        )

    cocoids: Set[int] = set()
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                match = XTD10_COCOID_RE.search(line)
                if match is None:
                    raise ValueError(
                        f"Malformed XTD-10 entry at {resolved}:{line_num}: '{line}' "
                        "(expected filename ending with '<digits>.jpg')"
                    )
                cocoids.add(int(match.group(1)))
    except OSError as exc:
        logger.exception("Failed reading XTD-10 names file %s: %s", resolved, exc)
        raise

    if not cocoids:
        raise ValueError(f"XTD-10 names file '{resolved}' contained zero cocoid entries.")

    if len(cocoids) != 1000:
        logger.warning(
            "Parsed %d unique XTD-10 cocoids from %s (standard XTD-10 benchmark has 1,000).",
            len(cocoids),
            resolved,
        )
    else:
        logger.info("Loaded all %d unique XTD-10 test cocoids from %s.", len(cocoids), resolved)
    return cocoids


def normalize_yo(text: str) -> str:
    """Выполняет Unicode-нормализацию NFC и заменяет русские буквы 'ё'/'Ё' на 'е'/'Е'."""
    if not isinstance(text, str):
        return ""
    nfc = unicodedata.normalize("NFC", text)
    return nfc.replace("ё", "е").replace("Ё", "Е")


def clean_caption(text: Any) -> str:
    """Выполняет NFC-нормализацию Unicode и схлопывает лишние пробелы в одной подписи."""
    if not isinstance(text, str):
        return ""
    nfc = unicodedata.normalize("NFC", text)
    return WHITESPACE_RE.sub(" ", nfc).strip()


def clean_caption_list(raw_caps: Any, max_captions: Optional[int] = None) -> List[str]:
    """Очищает последовательность подписей, удаляя пустые строки и при необходимости ограничивая количество."""
    if raw_caps is None:
        return []
    if isinstance(raw_caps, str):
        items: Iterable[Any] = [raw_caps]
    elif isinstance(raw_caps, (list, tuple)):
        items = raw_caps
    elif hasattr(raw_caps, "tolist"):
        converted = raw_caps.tolist()
        items = converted if isinstance(converted, list) else [converted]
    else:
        try:
            items = list(raw_caps)
        except TypeError:
            return []

    cleaned: List[str] = []
    for item in items:
        cap = clean_caption(item)
        if cap:
            cleaned.append(cap)
            if max_captions is not None and len(cleaned) >= max_captions:
                break
    return cleaned


def extract_image_bytes(image_field: Any) -> Optional[bytes]:
    """Извлекает сырые закодированные байты изображения из структуры HF parquet или бинарного столбца."""
    if image_field is None:
        return None
    raw_bytes: Any = None
    if isinstance(image_field, dict):
        raw_bytes = image_field.get("bytes")
    elif isinstance(image_field, (bytes, bytearray, memoryview)):
        raw_bytes = image_field

    if raw_bytes is None:
        return None
    data = bytes(raw_bytes)
    return data if len(data) > 0 else None


def decode_rgb_image(image_bytes: bytes) -> Image.Image:
    """Декодирует байты JPEG/PNG в отдельное RGB-изображение PIL."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.convert("RGB")


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Выбирает оптимальное устройство PyTorch ('cuda', 'mps' или 'cpu')."""
    if preferred and preferred.lower() != "auto":
        pref = preferred.lower()
        if pref == "cuda" and torch.cuda.is_available():
            logger.info("Using user-preferred CUDA GPU acceleration.")
            return torch.device("cuda")
        if pref == "mps" and torch.backends.mps.is_available():
            logger.info("Using user-preferred Apple Silicon MPS GPU acceleration.")
            return torch.device("mps")
        if pref == "cpu":
            logger.info("Using user-preferred CPU backend.")
            return torch.device("cpu")
        logger.warning("Preferred device '%s' is unavailable; falling back to auto-detection.", preferred)

    if torch.cuda.is_available():
        logger.info("[ACCELERATION] CUDA GPU detected and selected.")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        logger.info("[ACCELERATION] Apple Silicon MPS GPU detected and selected.")
        return torch.device("mps")
    logger.info("[ACCELERATION] No GPU accelerator detected. Using CPU.")
    return torch.device("cpu")


def _autocast_context(device: torch.device):
    """Возвращает контекст FP16 autocast для CUDA и `nullcontext` для остальных устройств."""
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return torch.cuda.amp.autocast(dtype=torch.float16)
    return contextlib.nullcontext()


def load_clip_models(
    model_name: str,
    device: torch.device,
) -> Tuple[CLIPProcessor, CLIPVisionModelWithProjection, CLIPTextModelWithProjection]:
    """Загружает замороженный CLIP-процессор, визуальную и текстовую модели с проекцией."""
    logger.info("Loading frozen CLIP models (%s) on %s...", model_name, device)
    try:
        processor = CLIPProcessor.from_pretrained(model_name)
        vision_model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        text_model = CLIPTextModelWithProjection.from_pretrained(model_name)

        for model in (vision_model, text_model):
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            model.to(device)

        vision_params = sum(p.numel() for p in vision_model.parameters())
        text_params = sum(p.numel() for p in text_model.parameters())
        logger.info(
            "Loaded CLIP models successfully (vision=%.1fM params, text=%.1fM params).",
            vision_params / 1e6,
            text_params / 1e6,
        )
        return processor, vision_model, text_model
    except Exception as exc:
        logger.exception("Failed to load CLIP model '%s': %s", model_name, exc)
        raise


def _l2_normalize_fp16(tensor: torch.Tensor) -> torch.Tensor:
    """Выполняет L2-нормализацию в float32 для численной устойчивости, затем приводит к CPU FP16."""
    normed = F.normalize(tensor.float(), p=2, dim=-1, eps=1e-12)
    return normed.to(dtype=torch.float16).cpu()


def encode_images_fp16(
    pil_images: Sequence[Image.Image],
    processor: Any,
    vision_model: Any,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    """Кодирует RGB-изображения PIL в L2-нормализованный CPU FP16-тензор формы [N, 512]."""
    if not pil_images:
        return torch.empty((0, EMBEDDING_DIM), dtype=torch.float16)

    chunks: List[torch.Tensor] = []
    for start in range(0, len(pil_images), batch_size):
        sub_images = list(pil_images[start : start + batch_size])
        inputs = processor(images=sub_images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad(), _autocast_context(device):
            outputs = vision_model(**inputs)
            embeds = outputs.image_embeds
        chunks.append(_l2_normalize_fp16(embeds))
        del inputs, outputs, embeds
    return torch.cat(chunks, dim=0)


def encode_texts_fp16(
    texts: Sequence[str],
    processor: Any,
    text_model: Any,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Кодирует текстовые строки в L2-нормализованный CPU FP16-тензор формы [N, 512]."""
    if not texts:
        return torch.empty((0, EMBEDDING_DIM), dtype=torch.float16)

    chunks: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        sub_texts = [t if t.strip() else " " for t in texts[start : start + batch_size]]
        inputs = processor(
            text=sub_texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad(), _autocast_context(device):
            outputs = text_model(**inputs)
            embeds = outputs.text_embeds
        chunks.append(_l2_normalize_fp16(embeds))
        del inputs, outputs, embeds
    return torch.cat(chunks, dim=0)


def discover_and_fetch_shards(
    repo_id: str,
    splits: Sequence[str],
    raw_shards_dir: str,
    max_restval_shards: int = -1,
    max_train_shards: int = -1,
    local_shards_only: bool = False,
) -> List[Tuple[str, str]]:
    """Находит и (если не задан `local_shards_only`) скачивает parquet-шарды по выборкам."""
    for split in splits:
        if split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported split '{split}'. Only {SUPPORTED_SPLITS} are valid "
                "(source 'val' split has empty Russian captions and must not be used)."
            )

    split_limits = {
        "restval": max_restval_shards,
        "train": max_train_shards,
    }

    shards_root = Path(raw_shards_dir)
    shards_root.mkdir(parents=True, exist_ok=True)
    selected_shards: List[Tuple[str, str]] = []

    fs = None if local_shards_only else HfFileSystem()
    repo_prefix = f"datasets/{repo_id}/"

    for split in splits:
        max_shards = split_limits[split]
        if max_shards == 0:
            logger.info("Skipping split '%s' (max_%s_shards=0).", split, split)
            continue

        if local_shards_only:
            candidates = sorted(
                set(list((shards_root / "data").glob(f"{split}-*.parquet")) + list(shards_root.glob(f"{split}-*.parquet")))
            )
            if max_shards > 0:
                candidates = candidates[:max_shards]
            logger.info("Found %d local shard(s) for split '%s' in %s.", len(candidates), split, shards_root)
            for path in candidates:
                selected_shards.append((split, str(path)))
        else:
            pattern = f"{repo_prefix}data/{split}-*.parquet"
            try:
                remote_paths = sorted(fs.glob(pattern))
            except Exception as exc:
                logger.exception("Failed listing remote shards with pattern '%s': %s", pattern, exc)
                raise

            if max_shards > 0:
                remote_paths = remote_paths[:max_shards]
            logger.info("Selected %d remote shard(s) for split '%s' from %s.", len(remote_paths), split, repo_id)

            for remote_path in remote_paths:
                normalized_remote = remote_path.removeprefix("hf://")
                rel_path = (
                    normalized_remote[len(repo_prefix) :]
                    if normalized_remote.startswith(repo_prefix)
                    else normalized_remote
                )
                try:
                    local_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_path,
                        repo_type="dataset",
                        local_dir=str(shards_root),
                    )
                    selected_shards.append((split, str(local_path)))
                except Exception as exc:
                    logger.exception("Failed downloading shard '%s' from '%s': %s", rel_path, repo_id, exc)
                    raise

    if not selected_shards:
        raise RuntimeError(
            f"No parquet shards resolved for splits={list(splits)} "
            f"(max_restval={max_restval_shards}, max_train={max_train_shards}, local_only={local_shards_only})."
        )
    return selected_shards


def _encode_kept_batch(
    kept_batch_rows: List[Tuple[Dict[str, Any], Image.Image]],
    processor: Any,
    vision_model: Any,
    text_model: Any,
    device: torch.device,
    vision_batch_size: int,
    text_batch_size: int,
) -> Tuple[List[Dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Кодирует отфильтрованный батч элементов `(record, pil_image)` в компактные CPU FP16-тензоры."""
    records = [rec for rec, _ in kept_batch_rows]
    pil_images = [img for _, img in kept_batch_rows]
    try:
        img_embs = encode_images_fp16(
            pil_images=pil_images,
            processor=processor,
            vision_model=vision_model,
            device=device,
            batch_size=vision_batch_size,
        )
    finally:
        for img in pil_images:
            try:
                img.close()
            except Exception:
                pass

    n_items = len(records)
    teacher_en_embs = torch.zeros((n_items, MAX_EN_CAPTIONS, EMBEDDING_DIM), dtype=torch.float16)
    en_mask = torch.zeros((n_items, MAX_EN_CAPTIONS), dtype=torch.bool)

    flat_texts: List[str] = []
    flat_coords: List[Tuple[int, int]] = []
    for row_idx, rec in enumerate(records):
        for slot_idx, cap in enumerate(rec["en"][:MAX_EN_CAPTIONS]):
            flat_texts.append(cap)
            flat_coords.append((row_idx, slot_idx))

    if flat_texts:
        encoded_texts = encode_texts_fp16(
            texts=flat_texts,
            processor=processor,
            text_model=text_model,
            device=device,
            batch_size=text_batch_size,
        )
        for text_idx, (row_idx, slot_idx) in enumerate(flat_coords):
            teacher_en_embs[row_idx, slot_idx] = encoded_texts[text_idx]
            en_mask[row_idx, slot_idx] = True

    return records, img_embs, teacher_en_embs, en_mask


def process_shards_incrementally(
    shard_paths: Sequence[Tuple[str, str]],
    xtd10_ids: Set[int],
    processor: Any,
    vision_model: Any,
    text_model: Any,
    device: torch.device,
    vision_batch_size: int = 128,
    text_batch_size: int = 256,
    limit_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Потоково читает parquet-шарды батчами, фильтрует, дедуплицирует и кодирует FP16-кеши."""
    if limit_images is not None and limit_images <= 0:
        raise ValueError(f"limit_images must be > 0 when specified, got {limit_images}.")

    kept_records: List[Dict[str, Any]] = []
    img_emb_chunks: List[torch.Tensor] = []
    teacher_emb_chunks: List[torch.Tensor] = []
    mask_chunks: List[torch.Tensor] = []

    kept_cocoids: Set[int] = set()
    excluded_xtd10_cocoids: Set[int] = set()
    stats = {
        "total_raw_images": 0,
        "duplicate_cocoids_skipped": 0,
        "missing_caption_skipped": 0,
        "missing_image_skipped": 0,
        "corrupt_image_skipped": 0,
    }

    pyarrow_batch_size = max(vision_batch_size * 2, 128)
    desired_cols = ["cocoid", "filename", "en", "ru", "it", "de", "image"]

    for shard_idx, (split_name, shard_path) in enumerate(tqdm(shard_paths, desc="Processing shards", unit="shard")):
        if limit_images is not None and len(kept_records) >= limit_images:
            break

        try:
            pf = pq.ParquetFile(shard_path)
            available_cols = set(pf.schema_arrow.names)
        except Exception as exc:
            logger.exception("Failed opening parquet shard '%s': %s", shard_path, exc)
            raise

        missing_required = {"cocoid", "en", "ru", "image"} - available_cols
        if missing_required:
            raise KeyError(f"Shard '{shard_path}' is missing required columns: {sorted(missing_required)}")

        cols_to_read = [c for c in desired_cols if c in available_cols]
        logger.info(
            "Streaming shard %d/%d (%s): %s (%d rows)",
            shard_idx + 1,
            len(shard_paths),
            split_name,
            Path(shard_path).name,
            pf.metadata.num_rows,
        )

        for batch in pf.iter_batches(batch_size=pyarrow_batch_size, columns=cols_to_read):
            if limit_images is not None and len(kept_records) >= limit_images:
                break

            rows = batch.to_pylist()
            kept_batch_rows: List[Tuple[Dict[str, Any], Image.Image]] = []

            for row in rows:
                if limit_images is not None and (len(kept_records) + len(kept_batch_rows)) >= limit_images:
                    break

                raw_cocoid = row.get("cocoid")
                if raw_cocoid is None:
                    continue
                try:
                    cocoid = int(raw_cocoid)
                except (TypeError, ValueError):
                    continue

                stats["total_raw_images"] += 1

                if cocoid in xtd10_ids:
                    excluded_xtd10_cocoids.add(cocoid)
                    continue

                if cocoid in kept_cocoids:
                    stats["duplicate_cocoids_skipped"] += 1
                    continue

                en_caps = clean_caption_list(row.get("en"), max_captions=MAX_EN_CAPTIONS)
                ru_caps = clean_caption_list(row.get("ru"))
                if not en_caps or not ru_caps:
                    stats["missing_caption_skipped"] += 1
                    continue

                img_bytes = extract_image_bytes(row.get("image"))
                if img_bytes is None:
                    stats["missing_image_skipped"] += 1
                    continue

                try:
                    pil_img = decode_rgb_image(img_bytes)
                except Exception as exc:
                    stats["corrupt_image_skipped"] += 1
                    logger.debug("Skipping corrupt image for cocoid=%d: %s", cocoid, exc)
                    continue

                it_caps = clean_caption_list(row.get("it"))
                de_caps = clean_caption_list(row.get("de"))
                ru_yo_clean = [normalize_yo(c) for c in ru_caps]
                filename = clean_caption(row.get("filename")) or f"{cocoid}.jpg"

                record = {
                    "cocoid": cocoid,
                    "filename": filename,
                    "en": en_caps,
                    "ru": ru_caps,
                    "ru_yo_clean": ru_yo_clean,
                    "it": it_caps,
                    "de": de_caps,
                    "num_en": len(en_caps),
                    "num_ru": len(ru_caps),
                }
                kept_cocoids.add(cocoid)
                kept_batch_rows.append((record, pil_img))

            if kept_batch_rows:
                recs, batch_img_embs, batch_teacher_embs, batch_mask = _encode_kept_batch(
                    kept_batch_rows=kept_batch_rows,
                    processor=processor,
                    vision_model=vision_model,
                    text_model=text_model,
                    device=device,
                    vision_batch_size=vision_batch_size,
                    text_batch_size=text_batch_size,
                )
                kept_records.extend(recs)
                img_emb_chunks.append(batch_img_embs)
                teacher_emb_chunks.append(batch_teacher_embs)
                mask_chunks.append(batch_mask)

    if not kept_records:
        raise RuntimeError("Zero valid images remained after XTD-10 filtering and validation.")

    img_embs = torch.cat(img_emb_chunks, dim=0)
    teacher_en_embs = torch.cat(teacher_emb_chunks, dim=0)
    en_mask = torch.cat(mask_chunks, dim=0)
    del img_emb_chunks, teacher_emb_chunks, mask_chunks

    logger.info(
        "Shard scan finished: raw=%d, kept=%d, excluded_xtd10=%d, dup=%d, bad_cap=%d, missing_img=%d, corrupt_img=%d",
        stats["total_raw_images"],
        len(kept_records),
        len(excluded_xtd10_cocoids),
        stats["duplicate_cocoids_skipped"],
        stats["missing_caption_skipped"],
        stats["missing_image_skipped"],
        stats["corrupt_image_skipped"],
    )

    return {
        "records": kept_records,
        "img_embs": img_embs,
        "teacher_en_embs": teacher_en_embs,
        "en_mask": en_mask,
        "total_raw_images": stats["total_raw_images"],
        "excluded_xtd10_overlap": len(excluded_xtd10_cocoids),
        "stats": stats,
    }


def split_train_val_indices(
    cocoids: Sequence[int],
    val_size: int = 2500,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Детерминированно разбивает индексы на `(train_indices, val_indices)`, отсортированные по `cocoid`."""
    total = len(cocoids)
    if total < 2:
        raise ValueError(f"Need at least 2 images to create train/val splits, got {total}.")
    if val_size <= 0:
        raise ValueError(f"val_size must be > 0, got {val_size}.")

    effective_val_size = val_size
    if val_size >= total:
        effective_val_size = max(1, min(total - 1, round(total * 0.2)))
        logger.warning(
            "Requested val_size=%d >= kept images=%d; clamping val_size to %d for subset run.",
            val_size,
            total,
            effective_val_size,
        )

    sorted_indices = sorted(range(total), key=lambda idx: cocoids[idx])
    shuffled = list(sorted_indices)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    val_indices = sorted(shuffled[:effective_val_size], key=lambda idx: cocoids[idx])
    train_indices = shuffled[effective_val_size:]

    train_id_set = {cocoids[i] for i in train_indices}
    val_id_set = {cocoids[i] for i in val_indices}
    if not train_id_set.isdisjoint(val_id_set):
        raise AssertionError("Duplicate cocoids found between train and val splits!")

    return train_indices, val_indices


def verify_split_tensors_and_records(
    records: Sequence[Dict[str, Any]],
    img_embs: torch.Tensor,
    teacher_en_embs: torch.Tensor,
    en_mask: torch.Tensor,
    xtd10_ids: Set[int],
    split_name: str,
) -> None:
    """Строго проверяет выравнивание, типы FP16, единичные L2-нормы, маски и отсутствие утечек XTD-10."""
    n = len(records)
    if img_embs.shape != (n, EMBEDDING_DIM) or img_embs.dtype != torch.float16:
        raise ValueError(
            f"{split_name}_img_embs mismatch: expected ({n}, {EMBEDDING_DIM}) float16, "
            f"got {tuple(img_embs.shape)} {img_embs.dtype}"
        )
    if teacher_en_embs.shape != (n, MAX_EN_CAPTIONS, EMBEDDING_DIM) or teacher_en_embs.dtype != torch.float16:
        raise ValueError(
            f"{split_name}_teacher_en_embs mismatch: expected ({n}, {MAX_EN_CAPTIONS}, {EMBEDDING_DIM}) float16, "
            f"got {tuple(teacher_en_embs.shape)} {teacher_en_embs.dtype}"
        )
    if en_mask.shape != (n, MAX_EN_CAPTIONS) or en_mask.dtype != torch.bool:
        raise ValueError(
            f"{split_name}_en_mask mismatch: expected ({n}, {MAX_EN_CAPTIONS}) bool, "
            f"got {tuple(en_mask.shape)} {en_mask.dtype}"
        )

    if not torch.isfinite(img_embs).all() or not torch.isfinite(teacher_en_embs).all():
        raise ValueError(f"Non-finite (NaN/Inf) values detected in {split_name} embeddings!")

    img_norms = img_embs.float().norm(p=2, dim=-1)
    max_img_norm_diff = float((img_norms - 1.0).abs().max().item())
    if max_img_norm_diff > 1e-2:
        raise ValueError(f"{split_name} img_embs not L2-normalized (max diff={max_img_norm_diff:.5f})")

    valid_vecs = teacher_en_embs[en_mask]
    if valid_vecs.numel() == 0:
        raise ValueError(f"{split_name} has zero valid teacher EN embeddings!")
    txt_norms = valid_vecs.float().norm(p=2, dim=-1)
    max_txt_norm_diff = float((txt_norms - 1.0).abs().max().item())
    if max_txt_norm_diff > 1e-2:
        raise ValueError(f"{split_name} teacher_en_embs not L2-normalized (max diff={max_txt_norm_diff:.5f})")

    invalid_vecs = teacher_en_embs[~en_mask]
    if invalid_vecs.numel() > 0 and not torch.all(invalid_vecs == 0.0):
        raise ValueError(f"{split_name} teacher_en_embs has non-zero entries on masked-out slots!")

    mask_counts = en_mask.sum(dim=1).tolist()
    for row_idx, (rec, mask_count) in enumerate(zip(records, mask_counts)):
        if int(rec["cocoid"]) in xtd10_ids:
            raise AssertionError(
                f"CRITICAL LEAKAGE: XTD-10 cocoid {rec['cocoid']} found in {split_name} row {row_idx}!"
            )
        if len(rec["en"]) != int(mask_count) or len(rec["en"]) < 1:
            raise AssertionError(
                f"Row alignment error in {split_name}[{row_idx}]: "
                f"len(en)={len(rec['en'])} vs en_mask.sum()={mask_count}"
            )

    logger.info(
        "[%s Audit OK] N=%d | max_img_norm_diff=%.2e | max_txt_norm_diff=%.2e | zero_xtd10_leakage=True",
        split_name,
        n,
        max_img_norm_diff,
        max_txt_norm_diff,
    )


def save_split_artifacts(
    output_dir: Path,
    split_name: str,
    records: Sequence[Dict[str, Any]],
    img_embs: torch.Tensor,
    teacher_en_embs: torch.Tensor,
    en_mask: torch.Tensor,
) -> None:
    """Сохраняет построчно выровненный parquet с подписями и FP16/bool-тензоры для одной выборки."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"{split_name}_captions.parquet"
    img_path = output_dir / f"{split_name}_img_embs.pt"
    teacher_path = output_dir / f"{split_name}_teacher_en_embs.pt"
    mask_path = output_dir / f"{split_name}_en_mask.pt"

    try:
        table = pa.table(
            {
                "cocoid": [r["cocoid"] for r in records],
                "filename": [r["filename"] for r in records],
                "en": [r["en"] for r in records],
                "ru": [r["ru"] for r in records],
                "ru_yo_clean": [r["ru_yo_clean"] for r in records],
                "it": [r["it"] for r in records],
                "de": [r["de"] for r in records],
                "num_en": [r["num_en"] for r in records],
                "num_ru": [r["num_ru"] for r in records],
            },
            schema=CAPTION_PARQUET_SCHEMA,
        )
        pq.write_table(table, parquet_path, compression="snappy")
        torch.save(img_embs.contiguous(), img_path)
        torch.save(teacher_en_embs.contiguous(), teacher_path)
        torch.save(en_mask.contiguous(), mask_path)
        logger.info(
            "Saved %s artifacts to %s (rows=%d, parquet=%.2f MB, img=%.2f MB, teacher=%.2f MB)",
            split_name,
            output_dir,
            len(records),
            parquet_path.stat().st_size / (1024 * 1024),
            img_path.stat().st_size / (1024 * 1024),
            teacher_path.stat().st_size / (1024 * 1024),
        )
    except Exception as exc:
        logger.exception("Failed writing %s artifacts to %s: %s", split_name, output_dir, exc)
        raise


def prepare_visual_coco(
    xtd10_names_file: str = "data/xtd10/test_image_names.txt",
    raw_shards_dir: str = "data/raw_shards/multilingual-coco",
    output_dir: str = "data/visual_coco_v2",
    repo_id: str = DEFAULT_REPO_ID,
    model_name: str = DEFAULT_MODEL_NAME,
    splits: Sequence[str] = SUPPORTED_SPLITS,
    max_restval_shards: int = -1,
    max_train_shards: int = -1,
    limit_images: Optional[int] = None,
    val_size: int = 2500,
    seed: int = 42,
    vision_batch_size: int = 128,
    text_batch_size: int = 256,
    device_pref: str = "auto",
    local_shards_only: bool = False,
) -> VisualPrepSummary:
    """Выполняет полный конвейер подготовки двойного кеша Visual COCO v2 без утечек данных."""
    start_time = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Загружаем обязательный список тестовых ID XTD-10 для исключения утечек
    xtd10_ids = parse_xtd10_cocoids(xtd10_names_file)

    # 2. Получаем список шардов из Hugging Face Hub или локальной директории
    shard_paths = discover_and_fetch_shards(
        repo_id=repo_id,
        splits=splits,
        raw_shards_dir=raw_shards_dir,
        max_restval_shards=max_restval_shards,
        max_train_shards=max_train_shards,
        local_shards_only=local_shards_only,
    )

    # 3. Инициализируем вычислительное устройство и замороженные модели CLIP
    device = get_device(device_pref)
    processor, vision_model, text_model = load_clip_models(model_name=model_name, device=device)

    # 4. Потоково обрабатываем шарды и кодируем FP16-эмбеддинги
    normalized_limit = None if (limit_images is None or limit_images == -1) else limit_images
    extracted = process_shards_incrementally(
        shard_paths=shard_paths,
        xtd10_ids=xtd10_ids,
        processor=processor,
        vision_model=vision_model,
        text_model=text_model,
        device=device,
        vision_batch_size=vision_batch_size,
        text_batch_size=text_batch_size,
        limit_images=normalized_limit,
    )

    records: List[Dict[str, Any]] = extracted["records"]
    img_embs: torch.Tensor = extracted["img_embs"]
    teacher_en_embs: torch.Tensor = extracted["teacher_en_embs"]
    en_mask: torch.Tensor = extracted["en_mask"]

    # 5. Детерминированное разбиение train/val по отсортированному cocoid и seed
    cocoids = [int(r["cocoid"]) for r in records]
    train_indices, val_indices = split_train_val_indices(cocoids=cocoids, val_size=val_size, seed=seed)

    train_idx_t = torch.tensor(train_indices, dtype=torch.long)
    val_idx_t = torch.tensor(val_indices, dtype=torch.long)

    train_records = [records[i] for i in train_indices]
    val_records = [records[i] for i in val_indices]

    train_img = img_embs[train_idx_t]
    train_teacher = teacher_en_embs[train_idx_t]
    train_mask = en_mask[train_idx_t]

    val_img = img_embs[val_idx_t]
    val_teacher = teacher_en_embs[val_idx_t]
    val_mask = en_mask[val_idx_t]

    del img_embs, teacher_en_embs, en_mask, records

    # 6. Проверяем отсутствие утечек, L2-нормализацию и построчное выравнивание 1-к-1
    verify_split_tensors_and_records(train_records, train_img, train_teacher, train_mask, xtd10_ids, "train")
    verify_split_tensors_and_records(val_records, val_img, val_teacher, val_mask, xtd10_ids, "val")

    train_cocoid_set = {int(r["cocoid"]) for r in train_records}
    val_cocoid_set = {int(r["cocoid"]) for r in val_records}
    assert train_cocoid_set.isdisjoint(val_cocoid_set), "Train/val cocoid intersection detected!"
    assert train_cocoid_set.isdisjoint(xtd10_ids), "Train/XTD-10 cocoid intersection detected!"
    assert val_cocoid_set.isdisjoint(xtd10_ids), "Val/XTD-10 cocoid intersection detected!"

    # 7. Сохраняем parquet-файлы и FP16-тензоры для train и val
    save_split_artifacts(out_path, "train", train_records, train_img, train_teacher, train_mask)
    save_split_artifacts(out_path, "val", val_records, val_img, val_teacher, val_mask)

    # 8. Формируем и сохраняем манифест VisualPrepSummary (manifest.json)
    train_captions_per_lang = {
        lang: int(sum(len(rec[lang]) for rec in train_records))
        for lang in TARGET_LANGUAGES
    }
    val_captions_per_lang = {
        lang: int(sum(len(rec[lang]) for rec in val_records))
        for lang in TARGET_LANGUAGES
    }
    available_languages = [
        lang for lang in TARGET_LANGUAGES if (train_captions_per_lang[lang] + val_captions_per_lang[lang]) > 0
    ]

    summary = VisualPrepSummary(
        total_raw_images=int(extracted["total_raw_images"]),
        excluded_xtd10_overlap=int(extracted["excluded_xtd10_overlap"]),
        train_images=len(train_records),
        val_images=len(val_records),
        available_languages=available_languages,
        train_captions_per_lang=train_captions_per_lang,
        img_emb_dtype="float16",
        teacher_emb_dtype="float16",
        embedding_dim=EMBEDDING_DIM,
    )

    manifest_path = out_path / "manifest.json"
    try:
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(summary), handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        logger.exception("Failed saving manifest.json to %s: %s", manifest_path, exc)
        raise

    elapsed = time.time() - start_time
    logger.info(
        "Visual COCO preparation completed in %.2fs -> %s (train=%d, val=%d, excluded_xtd10=%d).",
        elapsed,
        manifest_path,
        summary.train_images,
        summary.val_images,
        summary.excluded_xtd10_overlap,
    )
    return summary


def create_synthetic_smoke_dataset(smoke_root: Path, num_images: int = 16) -> Tuple[str, str]:
    """Генерирует мини-набор из 16 синтетических изображений (parquet-шард + файл XTD-10) для `--smoke-test`."""
    smoke_root.mkdir(parents=True, exist_ok=True)
    xtd10_file = smoke_root / "smoke_test_image_names.txt"
    xtd10_file.write_text(
        "COCO_val2014_000000000001.jpg\nCOCO_val2014_000000000002.jpg\n",
        encoding="utf-8",
    )

    rows: List[Dict[str, Any]] = []
    for idx in range(1, num_images + 1):
        buf = io.BytesIO()
        color = ((idx * 37) % 255, (idx * 71) % 255, (idx * 113) % 255)
        Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG")
        en_caps = [f"synthetic scene {idx} photo", f"colorful object number {idx}"]
        if idx % 2 == 0:
            en_caps.append(f"extra english view {idx}")
        rows.append(
            {
                "cocoid": idx,
                "filename": f"COCO_val2014_{idx:012d}.jpg",
                "en": en_caps,
                "ru": [f"синтетическая сцена {idx} с ёжиком"] if idx != 3 else [""],
                "it": [f"scena sintetica {idx}"] if idx % 3 != 0 else [],
                "de": [f"synthetische Szene {idx}"] if idx % 4 != 0 else [],
                "image": {"bytes": buf.getvalue(), "path": None},
            }
        )

    shard_path = smoke_root / "data" / "restval-00000-of-00001.parquet"
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "cocoid": pa.array([r["cocoid"] for r in rows], type=pa.int64()),
            "filename": pa.array([r["filename"] for r in rows], type=pa.string()),
            "en": pa.array([r["en"] for r in rows], type=pa.list_(pa.string())),
            "ru": pa.array([r["ru"] for r in rows], type=pa.list_(pa.string())),
            "it": pa.array([r["it"] for r in rows], type=pa.list_(pa.string())),
            "de": pa.array([r["de"] for r in rows], type=pa.list_(pa.string())),
            "image": pa.array(
                [r["image"] for r in rows],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
        }
    )
    pq.write_table(table, shard_path)
    return str(xtd10_file), str(smoke_root)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки для подготовки корпуса Visual COCO v2."""
    parser = argparse.ArgumentParser(
        description="Prepare zero-leakage Visual COCO multi-caption & FP16 CLIP cache."
    )
    parser.add_argument(
        "--xtd10-names-file",
        type=str,
        default="data/xtd10/test_image_names.txt",
        help="Path to XTD-10 test_image_names.txt for strict zero-leakage exclusion.",
    )
    parser.add_argument(
        "--raw-shards-dir",
        type=str,
        default="data/raw_shards/multilingual-coco",
        help="Directory to cache downloaded Hugging Face parquet shards.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/visual_coco_v2",
        help="Output directory for parquet captions, FP16 caches, and manifest.json.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Frozen CLIP Teacher model name.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SUPPORTED_SPLITS),
        help="Source dataset splits to process (default: restval train).",
    )
    parser.add_argument(
        "--max-restval-shards",
        type=int,
        default=-1,
        help="Max restval shards to process (-1 for all 11, 0 to skip).",
    )
    parser.add_argument(
        "--max-train-shards",
        type=int,
        default=-1,
        help="Max train shards to process (-1 for all 28, 0 to skip).",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=-1,
        help="Optional cap on total kept valid images (-1 for unlimited).",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=2500,
        help="Number of unique validation images to hold out deterministically.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for train/val split.",
    )
    parser.add_argument(
        "--vision-batch-size",
        type=int,
        default=128,
        help="Batch size for CLIP vision inference.",
    )
    parser.add_argument(
        "--text-batch-size",
        type=int,
        default=256,
        help="Batch size for CLIP text inference.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Target inference device.",
    )
    parser.add_argument(
        "--local-shards-only",
        action="store_true",
        help="Read existing parquet shards from --raw-shards-dir without contacting HF Hub.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a self-contained 16-image synthetic end-to-end verification.",
    )
    return parser.parse_args()


def main() -> int:
    """Точка входа CLI для подготовки кешей Visual COCO v2 или запуска smoke-теста."""
    args = parse_args()
    try:
        if args.smoke_test:
            smoke_out = Path(args.output_dir)
            with tempfile.TemporaryDirectory(prefix="visual_coco_smoke_") as tmp_dir:
                xtd10_file, raw_dir = create_synthetic_smoke_dataset(Path(tmp_dir), num_images=16)
                summary = prepare_visual_coco(
                    xtd10_names_file=xtd10_file,
                    raw_shards_dir=raw_dir,
                    output_dir=str(smoke_out),
                    model_name=args.model_name,
                    splits=["restval"],
                    max_restval_shards=1,
                    max_train_shards=0,
                    val_size=3,
                    seed=args.seed,
                    vision_batch_size=min(args.vision_batch_size, 8),
                    text_batch_size=min(args.text_batch_size, 16),
                    device_pref=args.device,
                    local_shards_only=True,
                )
            logger.info("[SMOKE-TEST OK] Summary: %s", json.dumps(asdict(summary), ensure_ascii=False))
            return 0

        prepare_visual_coco(
            xtd10_names_file=args.xtd10_names_file,
            raw_shards_dir=args.raw_shards_dir,
            output_dir=args.output_dir,
            repo_id=args.repo_id,
            model_name=args.model_name,
            splits=args.splits,
            max_restval_shards=args.max_restval_shards,
            max_train_shards=args.max_train_shards,
            limit_images=args.limit_images,
            val_size=args.val_size,
            seed=args.seed,
            vision_batch_size=args.vision_batch_size,
            text_batch_size=args.text_batch_size,
            device_pref=args.device,
            local_shards_only=args.local_shards_only,
        )
        return 0
    except Exception as exc:
        logger.exception("Visual COCO preparation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
