#!/usr/bin/env python3
"""
Дистилляция Recall — мультимодальный и мультиязычный эвалюатор эпох (Задача 018).
Запускает комплексную оценку модели-Студента после каждой эпохи обучения:
1. Мульти-метрическое сравнение «Студент vs Учитель»: Cosine, L2, L1, Dot Product и угол (град.).
2. Анизотропия представлений (off-diagonal cosine для Teacher EN, Student RU, Student MIX).
3. Негативный стресс-тест: 10 контрастных пар для замера семантического зазора.
4. Визуальный поиск по галерее HD-фото (20 изображений из `gallery_manifest.json` по 4 срезам).
   Вычисляет Top-1/Top-3/Top-5, MRR, Mean Target Cosine и корреляцию Спирмена с Teacher EN.
5. Бейзлайны замороженного Учителя CLIP (EN ceiling и RU zero-shot).
6. Динамика по эпохам: приросты относительно прошлой эпохи и сохранение отчетов в `reports/`.
"""

import os
import sys
import glob
import json
import time
import math
import logging
from typing import Dict, List, Any, Optional, Tuple, Literal

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import CLIPTokenizer, CLIPTextModelWithProjection, CLIPProcessor, CLIPVisionModelWithProjection

# Support both direct script execution and package imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from memory_bank.contracts.experiment_pipeline_contract import (
        AnisotropyMetrics,
        GalleryRetrievalSummary,
        StressTestSummary,
    )
except ImportError:
    pass

logger = logging.getLogger("EpochEvaluator")


# 20 Fallback Concepts (used only if gallery_manifest.json is missing)
DEFAULT_CONCEPTS: List[Dict[str, str]] = [
    {
        "id": "red_sports_car",
        "filename": "red_sports_car.jpg",
        "en": "red sports car",
        "ru": "красная спортивная машина",
        "be": "чырвоная спартыўная машына",
        "mix": "red спортивная car",
    },
    {
        "id": "sleeping_cat",
        "filename": "sleeping_cat.jpg",
        "en": "sleeping cat",
        "ru": "спящий кот",
        "be": "спячы кот",
        "mix": "sleeping милый кот",
    },
    {
        "id": "cup_of_coffee",
        "filename": "cup_of_coffee.jpg",
        "en": "cup of coffee",
        "ru": "чашка кофе",
        "be": "кубак кавы",
        "mix": "hot cup of кофе",
    },
    {
        "id": "pasta_dish",
        "filename": "pasta_dish.jpg",
        "en": "plate of pasta",
        "ru": "тарелка пасты",
        "be": "талерка пасты",
        "mix": "тарелка delicious пасты",
    },
    {
        "id": "night_city",
        "filename": "night_city.jpg",
        "en": "night city skyline",
        "ru": "ночной город в огнях",
        "be": "начны горад у агнях",
        "mix": "night ночной city",
    },
    {
        "id": "snow_mountains",
        "filename": "snow_mountains.jpg",
        "en": "snow mountains",
        "ru": "заснеженные горы",
        "be": "заснежаныя горы",
        "mix": "snowy снежные mountains",
    },
    {
        "id": "tropical_beach",
        "filename": "tropical_beach.jpg",
        "en": "tropical beach",
        "ru": "тропический пляж",
        "be": "трапічны пляж",
        "mix": "tropical солнечный пляж",
    },
    {
        "id": "autumn_forest",
        "filename": "autumn_forest.jpg",
        "en": "autumn forest",
        "ru": "осенний лес",
        "be": "восеньскі лес",
        "mix": "autumn осенний forest",
    },
    {
        "id": "smiling_woman",
        "filename": "smiling_woman.jpg",
        "en": "smiling woman portrait",
        "ru": "улыбающаяся женщина",
        "be": "усмешлівая жанчына",
        "mix": "smiling веселая woman",
    },
    {
        "id": "airplane_sky",
        "filename": "airplane_sky.jpg",
        "en": "airplane flying in sky",
        "ru": "самолет в небе",
        "be": "самалёт у небе",
        "mix": "airplane летит в sky",
    },
    {
        "id": "golden_retriever",
        "filename": "golden_retriever.jpg",
        "en": "golden retriever puppy",
        "ru": "щенок золотистого ретривера",
        "be": "шчанюк залацістага рэтрывера",
        "mix": "golden ретривер puppy",
    },
    {
        "id": "ocean_waves",
        "filename": "ocean_waves.jpg",
        "en": "blue ocean waves",
        "ru": "синие океанские волны",
        "be": "сінія акіянскія хвалі",
        "mix": "ocean синие waves",
    },
    {
        "id": "vintage_clock",
        "filename": "vintage_clock.jpg",
        "en": "old vintage clock",
        "ru": "старинные винтажные часы",
        "be": "старадаўні гадзіннік",
        "mix": "vintage старинные часы",
    },
    {
        "id": "modern_kitchen",
        "filename": "modern_kitchen.jpg",
        "en": "modern kitchen interior",
        "ru": "современный интерьер кухни",
        "be": "сучасны інтэр'ер кухні",
        "mix": "modern интерьер кухни",
    },
    {
        "id": "bicycle_street",
        "filename": "bicycle_street.jpg",
        "en": "bicycle parked on street",
        "ru": "велосипед на улице",
        "be": "ровар на вуліцы",
        "mix": "bicycle стоит на street",
    },
    {
        "id": "acoustic_guitar",
        "filename": "acoustic_guitar.jpg",
        "en": "acoustic guitar",
        "ru": "акустическая гитара",
        "be": "акустычная гітара",
        "mix": "acoustic гитара wooden",
    },
    {
        "id": "red_apple",
        "filename": "red_apple.jpg",
        "en": "fresh red apple",
        "ru": "свежее красное яблоко",
        "be": "свежы чырвоны яблык",
        "mix": "fresh красное apple",
    },
    {
        "id": "starry_night_sky",
        "filename": "starry_night_sky.jpg",
        "en": "starry night sky milky way",
        "ru": "ночное звездное небо",
        "be": "начное зорнае неба",
        "mix": "starry звездное sky",
    },
    {
        "id": "yellow_taxi",
        "filename": "yellow_taxi.jpg",
        "en": "yellow taxi cab",
        "ru": "желтое такси на улице",
        "be": "жоўтае таксі на вуліцы",
        "mix": "yellow городское taxi",
    },
    {
        "id": "laptop_desk",
        "filename": "laptop_desk.jpg",
        "en": "modern laptop on wooden desk",
        "ru": "ноутбук на рабочем столе",
        "be": "ноўтбук на працоўным стале",
        "mix": "laptop на wooden столе",
    },
]

# 10 Negative / Contrastive Stress-Test Pairs (Disentanglement Verification)
NEGATIVE_STRESS_PAIRS = [
    {
        "query_ru": "красная спортивная машина",
        "pos_en": "red sports car",
        "neg_en": "cup of hot coffee",
        "desc": "Машина vs Кофе",
    },
    {
        "query_ru": "ночной город в огнях",
        "pos_en": "city skyline at night",
        "neg_en": "green forest",
        "desc": "Город ночью vs Лес",
    },
    {
        "query_ru": "спящий пушистый кот",
        "pos_en": "black cat",
        "neg_en": "snowy mountain",
        "desc": "Кот vs Заснеженная гора",
    },
    {
        "query_ru": "тарелка горячей пасты",
        "pos_en": "plate of delicious pasta",
        "neg_en": "airplane in the sky",
        "desc": "Паста vs Самолет",
    },
    {
        "query_ru": "тропический солнечный пляж",
        "pos_en": "sunset on the beach",
        "neg_en": "old vintage clock",
        "desc": "Пляж vs Старинные часы",
    },
    {
        "query_ru": "осенний парк с листьями",
        "pos_en": "autumn leaves in park",
        "neg_en": "modern kitchen interior",
        "desc": "Осенний парк vs Кухня",
    },
    {
        "query_ru": "золотистый ретривер щенок",
        "pos_en": "golden retriever puppy",
        "neg_en": "night sky full of stars",
        "desc": "Щенок ретривера vs Звездное небо",
    },
    {
        "query_ru": "свежее сочное яблоко",
        "pos_en": "fresh red apple",
        "neg_en": "bicycle on the street",
        "desc": "Яблоко vs Велосипед",
    },
    {
        "query_ru": "смеющийся маленький ребенок",
        "pos_en": "young child laughing",
        "neg_en": "ocean waves",
        "desc": "Ребенок vs Океанские волны",
    },
    {
        "query_ru": "улыбающаяся женщина",
        "pos_en": "smiling woman",
        "neg_en": "snowy mountain",
        "desc": "Женщина vs Снежная гора",
    },
]


def load_gallery_manifest(manifest_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Загружает 20 визуальных концептов из `gallery_manifest.json` с резервным поиском пути."""
    candidates = []
    if manifest_path:
        candidates.append(manifest_path)
    candidates.extend([
        os.path.join(PROJECT_ROOT, ".memory_bank", "contracts", "gallery_manifest.json"),
        os.path.join(CURRENT_DIR, "..", ".memory_bank", "contracts", "gallery_manifest.json"),
        os.path.join(PROJECT_ROOT, "gallery_manifest.json"),
        "gallery_manifest.json",
    ])
    for path in candidates:
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    concepts = data.get("concepts", [])
                    if concepts:
                        logger.info("Loaded %d concepts dynamically from manifest '%s'", len(concepts), path)
                        return concepts
            except Exception as e:
                logger.warning("Failed to parse manifest at '%s': %s", path, e)
    logger.warning("No gallery manifest found in candidate paths. Falling back to built-in default concepts.")
    return DEFAULT_CONCEPTS


def compute_offdiagonal_cosine(embeddings: torch.Tensor) -> float:
    """
    Вычисляет средний внедиагональный косинус между эмбеддингами.
    Используется для оценки анизотропии и выявления коллапса представлений (Mode Collapse):
    изотропное пространство близко к 0.0, схлопнутый конус — к 1.0.
    """
    N = embeddings.size(0)
    if N <= 1:
        return 0.0
    norm_embs = F.normalize(embeddings.float(), p=2, dim=-1)
    sim_matrix = torch.matmul(norm_embs, norm_embs.t())
    mask = ~torch.eye(N, dtype=torch.bool, device=embeddings.device)
    return float(sim_matrix[mask].mean().item())


def normalize_yo_text(text: str) -> str:
    """Нормализует русские «ё/Ё» в «е/Е» для единообразия токенизации и бенчмарков."""
    return str(text).replace("ё", "е").replace("Ё", "Е")


def compute_t2i_retrieval_metrics(
    query_embs: torch.Tensor,
    image_embs: torch.Tensor,
    language: str = "en",
    teacher_en_embs: Optional[torch.Tensor] = None,
    target_indices: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Вычисляет метрики поиска «текст -> изображение» согласно контракту LanguageRetrievalMetrics:
    `recall_at_1`, `recall_at_5`, `recall_at_10` (0–100%), `mrr` (0–1),
    `mean_diag_cos`, `mean_offdiag_query_cos` и опциональный `mean_cos_with_teacher_en`.
    """
    num_queries = int(query_embs.size(0))
    num_images = int(image_embs.size(0))
    if num_queries == 0 or num_images == 0:
        return {
            "language": language,
            "num_queries": num_queries,
            "num_images": num_images,
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "mrr": 0.0,
            "mean_diag_cos": 0.0,
            "mean_offdiag_query_cos": 0.0,
            "mean_cos_with_teacher_en": None,
        }

    q = F.normalize(query_embs.detach().float().cpu(), p=2, dim=-1)
    v = F.normalize(image_embs.detach().float().cpu(), p=2, dim=-1)
    sim = torch.matmul(q, v.t())

    if target_indices is None:
        targets = torch.arange(num_queries, dtype=torch.long)
    else:
        targets = target_indices.detach().long().cpu()

    ranked_indices = torch.argsort(sim, dim=1, descending=True)
    matches = ranked_indices == targets.unsqueeze(1)
    ranks = (matches.nonzero(as_tuple=False)[:, 1] + 1).float()

    r1 = float((ranks <= 1).float().mean().item() * 100.0)
    r5 = float((ranks <= 5).float().mean().item() * 100.0)
    r10 = float((ranks <= 10).float().mean().item() * 100.0)
    mrr = float((1.0 / ranks).mean().item())
    diag_cos = float(torch.gather(sim, 1, targets.unsqueeze(1)).mean().item())
    offdiag_cos = compute_offdiagonal_cosine(q)

    mean_cos_teacher = None
    if teacher_en_embs is not None and teacher_en_embs.size(0) == num_queries:
        t = F.normalize(teacher_en_embs.detach().float().cpu(), p=2, dim=-1)
        mean_cos_teacher = float(F.cosine_similarity(q, t, dim=-1).mean().item())

    return {
        "language": language,
        "num_queries": num_queries,
        "num_images": num_images,
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "mrr": round(mrr, 6),
        "mean_diag_cos": round(diag_cos, 6),
        "mean_offdiag_query_cos": round(offdiag_cos, 6),
        "mean_cos_with_teacher_en": round(mean_cos_teacher, 6) if mean_cos_teacher is not None else None,
    }


def compute_anisotropy(
    teacher_en_embs: torch.Tensor,
    student_ru_embs: torch.Tensor,
    student_mix_embs: torch.Tensor,
) -> Dict[str, float]:
    """Вычисляет метрики анизотропии представлений по контракту `experiment_pipeline_contract.py`."""
    return {
        "teacher_en_offdiag_cos": compute_offdiagonal_cosine(teacher_en_embs),
        "student_ru_offdiag_cos": compute_offdiagonal_cosine(student_ru_embs),
        "student_mix_offdiag_cos": compute_offdiagonal_cosine(student_mix_embs),
    }


def compute_spearman_corr(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Вычисляет ранговую корреляцию Спирмена между двумя одномерными векторами близости."""
    if len(x) < 2 or len(y) < 2:
        return None
    try:
        from scipy.stats import spearmanr
        res = spearmanr(x, y)
        stat = getattr(res, "statistic", None)
        if stat is None:
            stat = res[0]
        if np.isnan(stat):
            return None
        return float(stat)
    except Exception:
        try:
            rx = np.argsort(np.argsort(x)).astype(float)
            ry = np.argsort(np.argsort(y)).astype(float)
            vx = rx - rx.mean()
            vy = ry - ry.mean()
            denom = np.sqrt(np.sum(vx ** 2) * np.sum(vy ** 2))
            if denom < 1e-12:
                return None
            corr = np.sum(vx * vy) / denom
            return float(corr)
        except Exception:
            return None


class EpochEvaluator:
    """
    Комплексный мультимодальный и мультиязычный эвалюатор, выполняемый в конце каждой эпохи.
    Сохраняет полные академические отчеты и графики в `reports/`.
    """
    def __init__(
        self,
        gallery_dir: str,
        reports_dir: str,
        charts_dir: str,
        device: torch.device,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        manifest_path: Optional[str] = None,
    ):
        self.gallery_dir = gallery_dir
        self.reports_dir = reports_dir
        self.charts_dir = charts_dir
        self.device = device
        self.clip_model_name = clip_model_name

        self.eval_reports_dir = os.path.join(self.reports_dir, "epoch_evaluations")
        os.makedirs(self.eval_reports_dir, exist_ok=True)
        os.makedirs(os.path.join(self.charts_dir, "1_Отдельные_эпохи"), exist_ok=True)
        os.makedirs(os.path.join(self.charts_dir, "2_Объединенные_прогрессии"), exist_ok=True)

        self.history: List[Dict[str, Any]] = []

        # 1. Load concepts dynamically from contract manifest
        self.concepts = load_gallery_manifest(manifest_path)
        self.benchmark_queries = [
            {
                "en": c["en"],
                "ru": c["ru"],
                "be": c.get("be", c["ru"]),
                "mix": c.get("mix", c["ru"]),
            }
            for c in self.concepts
        ]
        self.gallery_cases = [
            {
                "target_file": c.get("filename", f"{c.get('id', 'concept')}.jpg"),
                "en": c["en"],
                "ru": c["ru"],
                "be": c.get("be", c["ru"]),
                "mix": c.get("mix", c["ru"]),
            }
            for c in self.concepts
        ]

        logger.info("Initializing EpochEvaluator CLIP Teacher models on device %s...", self.device)
        try:
            self.clip_tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_name)
            self.clip_text_model = CLIPTextModelWithProjection.from_pretrained(self.clip_model_name).to(self.device)
            self.clip_text_model.eval()

            self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self.clip_vision_model = CLIPVisionModelWithProjection.from_pretrained(self.clip_model_name).to(self.device)
            self.clip_vision_model.eval()
            logger.info("CLIP models loaded successfully.")
        except Exception as e:
            logger.error("Failed to load CLIP models: %s", str(e), exc_info=True)
            raise

        self._precompute_teacher_text_embeddings()
        self._precompute_stress_test_embeddings()
        self._precompute_gallery_image_embeddings()
        self._precompute_teacher_visual_baselines()

    def _precompute_teacher_text_embeddings(self):
        """Предвычисляет замороженные текстовые эмбеддинги Учителя для контрольных запросов (EN и RU)."""
        logger.info("Precomputing teacher embeddings for %d benchmark queries...", len(self.benchmark_queries))
        en_texts = [q["en"] for q in self.benchmark_queries]
        ru_texts = [q["ru"] for q in self.benchmark_queries]
        try:
            inputs_en = self.clip_tokenizer(en_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            inputs_ru = self.clip_tokenizer(ru_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out_en = self.clip_text_model(**inputs_en)
                out_ru = self.clip_text_model(**inputs_ru)
                self.teacher_text_embs_en = F.normalize(out_en.text_embeds, p=2, dim=-1).cpu()
                self.teacher_text_embs_ru = F.normalize(out_ru.text_embeds, p=2, dim=-1).cpu()
            self.teacher_text_embs = self.teacher_text_embs_en
            logger.info("Teacher text embeddings precomputed: shape %s", self.teacher_text_embs_en.shape)
        except Exception as e:
            logger.error("Failed to precompute teacher text embeddings: %s", str(e), exc_info=True)
            raise

    def _precompute_stress_test_embeddings(self):
        """Предвычисляет замороженные эмбеддинги Учителя для 10 позитивных и негативных стресс-пар."""
        logger.info("Precomputing teacher embeddings for %d negative stress pairs...", len(NEGATIVE_STRESS_PAIRS))
        pos_texts = [p["pos_en"] for p in NEGATIVE_STRESS_PAIRS]
        neg_texts = [p["neg_en"] for p in NEGATIVE_STRESS_PAIRS]

        try:
            inp_pos = self.clip_tokenizer(pos_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            inp_neg = self.clip_tokenizer(neg_texts, padding=True, truncation=True, return_tensors="pt").to(self.device)

            with torch.no_grad():
                out_pos = self.clip_text_model(**inp_pos)
                out_neg = self.clip_text_model(**inp_neg)
                self.stress_pos_embs = F.normalize(out_pos.text_embeds, p=2, dim=-1).cpu()
                self.stress_neg_embs = F.normalize(out_neg.text_embeds, p=2, dim=-1).cpu()

            logger.info("Stress test teacher embeddings precomputed.")
        except Exception as e:
            logger.error("Failed precomputing stress test embeddings: %s", str(e), exc_info=True)
            raise

    def _precompute_gallery_image_embeddings(self):
        """Предвычисляет L2-нормализованные CLIP-векторы для 20 HD-фотографий галереи."""
        logger.info("Scanning gallery images in '%s'...", self.gallery_dir)
        image_paths = sorted(
            glob.glob(os.path.join(self.gallery_dir, "*.jpg"))
            + glob.glob(os.path.join(self.gallery_dir, "*.jpeg"))
            + glob.glob(os.path.join(self.gallery_dir, "*.png"))
        )
        if not image_paths:
            logger.warning("No gallery images found in %s! Visual retrieval will be skipped.", self.gallery_dir)
            self.gallery_image_paths = []
            self.gallery_image_names = []
            self.gallery_image_embs = None
            return

        self.gallery_image_paths = image_paths
        self.gallery_image_names = [os.path.basename(p) for p in image_paths]
        logger.info("Found %d gallery images: %s", len(image_paths), self.gallery_image_names)

        images = []
        for p in image_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception as e:
                logger.error("Failed to load image %s: %s", p, str(e))
                raise

        try:
            inputs = self.clip_processor(images=images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                img_out = self.clip_vision_model(**inputs)
                img_embs = F.normalize(img_out.image_embeds, p=2, dim=-1)
            self.gallery_image_embs = img_embs.cpu()
            logger.info("Gallery image embeddings precomputed: shape %s", self.gallery_image_embs.shape)
        except Exception as e:
            logger.error("Failed to encode gallery images: %s", str(e), exc_info=True)
            raise

    def _precompute_teacher_visual_baselines(self):
        """
        Предвычисляет бейзлайны визуального поиска Учителя CLIP для английского и русского языков:
        верхнюю границу качества (Teacher EN) и недистиллированный zero-shot (Teacher RU).
        """
        self.teacher_baselines: Dict[str, Any] = {}
        if self.gallery_image_embs is None:
            return

        for lang, t_embs in [("en", self.teacher_text_embs_en), ("ru", self.teacher_text_embs_ru)]:
            top1_correct = 0
            top3_correct = 0
            top5_correct = 0
            case_details = []
            spearman_scores = []

            for i, case in enumerate(self.gallery_cases):
                target_file = case["target_file"]
                if target_file not in self.gallery_image_names:
                    continue

                target_idx = self.gallery_image_names.index(target_file)
                q_emb = t_embs[i]
                sims = torch.matmul(self.gallery_image_embs, q_emb)
                sorted_indices = torch.argsort(sims, descending=True).tolist()

                rank = sorted_indices.index(target_idx) + 1
                target_sim = float(sims[target_idx].item())

                if rank == 1:
                    top1_correct += 1
                if rank <= 3:
                    top3_correct += 1
                if rank <= 5:
                    top5_correct += 1

                case_details.append({
                    "query": case[lang],
                    "target_file": target_file,
                    "target_rank": rank,
                    "target_cos": target_sim,
                })

                if lang == "en":
                    spearman_scores.append(1.0)
                else:
                    en_sims = torch.matmul(self.gallery_image_embs, self.teacher_text_embs_en[i]).numpy()
                    ru_sims = sims.numpy()
                    sp = compute_spearman_corr(ru_sims, en_sims)
                    if sp is not None:
                        spearman_scores.append(sp)

            total_cases = len(case_details)
            top1_acc = (top1_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            top3_acc = (top3_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            top5_acc = (top5_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            mrr = float(np.mean([1.0 / c["target_rank"] for c in case_details])) if total_cases > 0 else 0.0
            mean_target_cos = float(np.mean([c["target_cos"] for c in case_details])) if total_cases > 0 else 0.0
            mean_sp = float(np.mean(spearman_scores)) if spearman_scores else None

            self.teacher_baselines[lang] = {
                "top1_acc": top1_acc,
                "top3_acc": top3_acc,
                "top5_acc": top5_acc,
                "mrr": mrr,
                "top1_hits": top1_correct,
                "total_cases": total_cases,
                "mean_target_cos": mean_target_cos,
                "spearman_with_teacher_en": mean_sp,
            }

            logger.info(
                "Teacher Baseline [%s] -> Top-1: %.1f%% (%d/%d), Top-3: %.1f%%, MRR: %.4f, Mean Cos: %.4f, Spearman: %s",
                lang.upper(),
                top1_acc,
                top1_correct,
                total_cases,
                top3_acc,
                mrr,
                mean_target_cos,
                f"{mean_sp:.4f}" if mean_sp is not None else "N/A",
            )

    def evaluate_epoch(
        self,
        student_model: torch.nn.Module,
        tokenizer,
        epoch: int,
        val_metrics: Dict[str, float],
        device: torch.device,
        batch_logs: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """Выполняет полный набор оценочных тестов по завершении эпохи обучения."""
        logger.info("=== STARTING FULL MULTI-MODAL EVALUATION FOR EPOCH %d ===", epoch)
        student_model.eval()

        t0 = time.time()

        # 1. Multi-metric & 4-modal text alignment
        text_eval, student_embs_dict = self._evaluate_multilingual_text(student_model, tokenizer, device)

        # 2. Representation Anisotropy Metrics
        anisotropy_metrics = compute_anisotropy(
            teacher_en_embs=self.teacher_text_embs_en,
            student_ru_embs=student_embs_dict["ru"],
            student_mix_embs=student_embs_dict["mix"],
        )
        logger.info(
            "Anisotropy Metrics -> Teacher EN: %.4f | Student RU: %.4f | Student MIX: %.4f",
            anisotropy_metrics["teacher_en_offdiag_cos"],
            anisotropy_metrics["student_ru_offdiag_cos"],
            anisotropy_metrics["student_mix_offdiag_cos"],
        )

        # 3. Negative Disentanglement Stress Test
        stress_eval = self._evaluate_negative_stress_test(student_model, tokenizer, device)

        # 4. Visual Photo Retrieval Evaluation across 4 modalities
        visual_eval = self._evaluate_visual_retrieval(student_model, tokenizer, device)

        eval_duration = time.time() - t0
        logger.info("Epoch %d evaluation finished in %.2f s", epoch, eval_duration)

        # 5. Calculate Deltas vs Previous Epoch
        deltas = {}
        if self.history:
            prev = self.history[-1]
            deltas["val_loss"] = val_metrics["val_loss"] - prev["val_metrics"]["val_loss"]
            deltas["val_cos_sim"] = val_metrics["val_cos_sim"] - prev["val_metrics"]["val_cos_sim"]
            deltas["en_cos"] = text_eval["en"]["mean_cos"] - prev["text_eval"]["en"]["mean_cos"]
            deltas["ru_cos"] = text_eval["ru"]["mean_cos"] - prev["text_eval"]["ru"]["mean_cos"]
            deltas["be_cos"] = text_eval["be"]["mean_cos"] - prev["text_eval"]["be"]["mean_cos"]
            deltas["mix_cos"] = text_eval["mix"]["mean_cos"] - prev["text_eval"]["mix"]["mean_cos"]
            deltas["stress_margin"] = stress_eval["mean_margin"] - prev["stress_eval"]["mean_margin"]
            if "ru" in visual_eval and "ru" in prev.get("visual_eval", {}):
                deltas["visual_top1_ru"] = visual_eval["ru"]["top1_acc"] - prev["visual_eval"]["ru"]["top1_acc"]
                deltas["visual_mrr_ru"] = visual_eval["ru"]["mrr"] - prev["visual_eval"]["ru"]["mrr"]
            if "mix" in visual_eval and "mix" in prev.get("visual_eval", {}):
                deltas["visual_top1_mix"] = visual_eval["mix"]["top1_acc"] - prev["visual_eval"]["mix"]["top1_acc"]

        epoch_record = {
            "epoch": epoch,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "eval_duration_sec": eval_duration,
            "val_metrics": val_metrics,
            "text_eval": text_eval,
            "anisotropy": anisotropy_metrics,
            "stress_eval": stress_eval,
            "visual_eval": visual_eval,
            "teacher_baselines": self.teacher_baselines,
            "deltas": deltas,
        }
        self.history.append(epoch_record)

        # 6. Save JSON and Markdown Reports
        self._save_epoch_reports(epoch_record)
        self._update_cumulative_summary()

        # 7. Render Curves strictly in charts_dir
        if batch_logs:
            self._render_training_curves(epoch, batch_logs)

        return epoch_record

    def _evaluate_multilingual_text(
        self, student_model: torch.nn.Module, tokenizer, device: torch.device
    ) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
        """Оценивает 20 текстовых запросов по 4 языковым срезам (EN, RU, BE, MIX) относительно Учителя."""
        results = {}
        student_embs_dict = {}

        for lang in ["en", "ru", "be", "mix"]:
            texts = [q[lang] for q in self.benchmark_queries]
            t_start = time.time()

            try:
                encoded = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                with torch.no_grad():
                    student_embs = student_model(encoded["input_ids"], encoded["attention_mask"]).cpu()
                    student_embs_dict[lang] = student_embs
            except Exception as e:
                logger.error("Error during student encoding for lang %s: %s", lang, str(e), exc_info=True)
                raise

            elapsed_ms = ((time.time() - t_start) / len(texts)) * 1000.0

            # 1. Cosine similarity
            cos_sims = F.cosine_similarity(student_embs, self.teacher_text_embs_en, dim=-1).numpy()
            mean_cos = float(np.mean(cos_sims))
            min_cos = float(np.min(cos_sims))
            max_cos = float(np.max(cos_sims))
            mean_angle_deg = float(np.degrees(np.arccos(np.clip(mean_cos, -1.0, 1.0))))

            # 2. L2 Euclidean Distance
            l2_dist = torch.norm(student_embs - self.teacher_text_embs_en, p=2, dim=-1).numpy()
            mean_l2 = float(np.mean(l2_dist))

            # 3. L1 Manhattan Distance
            l1_dist = torch.norm(student_embs - self.teacher_text_embs_en, p=1, dim=-1).numpy()
            mean_l1 = float(np.mean(l1_dist))

            # 4. Dot Product
            dot_prods = torch.sum(student_embs * self.teacher_text_embs_en, dim=-1).numpy()
            mean_dot = float(np.mean(dot_prods))

            results[lang] = {
                "mean_cos": mean_cos,
                "min_cos": min_cos,
                "max_cos": max_cos,
                "mean_angle_deg": mean_angle_deg,
                "mean_l2": mean_l2,
                "mean_l1": mean_l1,
                "mean_dot": mean_dot,
                "latency_ms": elapsed_ms,
                "per_query_cos": [float(c) for c in cos_sims],
            }

        ru_be_gap = abs(results["ru"]["mean_cos"] - results["be"]["mean_cos"])
        results["ru_be_gap"] = float(ru_be_gap)

        logger.info(
            "Text Eval -> EN Cos: %.4f (L2=%.3f, %.1f°), RU Cos: %.4f (L2=%.3f, %.1f°), BE: %.4f, MIX: %.4f",
            results["en"]["mean_cos"], results["en"]["mean_l2"], results["en"]["mean_angle_deg"],
            results["ru"]["mean_cos"], results["ru"]["mean_l2"], results["ru"]["mean_angle_deg"],
            results["be"]["mean_cos"], results["mix"]["mean_cos"],
        )
        return results, student_embs_dict

    def _evaluate_negative_stress_test(
        self, student_model: torch.nn.Module, tokenizer, device: torch.device
    ) -> Dict[str, Any]:
        """
        Проверяет семантическое разделение на 10 контрастных негативных парах.
        Возвращает метрики по контракту StressTestSummary (`directional_pass_pct` и `strict_pass_pct`).
        """
        ru_texts = [p["query_ru"] for p in NEGATIVE_STRESS_PAIRS]

        try:
            enc = tokenizer(ru_texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.no_grad():
                student_embs = student_model(enc["input_ids"], enc["attention_mask"]).cpu()
        except Exception as e:
            logger.error("Failed encoding stress test queries: %s", str(e))
            raise

        pos_cos = F.cosine_similarity(student_embs, self.stress_pos_embs, dim=-1).numpy()
        neg_cos = F.cosine_similarity(student_embs, self.stress_neg_embs, dim=-1).numpy()
        margins = pos_cos - neg_cos

        pairs_details = []
        for i, pair in enumerate(NEGATIVE_STRESS_PAIRS):
            p_cos = float(pos_cos[i])
            n_cos = float(neg_cos[i])
            margin = float(margins[i])
            directional_pass = margin > 0.0
            strict_pass = margin > 0.15

            pairs_details.append({
                "desc": pair["desc"],
                "query_ru": pair["query_ru"],
                "pos_en": pair["pos_en"],
                "neg_en": pair["neg_en"],
                "pos_cos": p_cos,
                "neg_cos": n_cos,
                "margin": margin,
                "directional_pass": directional_pass,
                "strict_pass": strict_pass,
                "passed": directional_pass,
            })

        mean_pos = float(np.mean(pos_cos))
        mean_neg = float(np.mean(neg_cos))
        mean_margin = float(np.mean(margins))
        directional_pass_pct = float(np.mean([1.0 if p["directional_pass"] else 0.0 for p in pairs_details])) * 100.0
        strict_pass_pct = float(np.mean([1.0 if p["strict_pass"] else 0.0 for p in pairs_details])) * 100.0

        logger.info(
            "Stress Test -> Mean Pos Cos: %.4f | Mean Neg Cos: %.4f | Semantic Margin: %.4f | Directional Pass: %.1f%% | Strict Pass: %.1f%%",
            mean_pos, mean_neg, mean_margin, directional_pass_pct, strict_pass_pct,
        )

        return {
            "mean_pos_cos": mean_pos,
            "mean_neg_cos": mean_neg,
            "mean_margin": mean_margin,
            "directional_pass_pct": directional_pass_pct,
            "strict_pass_pct": strict_pass_pct,
            "pass_rate_pct": directional_pass_pct,
            "pairs": pairs_details,
        }

    def _evaluate_visual_retrieval(
        self, student_model: torch.nn.Module, tokenizer, device: torch.device
    ) -> Dict[str, Any]:
        """
        Оценивает визуальный поиск по реальным HD-фотографиям в 4 языковых срезах.
        Соответствует контракту GalleryRetrievalSummary: `top1_acc`, `top3_acc`, `top5_acc`,
        `mrr`, `top1_hits`, `total_cases`, `mean_target_cos`, `spearman_with_teacher_en`.
        """
        if self.gallery_image_embs is None or len(self.gallery_image_names) == 0:
            return {"status": "skipped", "reason": "No gallery images"}

        visual_results: Dict[str, Any] = {}

        for lang, lang_name in [("en", "English"), ("ru", "Русский"), ("be", "Беларуская"), ("mix", "Code-Switching")]:
            top1_correct = 0
            top3_correct = 0
            top5_correct = 0
            case_details = []
            spearman_corrs = []

            for i, case in enumerate(self.gallery_cases):
                query = case[lang]
                target_file = case["target_file"]

                if target_file not in self.gallery_image_names:
                    continue

                target_idx = self.gallery_image_names.index(target_file)

                # Student encode text query
                try:
                    enc = tokenizer([query], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                    with torch.no_grad():
                        q_emb = student_model(enc["input_ids"], enc["attention_mask"]).cpu().squeeze(0)
                except Exception as e:
                    logger.error("Failed encoding visual query '%s': %s", query, str(e))
                    raise

                sims = torch.matmul(self.gallery_image_embs, q_emb)
                sorted_indices = torch.argsort(sims, descending=True).tolist()

                rank = sorted_indices.index(target_idx) + 1
                top1_idx = sorted_indices[0]
                top1_file = self.gallery_image_names[top1_idx]
                top1_sim = float(sims[top1_idx].item())
                target_sim = float(sims[target_idx].item())

                # Find best false competitor
                false_idx = sorted_indices[1] if top1_idx == target_idx else top1_idx
                false_sim = float(sims[false_idx].item())
                retrieval_margin = target_sim - false_sim

                is_top1 = (rank == 1)
                is_top3 = (rank <= 3)
                is_top5 = (rank <= 5)

                if is_top1:
                    top1_correct += 1
                if is_top3:
                    top3_correct += 1
                if is_top5:
                    top5_correct += 1

                # Calculate Spearman rank correlation with Teacher EN similarity vector
                if i < len(self.teacher_text_embs_en):
                    t_en_sims = torch.matmul(self.gallery_image_embs, self.teacher_text_embs_en[i]).numpy()
                    s_sims = sims.numpy()
                    sp = compute_spearman_corr(s_sims, t_en_sims)
                    if sp is not None:
                        spearman_corrs.append(sp)

                case_details.append({
                    "query": query,
                    "target_file": target_file,
                    "target_rank": rank,
                    "target_cos": target_sim,
                    "top1_file": top1_file,
                    "top1_cos": top1_sim,
                    "retrieval_margin": retrieval_margin,
                    "is_top1": is_top1,
                    "is_top3": is_top3,
                    "is_top5": is_top5,
                })

            total_cases = len(case_details)
            top1_acc = (top1_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            top3_acc = (top3_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            top5_acc = (top5_correct / total_cases) * 100.0 if total_cases > 0 else 0.0
            mrr = float(np.mean([1.0 / c["target_rank"] for c in case_details])) if total_cases > 0 else 0.0
            mean_target_cos = float(np.mean([c["target_cos"] for c in case_details])) if total_cases > 0 else 0.0
            mean_spearman = float(np.mean(spearman_corrs)) if spearman_corrs else None

            visual_results[lang] = {
                "top1_acc": top1_acc,
                "top3_acc": top3_acc,
                "top5_acc": top5_acc,
                "mrr": mrr,
                "top1_hits": top1_correct,
                "total_cases": total_cases,
                "mean_target_cos": mean_target_cos,
                "spearman_with_teacher_en": mean_spearman,
                "cases": case_details,
            }

            logger.info(
                "Visual [%s] -> Top-1: %.1f%% (%d/%d), Top-3: %.1f%%, Top-5: %.1f%%, MRR: %.4f, Mean Target Cos: %.4f, Spearman: %s",
                lang_name,
                top1_acc,
                top1_correct,
                total_cases,
                top3_acc,
                top5_acc,
                mrr,
                mean_target_cos,
                f"{mean_spearman:.4f}" if mean_spearman is not None else "N/A",
            )

        visual_results["teacher_baselines"] = self.teacher_baselines
        return visual_results

    def _save_epoch_reports(self, record: Dict[str, Any]):
        """Сохраняет отчет за эпоху в форматах JSON и Markdown."""
        ep = record["epoch"]
        json_path = os.path.join(self.eval_reports_dir, f"epoch_{ep}_eval.json")
        md_path = os.path.join(self.eval_reports_dir, f"epoch_{ep}_eval.md")

        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
            logger.info("Saved epoch evaluation JSON: %s", json_path)
        except Exception as e:
            logger.error("Failed saving epoch JSON: %s", str(e))

        try:
            vm = record["val_metrics"]
            te = record["text_eval"]
            an = record.get("anisotropy", {})
            se = record["stress_eval"]
            ve = record["visual_eval"]
            tb = record.get("teacher_baselines", {})
            d = record["deltas"]

            md_lines = [
                f"# Академический отчет тестирования — Эпоха {ep}",
                f"- **Дата/время:** `{record['timestamp']}`",
                f"- **Время тестирования:** `{record['eval_duration_sec']:.2f}` сек",
                "",
                "## 1. Валидационные потери обучения (Loss & Regularization)",
                "| Метрика | Значение | $\\Delta$ к пред. эпохе | Интерпретация |",
                "| :--- | :--- | :--- | :--- |",
                f"| **Val Total Loss** | `{vm['val_loss']:.4f}` | `{d.get('val_loss', 0.0):+.4f}` | Комбинированный лосс |",
                f"| **Val Cosine Sim** | `{vm['val_cos_sim']:.4f}` | `{d.get('val_cos_sim', 0.0):+.4f}` | Среднее косинусное выравнивание |",
                f"| **Val MSE Loss** | `{vm['val_mse']:.6f}` | — | Сохранение абсолютного масштаба векторов |",
                "",
                "## 2. Метрики анизотропии представлений (Anisotropy & Mode Collapse Protection)",
                "| Представление | Средний off-diagonal косинус | Интерпретация геометрического конуса |",
                "| :--- | :--- | :--- |",
                f"| **Teacher CLIP (EN)** | `{an.get('teacher_en_offdiag_cos', 0.0):.4f}` | Эталонная дисперсия CLIP space |",
                f"| **Student (RU)** | `{an.get('student_ru_offdiag_cos', 0.0):.4f}` | Дисперсия русскоязычных эмбеддингов |",
                f"| **Student (MIX)** | `{an.get('student_mix_offdiag_cos', 0.0):.4f}` | Дисперсия code-switching эмбеддингов |",
                "",
                "## 3. Мульти-метрическое сравнение «Студент vs Учитель» по 4 языковым срезам",
                "| Языковой срез | Cosine Sim | Угол $\\theta^\\circ$ | Евклидово $L_2$ | Манхэттен $L_1$ | Скалярное $s \\cdot t$ | Задержка | $\\Delta$ Cos |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                f"| **English (Identity)** | `{te['en']['mean_cos']:.4f}` | `{te['en']['mean_angle_deg']:.1f}°` | `{te['en']['mean_l2']:.3f}` | `{te['en']['mean_l1']:.1f}` | `{te['en']['mean_dot']:.4f}` | `{te['en']['latency_ms']:.2f} мс` | `{d.get('en_cos', 0.0):+.4f}` |",
                f"| **Русский (Cross-lingual)** | `{te['ru']['mean_cos']:.4f}` | `{te['ru']['mean_angle_deg']:.1f}°` | `{te['ru']['mean_l2']:.3f}` | `{te['ru']['mean_l1']:.1f}` | `{te['ru']['mean_dot']:.4f}` | `{te['ru']['latency_ms']:.2f} мс` | `{d.get('ru_cos', 0.0):+.4f}` |",
                f"| **Беларуская (Zero-shot)** | `{te['be']['mean_cos']:.4f}` | `{te['be']['mean_angle_deg']:.1f}°` | `{te['be']['mean_l2']:.3f}` | `{te['be']['mean_l1']:.1f}` | `{te['be']['mean_dot']:.4f}` | `{te['be']['latency_ms']:.2f} мс` | `{d.get('be_cos', 0.0):+.4f}` |",
                f"| **Смешанный (Code-Switching)** | `{te['mix']['mean_cos']:.4f}` | `{te['mix']['mean_angle_deg']:.1f}°` | `{te['mix']['mean_l2']:.3f}` | `{te['mix']['mean_l1']:.1f}` | `{te['mix']['mean_dot']:.4f}` | `{te['mix']['latency_ms']:.2f} мс` | `{d.get('mix_cos', 0.0):+.4f}` |",
                f"| *Разрыв RU vs BE* | `{te['ru_be_gap']:.4f}` | — | — | — | — | — | — |",
                "",
                "## 4. Стресс-тест на контрастность и защиту от коллапса (Negative Disentanglement)",
                f"> **Средний позитивный $\\cos$:** `{se['mean_pos_cos']:.4f}` | **Средний негативный $\\cos$:** `{se['mean_neg_cos']:.4f}`",
                f"> **Семантический зазор (Margin):** `{se['mean_margin']:.4f}` (Дельта: `{d.get('stress_margin', 0.0):+.4f}`)",
                f"> **Directional Pass (>0.0):** `{se.get('directional_pass_pct', 0.0):.1f}%` | **Strict Pass (>0.15):** `{se.get('strict_pass_pct', 0.0):.1f}%`",
                "",
                "| Контрольная пара | Запрос (RU) | Позитив Учителя | Негатив Учителя | $\\cos_{\\text{pos}}$ | $\\cos_{\\text{neg}}$ | Зазор $\\Delta$ | Directional | Strict |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]

            for p in se["pairs"]:
                dir_st = "PASS" if p.get("directional_pass", p.get("passed", False)) else "FAIL"
                str_st = "PASS" if p.get("strict_pass", False) else "FAIL"
                md_lines.append(
                    f"| {p['desc']} | \"{p['query_ru']}\" | \"{p['pos_en']}\" | \"{p['neg_en']}\" | `{p['pos_cos']:.4f}` | `{p['neg_cos']:.4f}` | **`{p['margin']:+.4f}`** | **{dir_st}** | **{str_st}** |"
                )

            if "ru" in ve and isinstance(ve["ru"], dict) and "top1_acc" in ve["ru"]:
                md_lines.extend([
                    "",
                    "## 5. Визуальный поиск по галерее HD-фотографий",
                    "| Модальность / Модель | Top-1 Точность (%) | Top-3 Точность (%) | Top-5 Точность (%) | MRR | Mean Target Cos | Spearman (vs Teacher EN) |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])

                if "en" in tb and tb["en"]:
                    t_en = tb["en"]
                    md_lines.append(
                        f"| *Teacher CLIP (EN, Ceiling)* | `{t_en['top1_acc']:.1f}%` ({t_en['top1_hits']}/{t_en['total_cases']}) | `{t_en['top3_acc']:.1f}%` | `{t_en.get('top5_acc', 0.0):.1f}%` | `{t_en.get('mrr', 0.0):.4f}` | `{t_en.get('mean_target_cos', 0.0):.4f}` | `1.0000` |"
                    )
                if "ru" in tb and tb["ru"]:
                    t_ru = tb["ru"]
                    sp_str = f"`{t_ru['spearman_with_teacher_en']:.4f}`" if t_ru.get("spearman_with_teacher_en") is not None else "—"
                    md_lines.append(
                        f"| *Teacher CLIP (RU, Zero-Shot)* | `{t_ru['top1_acc']:.1f}%` ({t_ru['top1_hits']}/{t_ru['total_cases']}) | `{t_ru['top3_acc']:.1f}%` | `{t_ru.get('top5_acc', 0.0):.1f}%` | `{t_ru.get('mrr', 0.0):.4f}` | `{t_ru.get('mean_target_cos', 0.0):.4f}` | {sp_str} |"
                    )

                for l_key, l_name in [("en", "Student EN"), ("ru", "Student RU"), ("be", "Student BE"), ("mix", "Student MIX")]:
                    if l_key in ve and isinstance(ve[l_key], dict) and "top1_acc" in ve[l_key]:
                        v_data = ve[l_key]
                        sp_val = f"`{v_data['spearman_with_teacher_en']:.4f}`" if v_data.get("spearman_with_teacher_en") is not None else "—"
                        md_lines.append(
                            f"| **{l_name}** | `{v_data['top1_acc']:.1f}%` ({v_data['top1_hits']}/{v_data['total_cases']}) | `{v_data['top3_acc']:.1f}%` | `{v_data.get('top5_acc', 0.0):.1f}%` | `{v_data.get('mrr', 0.0):.4f}` | `{v_data.get('mean_target_cos', 0.0):.4f}` | {sp_val} |"
                        )

                if "cases" in ve.get("ru", {}):
                    md_lines.extend([
                        "",
                        "### Детализация выдачи галереи (Русский язык)",
                        "| Запрос | Ожидаемое фото | Ранг | Косинус цели | Лучшее в выдаче | Косинус лучшего | Зазор | Результат |",
                        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                    ])
                    for c in ve["ru"]["cases"]:
                        res_str = "PASS [Top-1]" if c["is_top1"] else f"FAIL (Ранг {c['target_rank']})"
                        md_lines.append(
                            f"| \"{c['query']}\" | `{c['target_file']}` | {c['target_rank']} | `{c['target_cos']:.4f}` | `{c['top1_file']}` | `{c['top1_cos']:.4f}` | `{c['retrieval_margin']:+.4f}` | **{res_str}** |"
                        )

            with open(md_path, "w", encoding="utf-8") as f:
                f.write("\n".join(md_lines) + "\n")
            logger.info("Saved epoch evaluation Markdown: %s", md_path)
        except Exception as e:
            logger.error("Failed saving epoch Markdown: %s", str(e), exc_info=True)

    def _update_cumulative_summary(self):
        """Обновляет накопительную матрицу метрик по всем эпохам."""
        cum_path = os.path.join(self.eval_reports_dir, "cumulative_summary.md")
        lines = [
            "# Сводная матрица эволюции модели-Студента по эпохам (Recall Distillation)",
            "",
            "| Эпоха | Val Loss | Val Cos | RU Cos | BE Cos | MIX Cos | $L_2$ Dist | Семант. Margin | HD Галерея Top-1 (RU) | HD Галерея MRR (RU) | Anisotropy (RU) | Файл весов |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]

        for rec in self.history:
            ep = rec["epoch"]
            vm = rec["val_metrics"]
            te = rec["text_eval"]
            se = rec["stress_eval"]
            ve = rec.get("visual_eval", {})
            an = rec.get("anisotropy", {})
            chk = f"`student_epoch_{ep}.pt`"

            ru_top1_str = f"{ve['ru']['top1_acc']:.1f}% ({ve['ru']['top1_hits']}/{ve['ru']['total_cases']})" if "ru" in ve and isinstance(ve["ru"], dict) and "top1_acc" in ve["ru"] else "N/A"
            ru_mrr_str = f"`{ve['ru']['mrr']:.4f}`" if "ru" in ve and isinstance(ve["ru"], dict) and "mrr" in ve["ru"] else "N/A"
            ru_aniso_str = f"`{an.get('student_ru_offdiag_cos', 0.0):.4f}`"

            lines.append(
                f"| **{ep}** | `{vm['val_loss']:.4f}` | `{vm['val_cos_sim']:.4f}` | `{te['ru']['mean_cos']:.4f}` | `{te['be']['mean_cos']:.4f}` | `{te['mix']['mean_cos']:.4f}` | `{te['ru']['mean_l2']:.3f}` | **`{se['mean_margin']:+.4f}`** | **{ru_top1_str}** | {ru_mrr_str} | {ru_aniso_str} | {chk} |"
            )

        try:
            with open(cum_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            logger.info("Updated cumulative summary table: %s", cum_path)
        except Exception as e:
            logger.error("Failed to update cumulative summary: %s", str(e))

    def _render_training_curves(self, current_epoch: int, batch_logs: Dict[str, List[float]]):
        """Строит и сохраняет графики сходимости эпохи в каталоге графиков."""
        try:
            plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

            steps = list(range(1, len(batch_logs["loss"]) + 1))
            losses = batch_logs["loss"]
            cosines = batch_logs["cos"]

            # 1. Single epoch curves
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
            fig.suptitle(f"Recall Distillation — Эпоха {current_epoch}", fontsize=13, fontweight="bold")

            ax1.plot(steps, losses, color="#ff9999", alpha=0.4, label="Raw Loss")
            if len(losses) > 10:
                smoothed_loss = np.convolve(losses, np.ones(10) / 10, mode="valid")
                ax1.plot(range(10, len(losses) + 1), smoothed_loss, color="#d62728", linewidth=2, label="Smoothed Loss")
            ax1.set_title(f"Функция потерь (Loss) — Эпоха {current_epoch}", fontweight="bold")
            ax1.set_xlabel("Номер батча")
            ax1.set_ylabel("Total Loss")
            ax1.grid(True, linestyle="--", alpha=0.6)
            ax1.legend(loc="upper right")

            ax2.plot(steps, cosines, color="#99ccff", alpha=0.4, label="Raw Cosine")
            if len(cosines) > 10:
                smoothed_cos = np.convolve(cosines, np.ones(10) / 10, mode="valid")
                ax2.plot(range(10, len(cosines) + 1), smoothed_cos, color="#1f77b4", linewidth=2, label="Smoothed Cosine")
            ax2.set_title(f"Косинусное сходство со Скрытым Пространством CLIP — Эпоха {current_epoch}", fontweight="bold")
            ax2.set_xlabel("Номер батча")
            ax2.set_ylabel("Cosine Similarity")
            ax2.grid(True, linestyle="--", alpha=0.6)
            ax2.legend(loc="lower right")

            plt.tight_layout()
            single_path = os.path.join(self.charts_dir, "1_Отдельные_эпохи", f"epoch_{current_epoch}.png")
            plt.savefig(single_path, bbox_inches="tight")
            plt.close()

            # 2. Combined Progression
            if len(self.history) >= 2:
                comb_path = os.path.join(self.charts_dir, "2_Объединенные_прогрессии", f"epochs_1_to_{current_epoch}_combined.png")
                fig, (ax_l, ax_c) = plt.subplots(2, 1, figsize=(15, 9), dpi=150, sharex=True)
                fig.suptitle(f"Recall Distillation — Прогрессия обучения: Эпохи 1 — {current_epoch}", fontsize=14, fontweight="bold")

                ep_indices = [r["epoch"] for r in self.history]
                v_losses = [r["val_metrics"]["val_loss"] for r in self.history]
                v_cosines = [r["val_metrics"]["val_cos_sim"] for r in self.history]
                ru_hits = [r.get("visual_eval", {}).get("ru", {}).get("top1_acc", 0.0) for r in self.history]
                mix_hits = [r.get("visual_eval", {}).get("mix", {}).get("top1_acc", 0.0) for r in self.history]
                margins = [r["stress_eval"]["mean_margin"] for r in self.history]

                ax_l.plot(ep_indices, v_losses, marker="o", color="#d62728", linewidth=2.5, label="Validation Loss")
                ax_l.set_title("Сходимость Validation Loss по эпохам", fontweight="bold")
                ax_l.set_ylabel("Loss")
                ax_l.grid(True, linestyle="--", alpha=0.6)
                ax_l.legend()

                ax_c.plot(ep_indices, v_cosines, marker="s", color="#1f77b4", linewidth=2.5, label="Val Cosine Sim")
                ax_c.plot(ep_indices, [h / 100.0 for h in ru_hits], marker="^", color="#2ca02c", linewidth=2.5, label="HD Gallery Top-1 (RU)")
                ax_c.plot(ep_indices, [h / 100.0 for h in mix_hits], marker="v", color="#ff7f0e", linewidth=2.5, label="HD Gallery Top-1 (MIX)")
                ax_c.plot(ep_indices, margins, marker="d", color="#9467bd", linewidth=2.0, linestyle="--", label="Semantic Margin")
                ax_c.set_title("Динамика согласования, семантического зазора и точности поиска", fontweight="bold")
                ax_c.set_xlabel("Номер эпохи")
                ax_c.set_ylabel("Метрика")
                ax_c.grid(True, linestyle="--", alpha=0.6)
                ax_c.legend()

                plt.tight_layout()
                plt.savefig(comb_path, bbox_inches="tight")
                plt.close()

        except Exception as e:
            logger.error("Failed rendering curves for epoch %d: %s", current_epoch, str(e), exc_info=True)
