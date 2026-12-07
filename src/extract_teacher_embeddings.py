#!/usr/bin/env python3
"""
Recall Distillation — извлечение и кэширование эмбеддингов Teacher-модели.

Модуль извлекает и кэширует 512-мерные L2-нормализованные текстовые эмбеддинги
из замороженной Teacher-модели (текстовая проекция CLIP ViT-B/32) для всех
английских предложений параллельного корпуса:
1. Загружает предобученную Teacher-модель (CLIPTextModelWithProjection) в режиме eval на Apple Silicon MPS.
2. Формирует батчи и токенизирует английские предложения из data/train.parquet и data/val.parquet.
3. Вычисляет 512-мерные текстовые проекции в контексте torch.no_grad().
4. Выполняет строгую L2-нормализацию каждого вектора эмбеддинга.
5. Сохраняет бинарные матрицы NumPy (`data/embeddings_train.npy`, `data/embeddings_val.npy`)
   и диагностические метаданные (`data/embeddings_meta.json`).
"""

import os
import sys
import time
import json
import logging
import argparse
from typing import List, Tuple, Dict, Any, Optional

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import CLIPTokenizer, CLIPTextModelWithProjection

# Настройка структурированного логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("TeacherCache")


def get_device(preferred: Optional[str] = None) -> torch.device:
    """
    Выбирает оптимальное устройство ускорения (Apple Silicon MPS, CUDA или CPU).
    Проверяет доступность и логирует выбранный бэкенд.
    """
    if preferred and preferred.lower() != "auto":
        pref = preferred.lower()
        if pref == "mps" and torch.backends.mps.is_available():
            logger.info("Using user-preferred Apple Silicon MPS GPU acceleration.")
            return torch.device("mps")
        elif pref == "cuda" and torch.cuda.is_available():
            logger.info("Using user-preferred CUDA GPU acceleration.")
            return torch.device("cuda")
        elif pref == "cpu":
            logger.info("Using user-preferred CPU backend.")
            return torch.device("cpu")
        else:
            logger.warning(f"Preferred device '{preferred}' is not available. Falling back to auto-detection.")

    if torch.backends.mps.is_available():
        logger.info("[ACCELERATION] Apple Silicon MPS (Metal Performance Shaders) GPU detected and selected.")
        return torch.device("mps")
    elif torch.cuda.is_available():
        logger.info("[ACCELERATION] CUDA GPU detected and selected.")
        return torch.device("cuda")
    else:
        logger.info("[ACCELERATION] No GPU accelerator detected. Using standard CPU.")
        return torch.device("cpu")


def load_teacher_model(
    model_name: str = "openai/clip-vit-base-patch32",
    device: Optional[torch.device] = None
) -> Tuple[CLIPTokenizer, CLIPTextModelWithProjection]:
    """
    Загружает токенизатор и замороженную Teacher-модель с текстовой проекцией.
    Замораживает все параметры модели и переносит её на целевое устройство.
    """
    if device is None:
        device = get_device()

    logger.info(f"Loading Teacher tokenizer and model: {model_name}...")
    try:
        tokenizer = CLIPTokenizer.from_pretrained(model_name)
        model = CLIPTextModelWithProjection.from_pretrained(model_name)

        # Заморозка всех весов модели
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        model.to(device)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Teacher model successfully loaded on {device} ({total_params / 1e6:.1f}M parameters, frozen).")
        return tokenizer, model
    except Exception as exc:
        logger.exception(f"Failed to load Teacher model '{model_name}': {exc}")
        raise exc


def extract_embeddings(
    texts: List[str],
    tokenizer: CLIPTokenizer,
    model: CLIPTextModelWithProjection,
    device: torch.device,
    batch_size: int = 128,
    desc: str = "Extracting Embeddings"
) -> np.ndarray:
    """
    Извлекает 512-мерные L2-нормализованные эмбеддинги для списка текстов батчами.
    Выполняется полностью в контексте torch.no_grad() для экономии памяти и исключения графа вычислений.
    """
    if not texts:
        raise ValueError("Input text list is empty.")

    total_texts = len(texts)
    logger.info(f"Extracting embeddings for {total_texts:,} texts (batch_size={batch_size}, device={device})...")

    all_embeddings: List[np.ndarray] = []
    start_time = time.time()

    try:
        for i in tqdm(range(0, total_texts, batch_size), desc=desc, unit="batch"):
            batch_texts = texts[i : i + batch_size]
            # Заменяем пустые строки одиночным пробелом для стабильной работы токенизатора
            sanitized_batch = [t if isinstance(t, str) and t.strip() else " " for t in batch_texts]

            # Токенизация батча
            inputs = tokenizer(
                sanitized_batch,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt"
            )
            # Перенос входных тензоров на целевое устройство
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                # CLIPTextModelWithProjection возвращает .text_embeds (512-мерная проекция)
                embeds = outputs.text_embeds
                # L2-нормализация
                norm = embeds.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
                embeds = embeds / norm

                # Перенос в массив NumPy на CPU
                batch_np = embeds.detach().cpu().to(torch.float32).numpy()
                all_embeddings.append(batch_np)

        combined = np.concatenate(all_embeddings, axis=0)
        elapsed = time.time() - start_time
        fps = total_texts / elapsed if elapsed > 0 else 0
        logger.info(f"Extraction complete: {combined.shape[0]:,} embeddings in {elapsed:.2f}s ({fps:.1f} texts/sec).")
        return combined

    except Exception as exc:
        logger.exception(f"Error during embedding extraction: {exc}")
        raise exc


def verify_embeddings(embeddings: np.ndarray, name: str) -> Dict[str, Any]:
    """
    Строгая численная верификация извлечённых эмбеддингов:
    - Проверка на отсутствие NaN и Inf
    - Аудит единичной L2-нормы (максимальное отклонение от 1.0)
    - Статистические метрики распределения
    """
    if not isinstance(embeddings, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(embeddings)}")

    if len(embeddings.shape) != 2 or embeddings.shape[1] != 512:
        raise ValueError(f"{name} must have shape (N, 512), got {embeddings.shape}")

    has_nan = bool(np.isnan(embeddings).any())
    has_inf = bool(np.isinf(embeddings).any())

    if has_nan or has_inf:
        raise ValueError(f"CRITICAL: {name} contains NaN ({has_nan}) or Inf ({has_inf}) values!")

    # Вычисляем L2-нормы для каждого вектора
    norms = np.linalg.norm(embeddings, axis=1)
    max_norm_diff = float(np.max(np.abs(norms - 1.0)))
    min_norm = float(np.min(norms))
    max_norm = float(np.max(norms))
    mean_norm = float(np.mean(norms))

    if max_norm_diff > 1e-4:
        raise ValueError(f"CRITICAL: {name} vectors are not properly L2-normalized! Max diff from 1.0 is {max_norm_diff:.6f}")

    # Выборочная проверка попарного косинусного сходства для исключения коллапса эмбеддингов
    sample_size = min(500, len(embeddings))
    indices = np.random.choice(len(embeddings), size=sample_size, replace=False)
    sample_sub = embeddings[indices]
    cos_matrix = np.dot(sample_sub, sample_sub.T)
    # Исключаем диагональ
    np.fill_diagonal(cos_matrix, 0.0)
    avg_cosine = float(cos_matrix.sum() / (sample_size * (sample_size - 1)))

    stats = {
        "name": name,
        "count": int(embeddings.shape[0]),
        "dimension": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "has_nan": has_nan,
        "has_inf": has_inf,
        "mean_norm": mean_norm,
        "min_norm": min_norm,
        "max_norm": max_norm,
        "max_norm_diff_from_1": max_norm_diff,
        "sample_avg_pairwise_cosine": avg_cosine
    }

    logger.info(f"[{name} Audit] Verified {stats['count']:,} vectors. Max norm delta: {max_norm_diff:.2e}, Sample avg cos: {avg_cosine:.3f}.")
    return stats


def save_embeddings_and_meta(
    train_emb: np.ndarray,
    val_emb: np.ndarray,
    output_dir: str,
    meta: Dict[str, Any]
) -> Tuple[str, str, str]:
    """
    Сохраняет извлечённые эмбеддинги в бинарные файлы NumPy (.npy) и записывает метаданные в JSON.
    """
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "embeddings_train.npy")
    val_path = os.path.join(output_dir, "embeddings_val.npy")
    meta_path = os.path.join(output_dir, "embeddings_meta.json")

    try:
        np.save(train_path, train_emb)
        np.save(val_path, val_emb)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        train_size_mb = os.path.getsize(train_path) / (1024 * 1024)
        val_size_mb = os.path.getsize(val_path) / (1024 * 1024)

        logger.info(f"[OK] Saved train embeddings: {train_path} ({train_size_mb:.2f} MB)")
        logger.info(f"[OK] Saved val embeddings:   {val_path} ({val_size_mb:.2f} MB)")
        logger.info(f"[OK] Saved embeddings meta:  {meta_path}")

        return train_path, val_path, meta_path
    except Exception as exc:
        logger.exception(f"Failed to save embeddings or metadata: {exc}")
        raise exc


def process_embeddings(
    train_parquet_path: str = "data/train.parquet",
    val_parquet_path: str = "data/val.parquet",
    output_dir: str = "data",
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 128,
    device_pref: str = "auto",
    dry_run: bool = False
) -> Dict[str, Any]:
    """
    Полный пайплайн: загрузка данных, инициализация Teacher-модели, извлечение, верификация и кэширование эмбеддингов.
    """
    start_total_time = time.time()

    # 1. Проверка путей к датасетам
    if not os.path.exists(train_parquet_path):
        raise FileNotFoundError(f"Train parquet file not found: {train_parquet_path}")
    if not os.path.exists(val_parquet_path):
        raise FileNotFoundError(f"Val parquet file not found: {val_parquet_path}")

    logger.info("Reading parquet datasets...")
    train_df = pd.read_parquet(train_parquet_path)
    val_df = pd.read_parquet(val_parquet_path)

    if "en_text" not in train_df.columns or "en_text" not in val_df.columns:
        raise KeyError("Both train and val parquet must contain 'en_text' column.")

    train_texts = train_df["en_text"].tolist()
    val_texts = val_df["en_text"].tolist()

    if dry_run:
        logger.info("[DRY-RUN] Slicing small subset for smoke-testing (500 train, 100 val)...")
        train_texts = train_texts[:500]
        val_texts = val_texts[:100]

    logger.info(f"Target dataset sizes: Train={len(train_texts):,}, Val={len(val_texts):,}")

    # 2. Настройка устройства и загрузка модели
    device = get_device(device_pref)
    tokenizer, model = load_teacher_model(model_name=model_name, device=device)

    # 3. Извлечение эмбеддингов
    train_embeddings = extract_embeddings(
        texts=train_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        desc="Extracting Train Embeddings"
    )
    val_embeddings = extract_embeddings(
        texts=val_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        desc="Extracting Val Embeddings"
    )

    # 4. Проверка числовой корректности
    train_stats = verify_embeddings(train_embeddings, "Train Embeddings")
    val_stats = verify_embeddings(val_embeddings, "Val Embeddings")

    total_time = time.time() - start_total_time

    # 5. Сбор метаданных
    meta = {
        "model_name": model_name,
        "device": str(device),
        "total_time_seconds": round(total_time, 2),
        "batch_size": batch_size,
        "dry_run": dry_run,
        "train_stats": train_stats,
        "val_stats": val_stats
    }

    # 6. Сохранение бинарных файлов и метаданных
    save_embeddings_and_meta(train_embeddings, val_embeddings, output_dir, meta)

    return meta


def parse_args():
    """Разбирает аргументы командной строки для скрипта извлечения эмбеддингов Teacher-модели."""
    parser = argparse.ArgumentParser(description="Recall Distillation: Extract & Cache Teacher Embeddings")
    parser.add_argument("--train-parquet", type=str, default="data/train.parquet", help="Path to train.parquet")
    parser.add_argument("--val-parquet", type=str, default="data/val.parquet", help="Path to val.parquet")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for embeddings")
    parser.add_argument("--model-name", type=str, default="openai/clip-vit-base-patch32", help="HuggingFace model ID")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for embedding inference")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"], help="Hardware backend")
    parser.add_argument("--dry-run", action="store_true", help="Quick run on 500 train / 100 val samples for QA")
    return parser.parse_args()


def main() -> int:
    """Точка входа CLI для извлечения и кэширования эмбеддингов Teacher-модели."""
    args = parse_args()

    try:
        logger.info("==================================================")
        logger.info("Recall Distillation: Teacher Embedding Extraction")
        logger.info("==================================================")
        meta = process_embeddings(
            train_parquet_path=args.train_parquet,
            val_parquet_path=args.val_parquet,
            output_dir=args.output_dir,
            model_name=args.model_name,
            batch_size=args.batch_size,
            device_pref=args.device,
            dry_run=args.dry_run
        )
        logger.info("==================================================")
        logger.info(f"[SUCCESS] Teacher caching complete in {meta['total_time_seconds']}s.")
        logger.info("==================================================")
        return 0
    except Exception as exc:
        logger.exception(f"Fatal error during Teacher embedding extraction: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
