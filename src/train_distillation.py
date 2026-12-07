#!/usr/bin/env python3
"""
Recall Distillation — цикл обучения модели-ученика (Task 018 и Visual TriKD v2).
Выполняет дистилляцию кросс-язычных семантических представлений из замороженного CLIP Teacher в RecallStudent.
Поддерживает модульные backbone-модели, расширяемые функции потерь и композитный выбор чекпоинта.
"""

import os
import sys
import math
import time
import json
import random
import logging
import argparse
import importlib.util
from dataclasses import asdict, dataclass, field
from typing import Dict, Any, Tuple, Optional, Literal, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

# Поддержка как прямого запуска скрипта, так и импорта как модуля пакета
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _load_contract_module(rel_path: str, module_name: str):
    """Динамически загружает модуль контракта по относительному пути от PROJECT_ROOT."""
    full_path = os.path.join(PROJECT_ROOT, rel_path)
    if os.path.exists(full_path):
        spec = importlib.util.spec_from_file_location(module_name, full_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)
            return mod
    return None


_v1_contract = _load_contract_module(".memory_bank/contracts/experiment_pipeline_contract.py", "experiment_pipeline_contract")
_v2_contract = _load_contract_module(".memory_bank/contracts/visual_trikd_v2_contract.py", "visual_trikd_v2_contract")

if _v1_contract is not None:
    LossType = _v1_contract.LossType
    PoolingType = _v1_contract.PoolingType
    ExperimentConfig = _v1_contract.ExperimentConfig
else:
    LossType = Literal["mse", "cosine", "align", "align_infonce"]  # type: ignore
    PoolingType = Literal["mean", "cls"]  # type: ignore

if _v2_contract is not None:
    HeadType = _v2_contract.HeadType
    VisualLossType = _v2_contract.VisualLossType
    LanguageRegime = _v2_contract.LanguageRegime
    TriKDHyperparams = _v2_contract.TriKDHyperparams
    VisualTrainConfig = _v2_contract.VisualTrainConfig
else:
    HeadType = Literal["linear", "mlp"]  # type: ignore
    VisualLossType = Literal["mse", "cosine", "align", "align_infonce", "clip_trikd"]  # type: ignore
    LanguageRegime = Literal["bilingual_en_ru", "multilingual_eu", "sequential_forgetting_ablation"]  # type: ignore

    @dataclass(frozen=True)
    class TriKDHyperparams:  # type: ignore
        """Резервный набор гиперпараметров Visual TriKD v2 при отсутствии контракта."""

        w_icl: float = 1.0
        w_crd: float = 1.0
        w_fd_sum: float = 0.25
        w_ttc: float = 0.5
        w_en_anchor: float = 1.0
        w_cross_student: float = 0.25
        queue_size: int = 4096
        tau_crd: float = 0.03
        tau_ttc: float = 0.05
        logit_scale_init: float = 2.65926
        logit_scale_max: float = 4.60517

    @dataclass
    class VisualTrainConfig:  # type: ignore
        """Резервная конфигурация обучения Visual TriKD v2 при отсутствии контракта."""

        experiment_name: str = "visual_trikd_v2"
        backbone: str = "cointegrated/rubert-tiny2"
        pooling: Literal["mean", "cls"] = "mean"
        head_type: HeadType = "linear"
        dropout: float = 0.0
        loss_type: VisualLossType = "clip_trikd"
        language_regime: LanguageRegime = "bilingual_en_ru"
        epochs: int = 16
        micro_batch_size: int = 64
        effective_batch_size: int = 256
        backbone_lr: float = 3e-5
        head_lr: float = 3e-4
        backbone_weight_decay: float = 0.0
        head_weight_decay: float = 0.01
        warmup_ratio: float = 0.08
        max_length: int = 64
        yo_norm_prob: float = 0.5
        seed: int = 42
        trikd: TriKDHyperparams = field(default_factory=TriKDHyperparams)

try:
    from src.student_model import (
        RecallStudent,
        get_student_tokenizer,
        count_parameters,
        safe_torch_load,
        unwrap_checkpoint,
    )
    from src.epoch_evaluator import (
        EpochEvaluator,
        compute_t2i_retrieval_metrics,
        normalize_yo_text,
    )
except ImportError:
    from student_model import (
        RecallStudent,
        get_student_tokenizer,
        count_parameters,
        safe_torch_load,
        unwrap_checkpoint,
    )
    from epoch_evaluator import (
        EpochEvaluator,
        compute_t2i_retrieval_metrics,
        normalize_yo_text,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("TrainDistillation")


def set_seed(seed: int = 42) -> None:
    """
    Устанавливает детерминированное зерно генератора случайных чисел для Python random, NumPy, PyTorch и CUDA.
    Гарантирует воспроизводимость формирования батчей, инициализации весов и динамики дистилляции.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Deterministic random seed set to: %d", seed)


class DistillationDataset(Dataset):
    """Датасет, сопоставляющий текстовые запросы с предвычисленными 512D-эмбеддингами Teacher."""
    def __init__(
        self,
        df: pd.DataFrame,
        teacher_embeddings: np.ndarray,
        tokenizer,
        max_length: int = 64,
        is_train: bool = True,
        mix_prob: float = 0.5,
    ):
        """Инициализирует датасет текстовых запросов и кешированных эмбеддингов Teacher."""
        self.df = df.reset_index(drop=True)
        self.teacher_embeddings = torch.from_numpy(teacher_embeddings).float()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_train = is_train
        self.mix_prob = mix_prob

        assert len(self.df) == len(self.teacher_embeddings), (
            f"Size mismatch: {len(self.df)} texts vs {len(self.teacher_embeddings)} embeddings"
        )

    def __len__(self) -> int:
        """Возвращает количество примеров в датасете."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Возвращает токенизированный запрос и соответствующий эмбеддинг Teacher по индексу."""
        row = self.df.iloc[idx]
        
        # В режиме обучения равновероятно выбираем en_text, ru_text и mix_text:
        # - en_text обеспечивает тождественное отображение: Student("Red Sport Car") == Teacher("Red Sport Car")
        # - ru_text обеспечивает кросс-язычное отображение: Student("Красная машина") == Teacher("Red Sport Car")
        # - mix_text обеспечивает устойчивость к двуязычному переключению кодов (code-switching)
        if self.is_train:
            rnd = random.random()
            if rnd < 0.34 and "en_text" in row:
                text = str(row["en_text"])
            elif rnd < 0.67 and "mix_text" in row:
                text = str(row["mix_text"])
            else:
                text = str(row["ru_text"])
        else:
            text = str(row["ru_text"])

        encoded = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "teacher_emb": self.teacher_embeddings[idx],
        }


class DistillationLoss(nn.Module):
    """
    Модульный набор функций потерь дистилляции, поддерживающий 4 формулировки:
    1. 'mse': среднеквадратичная ошибка по эмбеддингам: L = MSE(S, T)
    2. 'cosine': косинусное расстояние: L = 1.0 - CosSim(S, T)
    3. 'align': выпуклая комбинация: L = alpha * L_cos + (1 - alpha) * L_mse
    4. 'align_infonce': внутрибатчевая контрастивная регуляризация InfoNCE + выравнивание:
       L_align = alpha * L_cos + (1 - alpha) * L_mse
       L_contrast = 0.5 * (CrossEntropy(S @ T.T / tau) + CrossEntropy(T @ S.T / tau))
       L_total = (1 - lambda_nce) * L_align + lambda_nce * L_contrast
    """
    def __init__(
        self,
        loss_type: LossType = "align_infonce",
        alpha: float = 0.5,
        lambda_nce: float = 0.2,
        temperature: float = 0.07,
    ):
        """Инициализирует параметры функции потерь дистилляции."""
        super().__init__()
        loss_type_norm = str(loss_type).lower().strip()
        if loss_type_norm not in ("mse", "cosine", "align", "align_infonce"):
            raise ValueError(
                f"Unsupported loss_type: '{loss_type}'. Must be one of ('mse', 'cosine', 'align', 'align_infonce')."
            )
        self.loss_type: LossType = loss_type_norm  # type: ignore
        self.alpha = float(alpha)
        self.lambda_nce = float(lambda_nce)
        self.temperature = float(temperature)

    def forward(self, student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Вычисляет итоговую функцию потерь и диагностические компоненты по батчу."""
        cos_sim = F.cosine_similarity(student_emb, teacher_emb, dim=-1)
        loss_cos = (1.0 - cos_sim).mean()
        loss_mse = F.mse_loss(student_emb, teacher_emb)
        loss_align = self.alpha * loss_cos + (1.0 - self.alpha) * loss_mse

        # Внутрибатчевая контрастивная регуляризация InfoNCE
        batch_size = student_emb.size(0)
        if batch_size > 1 and self.lambda_nce > 0.0:
            sim_matrix = torch.matmul(student_emb, teacher_emb.t()) / self.temperature
            labels = torch.arange(batch_size, device=student_emb.device)
            loss_s2t = F.cross_entropy(sim_matrix, labels)
            loss_t2s = F.cross_entropy(sim_matrix.t(), labels)
            loss_contrast = 0.5 * (loss_s2t + loss_t2s)
        else:
            loss_contrast = torch.tensor(0.0, device=student_emb.device)

        if self.loss_type == "mse":
            loss_total = loss_mse
        elif self.loss_type == "cosine":
            loss_total = loss_cos
        elif self.loss_type == "align":
            loss_total = loss_align
        elif self.loss_type == "align_infonce":
            if batch_size > 1 and self.lambda_nce > 0.0:
                loss_total = (1.0 - self.lambda_nce) * loss_align + self.lambda_nce * loss_contrast
            else:
                loss_total = loss_align
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return {
            "loss": loss_total,
            "loss_align": loss_align,
            "loss_contrast": loss_contrast,
            "loss_cos": loss_cos,
            "loss_mse": loss_mse,
            "mean_cos_sim": cos_sim.mean(),
        }


def load_data(
    data_dir: str = "data",
    smoke_test: bool = False,
    smoke_samples: int = 500,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Загружает датасеты Parquet и предвычисленные эмбеддинги Teacher."""
    train_pq = os.path.join(data_dir, "train.parquet")
    val_pq = os.path.join(data_dir, "val.parquet")
    train_emb_path = os.path.join(data_dir, "embeddings_train.npy")
    val_emb_path = os.path.join(data_dir, "embeddings_val.npy")

    logger.info("Loading train data: %s, %s", train_pq, train_emb_path)
    train_df = pd.read_parquet(train_pq)
    train_emb = np.load(train_emb_path)

    logger.info("Loading val data: %s, %s", val_pq, val_emb_path)
    val_df = pd.read_parquet(val_pq)
    val_emb = np.load(val_emb_path)

    if smoke_test:
        logger.info("Running in SMOKE-TEST mode: subsampling %d rows", smoke_samples)
        train_df = train_df.iloc[:smoke_samples]
        train_emb = train_emb[:smoke_samples]
        val_df = val_df.iloc[:smoke_samples // 5]
        val_emb = val_emb[:smoke_samples // 5]

    return train_df, train_emb, val_df, val_emb


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: DistillationLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Оценивает модель-ученика на валидационной выборке."""
    model.eval()
    total_loss = 0.0
    total_cos_sim = 0.0
    total_mse = 0.0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            teacher_emb = batch["teacher_emb"].to(device)

            student_emb = model(input_ids, attention_mask)
            metrics = criterion(student_emb, teacher_emb)

            batch_size = input_ids.size(0)
            total_loss += metrics["loss"].item() * batch_size
            total_cos_sim += metrics["mean_cos_sim"].item() * batch_size
            total_mse += metrics["loss_mse"].item() * batch_size
            count += batch_size

    return {
        "val_loss": total_loss / count if count > 0 else 0.0,
        "val_cos_sim": total_cos_sim / count if count > 0 else 0.0,
        "val_mse": total_mse / count if count > 0 else 0.0,
    }


def train_distillation(
    backbone: str = "cointegrated/rubert-tiny2",
    pooling: PoolingType = "mean",
    loss_type: LossType = "align_infonce",
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 5e-5,
    lr_backbone: float = 1.5e-5,
    lr_head: float = 1.0e-4,
    alpha: float = 0.5,
    lambda_nce: float = 0.2,
    temperature: float = 0.07,
    device_name: str = "auto",
    data_dir: str = "data",
    experiment_name: str = "recall_distillation",
    output_dir: Optional[str] = None,
    init_model_path: Optional[str] = None,
    best_model_path: Optional[str] = None,
    smoke_test: bool = False,
    smoke_samples: int = 500,
) -> Dict[str, Any]:
    """
    Запускает полный конвейер обучения дистилляции (legacy v1) с AMP, дифференцированным LR,
    мультимодальной оценкой после каждой эпохи и композитным выбором лучшего чекпоинта.
    """
    # 1. Детерминированная фиксация seed
    set_seed(seed)

    # 2. Определение директории вывода результатов
    if output_dir is None:
        output_dir = os.path.join("experiments", experiment_name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Experiment output directory isolated at: %s", output_dir)

    # 3. Выбор вычислительного устройства
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)
    logger.info(
        "Using compute device: %s (%s)",
        device,
        torch.cuda.get_device_name(0) if device.type == "cuda" else "Standard",
    )

    # 4. Загрузка токенизатора и данных
    tokenizer = get_student_tokenizer(backbone_name=backbone)
    train_df, train_emb, val_df, val_emb = load_data(
        data_dir=data_dir,
        smoke_test=smoke_test,
        smoke_samples=smoke_samples,
    )

    train_dataset = DistillationDataset(train_df, train_emb, tokenizer, is_train=True)
    val_dataset = DistillationDataset(val_df, val_emb, tokenizer, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    # 5. Инициализация модели с указанным backbone и пулингом
    model = RecallStudent(
        backbone_name=backbone,
        projection_dim=512,
        pooling=pooling,
    ).to(device)

    if init_model_path and os.path.exists(init_model_path):
        logger.info("Loading initial weights from '%s'", init_model_path)
        try:
            model.load_state_dict(torch.load(init_model_path, map_location=device), strict=False)
        except Exception as exc:
            logger.warning("Could not load initial weights (%s), proceeding with fresh init.", exc)

    if device.type == "cuda" and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing on transformer backbone for VRAM efficiency")

    criterion = DistillationLoss(
        loss_type=loss_type,
        alpha=alpha,
        lambda_nce=lambda_nce,
        temperature=temperature,
    )

    # Дифференцированный learning rate: щадящий для предобученного backbone, более высокий для головы проекции
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.projection.parameters() if p.requires_grad]

    optimizer_cls = torch.optim.AdamW
    if device.type == "cuda":
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            logger.info("Using bitsandbytes AdamW8bit optimizer (saves ~1.8 GB VRAM)")
        except Exception:
            optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    logger.info(
        "Starting training: backbone=%s, pooling=%s, loss_type=%s, epochs=%d, steps=%d, batch_size=%d, lr_backbone=%.2e, lr_head=%.2e, AMP=%s",
        backbone, pooling, loss_type, epochs, total_steps, batch_size, lr_backbone, lr_head, use_amp,
    )

    gallery_candidates = [
        os.path.join(data_dir, "benchmark_gallery"),
        os.path.join(PROJECT_ROOT, "data", "benchmark_gallery"),
    ]
    gallery_dir = next((g for g in gallery_candidates if os.path.exists(g)), gallery_candidates[0])
    eval_reports_dir = os.path.join(output_dir, "reports")
    eval_charts_dir = os.path.join(output_dir, "charts")

    evaluator = None
    try:
        logger.info("Initializing automated EpochEvaluator for post-epoch benchmarking...")
        evaluator = EpochEvaluator(
            gallery_dir=gallery_dir,
            reports_dir=eval_reports_dir,
            charts_dir=eval_charts_dir,
            device=device,
        )
    except Exception as e:
        logger.warning(
            "Could not initialize EpochEvaluator: %s. Training will proceed without automated post-epoch benchmarks.",
            str(e),
        )

    best_val_cos = -1.0
    best_composite_score = -float("inf")
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_cos = 0.0
        train_count = 0
        epoch_batch_logs = {"loss": [], "cos": []}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            teacher_emb = batch["teacher_emb"].to(device)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    student_emb = model(input_ids, attention_mask)
                    loss_dict = criterion(student_emb, teacher_emb)
                    loss = loss_dict["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                student_emb = model(input_ids, attention_mask)
                loss_dict = criterion(student_emb, teacher_emb)
                loss = loss_dict["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            bs = input_ids.size(0)
            train_loss += loss.item() * bs
            train_cos += loss_dict["mean_cos_sim"].item() * bs
            train_count += bs
            epoch_batch_logs["loss"].append(loss.item())
            epoch_batch_logs["cos"].append(loss_dict["mean_cos_sim"].item())
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "cos": f"{loss_dict['mean_cos_sim'].item():.4f}"})

        epoch_train_loss = train_loss / train_count if train_count > 0 else 0.0
        epoch_train_cos = train_cos / train_count if train_count > 0 else 0.0

        # Валидация
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_cos = val_metrics["val_cos_sim"]

        logger.info(
            "Epoch %d/%d - Train Loss: %.4f, Train Cos: %.4f | Val Loss: %.4f, Val Cos: %.4f, Val MSE: %.6f",
            epoch, epochs, epoch_train_loss, epoch_train_cos,
            val_metrics["val_loss"], val_cos, val_metrics["val_mse"],
        )

        record = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "train_cos_sim": epoch_train_cos,
            "val_loss": val_metrics["val_loss"],
            "val_cos_sim": val_cos,
            "val_mse": val_metrics["val_mse"],
        }

        # 1. Чекпоинт для текущей эпохи (КРИТИЧНО: сохраняется каждая эпоха)
        epoch_model_path = os.path.join(output_dir, f"student_epoch_{epoch}.pt")
        torch.save(model.state_dict(), epoch_model_path)
        logger.info("Saved checkpoint for epoch %d to '%s'", epoch, epoch_model_path)

        # 2. Чекпоинт с лучшим косинусным сходством (student_best_cos.pt)
        if val_cos > best_val_cos:
            best_val_cos = val_cos
            best_cos_path = os.path.join(output_dir, "student_best_cos.pt")
            torch.save(model.state_dict(), best_cos_path)
            logger.info("Saved best cosine checkpoint to '%s' (Val Cos Sim: %.4f)", best_cos_path, best_val_cos)

        # 3. Автоматическая оценка после эпохи (HD Gallery, анизотропия, стресс-тесты)
        eval_record = None
        if evaluator is not None:
            try:
                logger.info("Running automated post-epoch evaluation for epoch %d...", epoch)
                eval_record = evaluator.evaluate_epoch(
                    student_model=model,
                    tokenizer=tokenizer,
                    epoch=epoch,
                    val_metrics=val_metrics,
                    device=device,
                    batch_logs=epoch_batch_logs,
                )
                record["evaluation"] = eval_record
            except Exception as e:
                logger.error("Epoch evaluation failed for epoch %d: %s", epoch, str(e), exc_info=True)

        # 4. Композитный выбор оптимального чекпоинта (student_best.pt)
        # Предотвращает раннюю фиксацию на 1-й эпохе за счёт взвешивания val_loss и визуального MRR
        visual_mrr = None
        if eval_record is not None and "visual_eval" in eval_record:
            ve = eval_record["visual_eval"]
            if isinstance(ve, dict) and "ru" in ve and isinstance(ve["ru"], dict) and "mrr" in ve["ru"]:
                mrr_ru = float(ve["ru"]["mrr"])
                mrr_mix = float(ve.get("mix", {}).get("mrr", mrr_ru))
                visual_mrr = (mrr_ru + mrr_mix) / 2.0

        if visual_mrr is not None:
            composite_score = visual_mrr - val_metrics["val_loss"]
        else:
            composite_score = -val_metrics["val_loss"]

        record["composite_score"] = composite_score

        if composite_score > best_composite_score:
            best_composite_score = composite_score
            target_best_path = best_model_path or os.path.join(output_dir, "student_best.pt")
            os.makedirs(os.path.dirname(target_best_path), exist_ok=True)
            torch.save(model.state_dict(), target_best_path)
            logger.info(
                "New best composite model saved to '%s' (Composite: %.4f, Val Loss: %.4f, Visual MRR: %s)",
                target_best_path,
                composite_score,
                val_metrics["val_loss"],
                f"{visual_mrr:.4f}" if visual_mrr is not None else "N/A",
            )

        history.append(record)

    total_time = time.time() - start_time
    logger.info("Training completed in %.2f seconds. Best Val Cos Sim: %.4f", total_time, best_val_cos)

    # 5. Сохранение структурированной истории обучения в формате ExperimentConfig с числом параметров
    experiment_config: ExperimentConfig = {
        "experiment_name": experiment_name,
        "backbone_name": backbone,
        "pooling": pooling,
        "loss_type": loss_type,
        "alpha": alpha,
        "lambda_nce": lambda_nce,
        "temperature": temperature,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "seed": seed,
        "device": str(device),
        "data_dir": data_dir,
        "output_dir": output_dir,
    }

    param_stats = count_parameters(model)
    history_payload = {
        "config": experiment_config,
        "parameter_counts": param_stats,
        "total_time_sec": total_time,
        "best_val_cos_sim": best_val_cos,
        "best_composite_score": best_composite_score,
        "history": history,
    }

    history_file = os.path.join(output_dir, "training_history.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)
    logger.info("Saved structured training history to '%s'", history_file)

    return {
        "best_val_cos_sim": best_val_cos,
        "best_composite_score": best_composite_score,
        "history": history,
        "total_time": total_time,
        "config": experiment_config,
    }


# ---------------------------------------------------------------------------
# Компоненты Visual TriKD v2 (Task 028)
# ---------------------------------------------------------------------------

def _make_grad_scaler(device: torch.device, enabled: bool):
    """Создаёт GradScaler с поддержкой актуального и устаревшего API PyTorch AMP."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _make_autocast(device: torch.device, enabled: bool):
    """Возвращает контекст FP16 autocast для заданного устройства."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled, dtype=torch.float16)


def _extract_caption_list(val: Any) -> List[str]:
    """Извлекает очищенный список непустых строк из ячейки parquet (list/ndarray/JSON/скаляр)."""
    if val is None:
        return []
    if isinstance(val, float) and math.isnan(val):
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        out = []
        for item in val:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return _extract_caption_list(parsed)
            except Exception:
                pass
        return [s]
    s = str(val).strip()
    return [s] if s else []


def build_code_switch_text(
    en_text: str,
    ru_text: str,
    rng: Optional[random.Random] = None,
) -> str:
    """
    Формирует лёгкий двуязычный запрос (EN+RU code-switching) из парных подписей одного изображения.
    """
    en_words = en_text.strip().split()
    ru_words = ru_text.strip().split()
    if len(en_words) < 2 or len(ru_words) < 2:
        return ru_text

    r = rng if rng is not None else random
    out = list(ru_words)
    n_swaps = 1 if len(ru_words) <= 4 else 2
    candidate_positions = list(range(len(ru_words)))
    chosen_positions = r.sample(candidate_positions, k=min(n_swaps, len(candidate_positions)))
    for pos in chosen_positions:
        en_idx = min(len(en_words) - 1, int(round(pos * (len(en_words) - 1) / max(1, len(ru_words) - 1))))
        out[pos] = en_words[en_idx]
    return " ".join(out)


class PairedVisualDataset(Dataset):
    """
    Дедуплицированный по изображениям датасет для обучения и оценки Visual TriKD v2.
    Каждый индекс i соответствует ОДНОМУ уникальному cocoid, что исключает ложные негативы одного изображения в батче.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        language_regime: LanguageRegime = "bilingual_en_ru",
        yo_norm_prob: float = 0.5,
        code_switch_prob: float = 0.0,
        seed: int = 42,
        is_train: bool = True,
        max_samples: Optional[int] = None,
        tokenizer: Optional[Any] = None,
    ):
        """Загружает parquet с подписями и выровненные FP16-кеши изображений и Teacher EN."""
        self.data_dir = data_dir
        self.split = split
        self.language_regime = language_regime
        self.yo_norm_prob = float(yo_norm_prob)
        self.code_switch_prob = float(code_switch_prob)
        self.seed = int(seed)
        self.is_train = bool(is_train)
        self.tokenizer = tokenizer
        self._rng = random.Random(self.seed if self.is_train else self.seed + 999)

        parquet_path = os.path.join(data_dir, f"{split}_captions.parquet")
        img_path = os.path.join(data_dir, f"{split}_img_embs.pt")
        teacher_path = os.path.join(data_dir, f"{split}_teacher_en_embs.pt")
        mask_path = os.path.join(data_dir, f"{split}_en_mask.pt")

        for p in (parquet_path, img_path, teacher_path, mask_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Required Visual COCO artifact not found: '{p}'")

        df = pd.read_parquet(parquet_path)
        img_embs = safe_torch_load(img_path, map_location="cpu")
        teacher_en_embs = safe_torch_load(teacher_path, map_location="cpu")
        en_mask = safe_torch_load(mask_path, map_location="cpu").bool()

        if not (len(df) == img_embs.shape[0] == teacher_en_embs.shape[0] == en_mask.shape[0]):
            raise ValueError(
                f"Row count mismatch in '{split}': parquet={len(df)}, img={img_embs.shape[0]}, "
                f"teacher={teacher_en_embs.shape[0]}, mask={en_mask.shape[0]}"
            )

        if "cocoid" in df.columns:
            raw_cocoids = [int(x) for x in df["cocoid"].tolist()]
        elif "image_id" in df.columns:
            raw_cocoids = [int(x) for x in df["image_id"].tolist()]
        else:
            raw_cocoids = list(range(len(df)))

        if len(set(raw_cocoids)) != len(raw_cocoids):
            raise ValueError(
                f"Duplicate cocoid entries found in '{parquet_path}': {len(raw_cocoids)} rows vs {len(set(raw_cocoids))} unique"
            )

        en_col = "en_captions" if "en_captions" in df.columns else ("en" if "en" in df.columns else None)
        ru_col = "ru_captions" if "ru_captions" in df.columns else ("ru" if "ru" in df.columns else None)
        it_col = "it_captions" if "it_captions" in df.columns else ("it" if "it" in df.columns else None)
        de_col = "de_captions" if "de_captions" in df.columns else ("de" if "de" in df.columns else None)

        if en_col is None or ru_col is None:
            raise ValueError(f"Missing required EN/RU caption columns in '{parquet_path}': found {list(df.columns)}")

        en_raw = [_extract_caption_list(v) for v in df[en_col].tolist()]
        ru_raw = [_extract_caption_list(v) for v in df[ru_col].tolist()]
        it_raw = [_extract_caption_list(v) for v in df[it_col].tolist()] if it_col else [[] for _ in range(len(df))]
        de_raw = [_extract_caption_list(v) for v in df[de_col].tolist()] if de_col else [[] for _ in range(len(df))]

        # Опциональная фильтрация подвыборки и режима sequential_forgetting_ablation
        keep_indices: List[int] = []
        for idx in range(len(df)):
            if not en_raw[idx] or not ru_raw[idx]:
                continue
            if self.language_regime == "sequential_forgetting_ablation" and self.is_train:
                if not it_raw[idx] and not de_raw[idx]:
                    continue
            keep_indices.append(idx)

        if not keep_indices:
            raise ValueError(
                f"No valid samples remained for split='{split}', language_regime='{self.language_regime}'"
            )

        if max_samples is not None and max_samples > 0 and len(keep_indices) > max_samples:
            keep_indices = keep_indices[:max_samples]

        keep_tensor = torch.tensor(keep_indices, dtype=torch.long)
        self.cocoids: List[int] = [raw_cocoids[i] for i in keep_indices]
        self.en_captions: List[List[str]] = [en_raw[i] for i in keep_indices]
        self.ru_captions: List[List[str]] = [ru_raw[i] for i in keep_indices]
        self.it_captions: List[List[str]] = [it_raw[i] for i in keep_indices]
        self.de_captions: List[List[str]] = [de_raw[i] for i in keep_indices]
        self.img_embs = img_embs[keep_tensor]
        self.teacher_en_embs = teacher_en_embs[keep_tensor]
        self.en_mask = en_mask[keep_tensor]

        logger.info(
            "Loaded PairedVisualDataset[%s]: %d unique images (regime=%s, yo_norm_prob=%.2f)",
            split, len(self.cocoids), self.language_regime, self.yo_norm_prob,
        )

    def __len__(self) -> int:
        """Возвращает количество уникальных изображений в выборке."""
        return len(self.cocoids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Возвращает выровненные тексты (EN, RU, опционально IT/DE) и эмбеддинги изображения и Teacher."""
        en_list = self.en_captions[idx]
        ru_list = self.ru_captions[idx]
        max_c = min(len(en_list), int(self.en_mask.shape[1]))
        valid_c = [c for c in range(max_c) if bool(self.en_mask[idx, c].item()) and en_list[c]]
        if not valid_c:
            valid_mask_c = [c for c in range(int(self.en_mask.shape[1])) if bool(self.en_mask[idx, c].item())]
            c = valid_mask_c[0] if valid_mask_c else 0
            en_text = en_list[min(c, len(en_list) - 1)]
        else:
            c = self._rng.choice(valid_c) if self.is_train else valid_c[0]
            en_text = en_list[c]

        teacher_en_emb = F.normalize(self.teacher_en_embs[idx, c].float(), p=2, dim=-1)
        img_emb = F.normalize(self.img_embs[idx].float(), p=2, dim=-1)

        if self.is_train:
            ru_text = self._rng.choice(ru_list)
            if self.yo_norm_prob > 0.0 and self._rng.random() < self.yo_norm_prob:
                ru_text = normalize_yo_text(ru_text)
            if self.code_switch_prob > 0.0 and self._rng.random() < self.code_switch_prob:
                ru_text = build_code_switch_text(en_text, ru_text, rng=self._rng)
        else:
            ru_text = ru_list[0]

        extra_text: Optional[str] = None
        if self.language_regime in ("multilingual_eu", "sequential_forgetting_ablation"):
            avail_langs = []
            if self.it_captions[idx]:
                avail_langs.append(self.it_captions[idx])
            if self.de_captions[idx]:
                avail_langs.append(self.de_captions[idx])
            if avail_langs:
                if self.is_train:
                    chosen_lang_list = self._rng.choice(avail_langs)
                    extra_text = self._rng.choice(chosen_lang_list)
                else:
                    extra_text = avail_langs[0][0]

        return {
            "cocoid": self.cocoids[idx],
            "en_text": en_text,
            "ru_text": ru_text,
            "extra_text": extra_text,
            "has_extra": extra_text is not None,
            "img_emb": img_emb,
            "teacher_en_emb": teacher_en_emb,
        }


class _VisualCollateFn:
    """Сериализуемый функтор сборки батча для PairedVisualDataset с динамическим паддингом."""

    def __init__(self, tokenizer: Any, max_length: int = 64, language_regime: LanguageRegime = "bilingual_en_ru"):
        """Сохраняет токенизатор, максимальную длину последовательности и языковой режим."""
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.language_regime = language_regime

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Собирает и токенизирует батч из PairedVisualDataset."""
        img_emb = torch.stack([b["img_emb"] for b in batch], dim=0)
        teacher_en_emb = torch.stack([b["teacher_en_emb"] for b in batch], dim=0)
        cocoids = [b["cocoid"] for b in batch]

        out: Dict[str, Any] = {
            "cocoids": cocoids,
            "img_emb": img_emb,
            "teacher_en_emb": teacher_en_emb,
            "en_input_ids": None,
            "en_attention_mask": None,
            "ru_input_ids": None,
            "ru_attention_mask": None,
            "extra_input_ids": None,
            "extra_attention_mask": None,
            "extra_mask": None,
        }

        if self.language_regime != "sequential_forgetting_ablation":
            en_texts = [b["en_text"] for b in batch]
            ru_texts = [b["ru_text"] for b in batch]
            en_enc = self.tokenizer(
                en_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            ru_enc = self.tokenizer(
                ru_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            out["en_input_ids"] = en_enc["input_ids"]
            out["en_attention_mask"] = en_enc["attention_mask"]
            out["ru_input_ids"] = ru_enc["input_ids"]
            out["ru_attention_mask"] = ru_enc["attention_mask"]

        if self.language_regime in ("multilingual_eu", "sequential_forgetting_ablation"):
            extra_mask = torch.tensor([bool(b["has_extra"]) for b in batch], dtype=torch.bool)
            extra_texts = [b["extra_text"] if b["has_extra"] and b["extra_text"] else " " for b in batch]
            extra_enc = self.tokenizer(
                extra_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            )
            out["extra_input_ids"] = extra_enc["input_ids"]
            out["extra_attention_mask"] = extra_enc["attention_mask"]
            out["extra_mask"] = extra_mask

        return out


def paired_visual_collate_fn(
    batch: List[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 64,
    language_regime: LanguageRegime = "bilingual_en_ru",
) -> Dict[str, Any]:
    """Функция-обёртка для сборки и токенизации батча PairedVisualDataset."""
    return _VisualCollateFn(tokenizer=tokenizer, max_length=max_length, language_regime=language_regime)(batch)


def _visual_worker_init_fn(worker_id: int) -> None:
    """Инициализирует независимое зерно ГСЧ для каждого воркера DataLoader."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "seed"):
        base_seed = int(worker_info.dataset.seed) + worker_id + 1
        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)
        worker_info.dataset._rng = random.Random(base_seed)


def compute_summed_mse(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    """
    Просуммированная квадратичная ошибка на единичной сфере:
    ||s - t||_2^2 = sum_d (s_d - t_d)^2 == 2 * (1 - cos(s, t)).
    Устраняет 512-кратное затухание градиента, свойственное `F.mse_loss`.
    """
    return ((student_emb.float() - teacher_emb.float()) ** 2).sum(dim=-1).mean()


class UnifiedTriKDLoss(nn.Module):
    """
    Единая функция потерь Visual TriKD v2:
    - Обучаемый масштаб логитов CLIP `logit_scale`, инициализируемый ln(1/0.07) и ограниченный <= ln(100.0)
    - Замороженные FIFO-очереди памяти (`vision_queue`, `teacher_en_queue`) размером K=4096 в FP16
    - L_ICL: симметричный двунаправленный Image-Text InfoNCE на [B, B + K]
    - L_CRD: дивергенция KL кросс-модального сродства по замороженным визуальным якорям
    - L_FD_sum: просуммированная MSE ((s - t_en)**2).sum(dim=-1).mean() == 2*(1 - cos)
    - L_TTC: Text-to-Teacher Queue InfoNCE на [B, B + K]
    - L_en_anchor и согласованность L_cross_student
    Также единообразно поддерживает устаревшие v1-режимы ('mse', 'cosine', 'align', 'align_infonce') для абляций.
    """

    def __init__(
        self,
        hparams: Optional[TriKDHyperparams] = None,
        embed_dim: int = 512,
        loss_type: VisualLossType = "clip_trikd",
        alpha: float = 0.5,
        lambda_nce: float = 0.2,
        temperature: float = 0.07,
    ):
        """Инициализирует веса потерь, обучаемый logit_scale и буферы FIFO-очередей."""
        super().__init__()
        self.hparams = hparams if hparams is not None else TriKDHyperparams()
        self.embed_dim = int(embed_dim)
        self.loss_type = str(loss_type).lower().strip()
        self.queue_size = max(0, int(self.hparams.queue_size))

        self.logit_scale = nn.Parameter(
            torch.tensor(float(self.hparams.logit_scale_init), dtype=torch.float32)
        )
        if self.loss_type != "clip_trikd":
            self.legacy_criterion: Optional[DistillationLoss] = DistillationLoss(
                loss_type=self.loss_type,  # type: ignore
                alpha=alpha,
                lambda_nce=lambda_nce,
                temperature=temperature,
            )
            self.logit_scale.requires_grad_(False)
        else:
            self.legacy_criterion = None

        q_rows = max(1, self.queue_size)
        self.register_buffer("vision_queue", torch.zeros(q_rows, self.embed_dim, dtype=torch.float16))
        self.register_buffer("teacher_en_queue", torch.zeros(q_rows, self.embed_dim, dtype=torch.float16))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_valid_count", torch.zeros(1, dtype=torch.long))

    def get_valid_queues(self, dtype: torch.dtype = torch.float32) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """Возвращает заполненную часть FIFO-очередей vision и teacher_en в нужном dtype."""
        valid_k = int(self.queue_valid_count.item())
        if self.queue_size <= 0 or valid_k <= 0:
            return None, None, 0
        v_q = self.vision_queue[:valid_k].to(dtype=dtype)
        t_q = self.teacher_en_queue[:valid_k].to(dtype=dtype)
        return v_q, t_q, valid_k

    @torch.no_grad()
    def enqueue(self, v_batch: torch.Tensor, t_en_batch: torch.Tensor) -> None:
        """Добавляет замороженные эмбеддинги изображений и Teacher EN текущего батча в FIFO-очереди."""
        if self.queue_size <= 0 or v_batch.size(0) == 0:
            return

        v_norm = F.normalize(v_batch.detach().float(), p=2, dim=-1).to(
            device=self.vision_queue.device, dtype=self.vision_queue.dtype
        )
        t_norm = F.normalize(t_en_batch.detach().float(), p=2, dim=-1).to(
            device=self.teacher_en_queue.device, dtype=self.teacher_en_queue.dtype
        )

        B = v_norm.size(0)
        if B >= self.queue_size:
            self.vision_queue[: self.queue_size] = v_norm[-self.queue_size :]
            self.teacher_en_queue[: self.queue_size] = t_norm[-self.queue_size :]
            self.queue_ptr.zero_()
            self.queue_valid_count.fill_(self.queue_size)
            return

        ptr = int(self.queue_ptr.item())
        rem = self.queue_size - ptr
        if B <= rem:
            self.vision_queue[ptr : ptr + B] = v_norm
            self.teacher_en_queue[ptr : ptr + B] = t_norm
        else:
            self.vision_queue[ptr:] = v_norm[:rem]
            self.vision_queue[: B - rem] = v_norm[rem:]
            self.teacher_en_queue[ptr:] = t_norm[:rem]
            self.teacher_en_queue[: B - rem] = t_norm[rem:]

        self.queue_ptr.fill_((ptr + B) % self.queue_size)
        new_count = min(self.queue_size, int(self.queue_valid_count.item()) + B)
        self.queue_valid_count.fill_(new_count)

    def _compute_view_trikd(
        self,
        s_view: torch.Tensor,
        v_f: torch.Tensor,
        t_f: torch.Tensor,
        v_all: torch.Tensor,
        t_all: torch.Tensor,
        crd_anchors: torch.Tensor,
        scale: torch.Tensor,
        idx_mask: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Вычисляет компоненты TriKD (ICL, CRD, TTC, FD_sum и косинус с Teacher) для одного языкового представления."""
        if idx_mask is not None:
            active_idx = idx_mask.nonzero(as_tuple=False).squeeze(1)
            if active_idx.numel() == 0:
                return None
            s_act = s_view[active_idx].float()
            v_act = v_f[active_idx]
            t_act = t_f[active_idx]
            labels_all = active_idx
        else:
            s_act = s_view.float()
            v_act = v_f
            t_act = t_f
            labels_all = torch.arange(s_act.size(0), device=s_act.device)

        B_act = s_act.size(0)
        zero = s_act.sum() * 0.0

        # 1. L_ICL: двунаправленный Image-Text InfoNCE
        if v_all.size(0) > 1:
            logits_s2v = scale * torch.matmul(s_act, v_all.t())
            loss_s2v = F.cross_entropy(logits_s2v, labels_all)
        else:
            loss_s2v = zero

        if B_act > 1:
            labels_local = torch.arange(B_act, device=s_act.device)
            logits_v2s = scale * torch.matmul(v_act, s_act.t())
            loss_v2s = F.cross_entropy(logits_v2s, labels_local)
        else:
            loss_v2s = zero

        l_icl = 0.5 * (loss_s2v + loss_v2s)

        # 2. L_CRD: дистилляция кросс-модальных отношений сродства (KL)
        if crd_anchors.size(0) >= 2:
            log_p_s = F.log_softmax(torch.matmul(s_act, crd_anchors.t()) / self.hparams.tau_crd, dim=-1)
            with torch.no_grad():
                p_t = F.softmax(torch.matmul(t_act, crd_anchors.t()) / self.hparams.tau_crd, dim=-1)
            l_crd = F.kl_div(log_p_s, p_t, reduction="batchmean")
        else:
            l_crd = zero

        # 3. L_TTC: Text-to-Teacher Queue InfoNCE
        if t_all.size(0) > 1:
            logits_ttc = torch.matmul(s_act, t_all.t()) / self.hparams.tau_ttc
            l_ttc = F.cross_entropy(logits_ttc, labels_all)
        else:
            l_ttc = zero

        # 4. L_FD_sum: просуммированная квадратичная ошибка на единичной сфере
        l_fd = compute_summed_mse(s_act, t_act)
        cos_t = F.cosine_similarity(s_act, t_act, dim=-1).mean()
        return l_icl, l_crd, l_ttc, l_fd, cos_t

    def forward(
        self,
        v_batch: torch.Tensor,
        t_en_batch: torch.Tensor,
        s_en: Optional[torch.Tensor] = None,
        s_ru: Optional[torch.Tensor] = None,
        s_extra: Optional[torch.Tensor] = None,
        extra_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Вычисляет итоговую функцию потерь Visual TriKD v2 (или legacy-вариант) по активным языковым представлениям."""
        v_f = F.normalize(v_batch.detach().float(), p=2, dim=-1)
        t_f = F.normalize(t_en_batch.detach().float(), p=2, dim=-1)
        device = v_f.device
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        if self.legacy_criterion is not None:
            view_losses = []
            view_cos = []
            en_cos = None
            ru_cos = None
            for name, s_v, m_v in (("en", s_en, None), ("ru", s_ru, None), ("extra", s_extra, extra_mask)):
                if s_v is None:
                    continue
                if m_v is not None:
                    act = m_v.nonzero(as_tuple=False).squeeze(1)
                    if act.numel() == 0:
                        continue
                    res = self.legacy_criterion(s_v[act].float(), t_f[act])
                else:
                    res = self.legacy_criterion(s_v.float(), t_f)
                view_losses.append(res["loss"])
                view_cos.append(res["mean_cos_sim"])
                if name == "en":
                    en_cos = res["mean_cos_sim"]
                elif name == "ru":
                    ru_cos = res["mean_cos_sim"]
            if not view_losses:
                raise ValueError("At least one active student embedding view must be provided.")
            loss_total = torch.stack(view_losses).mean()
            mean_cos = ru_cos if ru_cos is not None else view_cos[0]
            return {
                "loss": loss_total,
                "loss_icl": zero,
                "loss_crd": zero,
                "loss_fd_sum": zero,
                "loss_ttc": zero,
                "loss_en_anchor": zero,
                "loss_cross_student": zero,
                "logit_scale": self.logit_scale.detach().clamp(min=0.0, max=self.hparams.logit_scale_max).exp(),
                "mean_cos_sim": mean_cos,
                "mean_en_cos": en_cos if en_cos is not None else mean_cos,
                "mean_ru_cos": ru_cos if ru_cos is not None else mean_cos,
            }

        scale = torch.clamp(self.logit_scale, min=0.0, max=self.hparams.logit_scale_max).exp()
        v_q, t_q, valid_k = self.get_valid_queues(dtype=torch.float32)

        v_all = torch.cat([v_f, v_q], dim=0) if v_q is not None else v_f
        t_all = torch.cat([t_f, t_q], dim=0) if t_q is not None else t_f
        crd_anchors = v_q if (v_q is not None and valid_k >= 32) else v_f

        en_res = (
            self._compute_view_trikd(s_en, v_f, t_f, v_all, t_all, crd_anchors, scale)
            if s_en is not None
            else None
        )
        ru_res = (
            self._compute_view_trikd(s_ru, v_f, t_f, v_all, t_all, crd_anchors, scale)
            if s_ru is not None
            else None
        )
        extra_res = (
            self._compute_view_trikd(s_extra, v_f, t_f, v_all, t_all, crd_anchors, scale, idx_mask=extra_mask)
            if s_extra is not None
            else None
        )

        active_res = [r for r in (en_res, ru_res, extra_res) if r is not None]
        if not active_res:
            raise ValueError("At least one active student embedding view must be provided.")

        loss_icl = torch.stack([r[0] for r in active_res]).mean()
        loss_crd = torch.stack([r[1] for r in active_res]).mean()
        loss_ttc = torch.stack([r[2] for r in active_res]).mean()
        loss_en_anchor = en_res[3] if en_res is not None else zero

        non_en_fd = [r[3] for r in (ru_res, extra_res) if r is not None]
        loss_fd_sum = torch.stack(non_en_fd).mean() if non_en_fd else zero

        if s_en is not None and s_ru is not None:
            loss_cross_student = (1.0 - F.cosine_similarity(s_ru.float(), s_en.float(), dim=-1)).mean()
        else:
            loss_cross_student = zero

        loss_total = (
            self.hparams.w_icl * loss_icl
            + self.hparams.w_crd * loss_crd
            + self.hparams.w_fd_sum * loss_fd_sum
            + self.hparams.w_ttc * loss_ttc
            + self.hparams.w_en_anchor * loss_en_anchor
            + self.hparams.w_cross_student * loss_cross_student
        )

        mean_cos_sim = ru_res[4] if ru_res is not None else active_res[0][4]
        mean_en_cos = en_res[4] if en_res is not None else mean_cos_sim
        mean_ru_cos = ru_res[4] if ru_res is not None else mean_cos_sim

        return {
            "loss": loss_total,
            "loss_icl": loss_icl,
            "loss_crd": loss_crd,
            "loss_fd_sum": loss_fd_sum,
            "loss_ttc": loss_ttc,
            "loss_en_anchor": loss_en_anchor,
            "loss_cross_student": loss_cross_student,
            "logit_scale": scale.detach(),
            "mean_cos_sim": mean_cos_sim,
            "mean_en_cos": mean_en_cos,
            "mean_ru_cos": mean_ru_cos,
        }


class _RandContext:
    """Сохраняет и восстанавливает состояние ГСЧ PyTorch (CPU/CUDA) для точного совпадения dropout в GradCache."""

    def __init__(self, device: torch.device):
        """Снимает снимок текущего состояния ГСЧ для CPU и при необходимости CUDA."""
        self.device = device
        self.cpu_state = torch.get_rng_state()
        self.cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        self._saved_cpu: Optional[torch.Tensor] = None
        self._saved_cuda: Optional[torch.Tensor] = None

    def __enter__(self):
        """Активирует сохранённое состояние ГСЧ при входе в контекст."""
        self._saved_cpu = torch.get_rng_state()
        torch.set_rng_state(self.cpu_state)
        if self.cuda_state is not None:
            self._saved_cuda = torch.cuda.get_rng_state(self.device)
            torch.cuda.set_rng_state(self.cuda_state, self.device)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Восстанавливает прежнее состояние ГСЧ при выходе из контекста."""
        if self._saved_cpu is not None:
            torch.set_rng_state(self._saved_cpu)
        if self._saved_cuda is not None:
            torch.cuda.set_rng_state(self._saved_cuda, self.device)


def _forward_student_view(
    model: RecallStudent,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    backbone_trainable: bool,
) -> torch.Tensor:
    """Выполняет прямой проход одного языкового представления с учётом заморозки backbone."""
    if backbone_trainable:
        return model(input_ids=input_ids, attention_mask=attention_mask)
    with torch.no_grad():
        outputs = model.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        if model.pooling_type == "mean":
            pooled = model.pooler(last_hidden, attention_mask)
        else:
            pooled = last_hidden[:, 0, :]
    pooled = model.dropout(pooled)
    projected = model.projection(pooled)
    return F.normalize(projected, p=2, dim=-1)


def gradcache_step(
    model: RecallStudent,
    criterion: UnifiedTriKDLoss,
    batch: Dict[str, Any],
    micro_batch_size: int,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[Any] = None,
    use_amp: bool = False,
    max_grad_norm: float = 1.0,
    update_queue: bool = True,
    step_optimizer: bool = True,
) -> Dict[str, float]:
    """
    Выполняет точный 2-проходный шаг GradCache по микро-батчам:
    Проход 1 (no_grad): собирает эмбеддинги ученика и снимки состояния ГСЧ на каждый микро-батч.
    Вычисление потерь: рассчитывает функцию потерь TriKD по всему эффективному батчу и точные градиенты dL/dS.
    Проход 2 (autograd): повторно прогоняет каждый микро-батч по одному представлению и накапливает dL/dTheta.
    """
    img_emb = batch["img_emb"].to(device, non_blocking=True)
    teacher_en_emb = batch["teacher_en_emb"].to(device, non_blocking=True)
    extra_mask = batch["extra_mask"].to(device, non_blocking=True) if batch.get("extra_mask") is not None else None

    B = img_emb.size(0)
    micro_bs = max(1, int(micro_batch_size))
    slices = [(s, min(s + micro_bs, B)) for s in range(0, B, micro_bs)]

    has_en = batch.get("en_input_ids") is not None
    has_ru = batch.get("ru_input_ids") is not None
    has_extra = batch.get("extra_input_ids") is not None and (
        extra_mask is None or bool(extra_mask.any().item())
    )

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        model.zero_grad(set_to_none=True)
        criterion.zero_grad(set_to_none=True)

    backbone_trainable = any(p.requires_grad for p in model.backbone.parameters())

    s_en_chunks: List[torch.Tensor] = []
    s_ru_chunks: List[torch.Tensor] = []
    s_extra_chunks: List[torch.Tensor] = []
    rng_contexts: List[Dict[str, _RandContext]] = []

    # Проход 1: извлечение признаков без построения графа вычислений
    with torch.no_grad():
        for start, end in slices:
            ctx_map: Dict[str, _RandContext] = {}
            with _make_autocast(device, use_amp):
                if has_en:
                    ctx_map["en"] = _RandContext(device)
                    ids = batch["en_input_ids"][start:end].to(device, non_blocking=True)
                    mask = batch["en_attention_mask"][start:end].to(device, non_blocking=True)
                    s_en_chunks.append(_forward_student_view(model, ids, mask, backbone_trainable).detach().float())
                if has_ru:
                    ctx_map["ru"] = _RandContext(device)
                    ids = batch["ru_input_ids"][start:end].to(device, non_blocking=True)
                    mask = batch["ru_attention_mask"][start:end].to(device, non_blocking=True)
                    s_ru_chunks.append(_forward_student_view(model, ids, mask, backbone_trainable).detach().float())
                if has_extra:
                    ctx_map["extra"] = _RandContext(device)
                    ids = batch["extra_input_ids"][start:end].to(device, non_blocking=True)
                    mask = batch["extra_attention_mask"][start:end].to(device, non_blocking=True)
                    s_extra_chunks.append(_forward_student_view(model, ids, mask, backbone_trainable).detach().float())
            rng_contexts.append(ctx_map)

    s_en_leaf = torch.cat(s_en_chunks, dim=0).detach().requires_grad_(True) if has_en else None
    s_ru_leaf = torch.cat(s_ru_chunks, dim=0).detach().requires_grad_(True) if has_ru else None
    s_extra_leaf = torch.cat(s_extra_chunks, dim=0).detach().requires_grad_(True) if has_extra else None

    # Вычисление потерь и dL/dS по полному эффективному батчу в FP32
    loss_dict = criterion(
        v_batch=img_emb,
        t_en_batch=teacher_en_emb,
        s_en=s_en_leaf,
        s_ru=s_ru_leaf,
        s_extra=s_extra_leaf,
        extra_mask=extra_mask,
    )
    loss = loss_dict["loss"]
    scaler_enabled = scaler is not None and scaler.is_enabled()
    if scaler_enabled:
        scaler.scale(loss).backward()
    else:
        loss.backward()

    grad_en = s_en_leaf.grad.detach() if s_en_leaf is not None and s_en_leaf.grad is not None else None
    grad_ru = s_ru_leaf.grad.detach() if s_ru_leaf is not None and s_ru_leaf.grad is not None else None
    grad_extra = s_extra_leaf.grad.detach() if s_extra_leaf is not None and s_extra_leaf.grad is not None else None

    # Проход 2: обратный проход autograd по микро-батчам для каждого представления (пиковая VRAM = 1 микро-батч)
    view_specs = [
        ("en", has_en, grad_en, "en_input_ids", "en_attention_mask"),
        ("ru", has_ru, grad_ru, "ru_input_ids", "ru_attention_mask"),
        ("extra", has_extra, grad_extra, "extra_input_ids", "extra_attention_mask"),
    ]
    for idx, (start, end) in enumerate(slices):
        ctx_map = rng_contexts[idx]
        for view_name, is_active, full_grad, ids_key, mask_key in view_specs:
            if not is_active or full_grad is None:
                continue
            grad_slice = full_grad[start:end]
            if not torch.any(grad_slice != 0):
                continue
            ids = batch[ids_key][start:end].to(device, non_blocking=True)
            mask = batch[mask_key][start:end].to(device, non_blocking=True)
            with ctx_map[view_name]:
                with _make_autocast(device, use_amp):
                    s_micro = _forward_student_view(model, ids, mask, backbone_trainable)
                surrogate = (s_micro.float() * grad_slice).sum()
            surrogate.backward()

    if step_optimizer and optimizer is not None:
        all_params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if scaler_enabled:
            scaler.unscale_(optimizer)
            if max_grad_norm > 0 and all_params:
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            if max_grad_norm > 0 and all_params:
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=max_grad_norm)
            optimizer.step()
        with torch.no_grad():
            criterion.logit_scale.data.clamp_(min=0.0, max=criterion.hparams.logit_scale_max)

    if update_queue:
        criterion.enqueue(img_emb, teacher_en_emb)

    return {k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in loss_dict.items()}


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Линейный разогрев с последующим косинусным затуханием до `min_lr_ratio * base_lr`."""
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(current_step: int) -> float:
        """Возвращает множитель скорости обучения для текущего шага оптимизатора."""
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = float(current_step - warmup_steps + 1) / float(denom)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_visual_val(
    model: RecallStudent,
    val_dataset: PairedVisualDataset,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 64,
) -> Dict[str, Any]:
    """
    Оценивает модель-ученика на отложенной визуальной валидационной выборке (EN, сырой RU, ё-нормализованный RU и extra).
    Вычисляет точные метрики Text-to-Image Recall@1/5/10, MRR, анизотропию и Cos(S, T_en).
    """
    model.eval()
    n = len(val_dataset)
    en_texts = [val_dataset[i]["en_text"] for i in range(n)]
    ru_texts = [val_dataset[i]["ru_text"] for i in range(n)]
    ru_yo_texts = [normalize_yo_text(t) for t in ru_texts]
    img_embs = val_dataset.img_embs.float().cpu()
    teacher_en_embs = torch.stack([val_dataset[i]["teacher_en_emb"] for i in range(n)], dim=0).cpu()

    en_embs = model.encode_texts(en_texts, tokenizer=tokenizer, device=device, batch_size=batch_size, max_length=max_length)
    ru_embs = model.encode_texts(ru_texts, tokenizer=tokenizer, device=device, batch_size=batch_size, max_length=max_length)
    ru_yo_embs = model.encode_texts(ru_yo_texts, tokenizer=tokenizer, device=device, batch_size=batch_size, max_length=max_length)

    val_en = compute_t2i_retrieval_metrics(en_embs, img_embs, language="en", teacher_en_embs=teacher_en_embs)
    val_ru = compute_t2i_retrieval_metrics(ru_embs, img_embs, language="ru", teacher_en_embs=teacher_en_embs)
    val_ru_yo = compute_t2i_retrieval_metrics(ru_yo_embs, img_embs, language="ru_yo_norm", teacher_en_embs=teacher_en_embs)

    val_extra = None
    extra_pairs = [(i, val_dataset[i]["extra_text"]) for i in range(n) if val_dataset[i]["has_extra"]]
    if extra_pairs:
        extra_indices = torch.tensor([p[0] for p in extra_pairs], dtype=torch.long)
        extra_texts = [str(p[1]) for p in extra_pairs]
        extra_embs = model.encode_texts(
            extra_texts, tokenizer=tokenizer, device=device, batch_size=batch_size, max_length=max_length
        )
        val_extra = compute_t2i_retrieval_metrics(
            extra_embs,
            img_embs,
            language="extra",
            teacher_en_embs=teacher_en_embs[extra_indices],
            target_indices=extra_indices,
        )

    return {
        "val_en": val_en,
        "val_ru": val_ru,
        "val_ru_yo_norm": val_ru_yo,
        "val_extra": val_extra,
    }


def train_visual_trikd(
    backbone: str = "cointegrated/rubert-tiny2",
    pooling: PoolingType = "mean",
    head_type: HeadType = "linear",
    dropout: Optional[float] = 0.0,
    loss_type: VisualLossType = "clip_trikd",
    language_regime: LanguageRegime = "bilingual_en_ru",
    seed: int = 42,
    epochs: int = 16,
    micro_batch_size: int = 64,
    effective_batch_size: int = 256,
    backbone_lr: float = 3e-5,
    head_lr: float = 3e-4,
    backbone_wd: float = 0.0,
    head_wd: float = 0.01,
    warmup_ratio: float = 0.08,
    max_length: int = 64,
    yo_norm_prob: float = 0.5,
    code_switch_prob: float = 0.0,
    freeze_backbone: bool = False,
    init_checkpoint: Optional[str] = None,
    best_model_path: Optional[str] = None,
    device_name: str = "auto",
    data_dir: str = "data/visual_coco_v2",
    experiment_name: str = "visual_trikd_v2",
    output_dir: Optional[str] = None,
    alpha: float = 0.5,
    lambda_nce: float = 0.2,
    temperature: float = 0.07,
    trikd_hparams: Optional[TriKDHyperparams] = None,
    num_workers: int = 0,
    skip_gallery_eval: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """
    Обучает RecallStudent по методике Visual TriKD v2 с GradCache, замороженными FIFO-очередями,
    дифференцированным weight decay, косинусным расписанием с разогревом и отбором чекпоинта по Visual Val MRR.
    """
    set_seed(seed)

    if output_dir is None:
        output_dir = os.path.join("experiments", experiment_name)
    os.makedirs(output_dir, exist_ok=True)

    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    if smoke_test:
        epochs = 1
        effective_batch_size = min(effective_batch_size, 16)
        micro_batch_size = min(micro_batch_size, 8)

    effective_dropout = 0.0 if (dropout is None and head_type == "linear") else (0.1 if dropout is None else float(dropout))
    hparams = trikd_hparams if trikd_hparams is not None else TriKDHyperparams()

    tokenizer = get_student_tokenizer(backbone_name=backbone)
    max_train_samples = 64 if smoke_test else None
    max_val_samples = 32 if smoke_test else None

    train_dataset = PairedVisualDataset(
        data_dir=data_dir,
        split="train",
        language_regime=language_regime,
        yo_norm_prob=yo_norm_prob,
        code_switch_prob=code_switch_prob,
        seed=seed,
        is_train=True,
        max_samples=max_train_samples,
    )
    val_dataset = PairedVisualDataset(
        data_dir=data_dir,
        split="val",
        language_regime=language_regime,
        yo_norm_prob=0.0,
        code_switch_prob=0.0,
        seed=seed,
        is_train=False,
        max_samples=max_val_samples,
    )

    collate = _VisualCollateFn(tokenizer=tokenizer, max_length=max_length, language_regime=language_regime)
    if num_workers > 0:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
        worker_init_fn=_visual_worker_init_fn if num_workers > 0 else None,
    )

    model = RecallStudent(
        backbone_name=backbone,
        projection_dim=512,
        pooling=pooling,
        dropout=effective_dropout,
        head_type=head_type,
    ).to(device)

    if init_checkpoint and os.path.exists(init_checkpoint):
        logger.info("Loading init checkpoint from '%s'...", init_checkpoint)
        raw_ckpt = safe_torch_load(init_checkpoint, map_location="cpu")
        sd, _ = unwrap_checkpoint(raw_ckpt)
        load_res = model.load_state_dict(sd, strict=False)
        logger.info(
            "Loaded init checkpoint (missing=%d, unexpected=%d)",
            len(load_res.missing_keys),
            len(load_res.unexpected_keys),
        )

    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        model.backbone.eval()
        logger.info("Backbone weights frozen (--freeze-backbone enabled; LiT/mCLIP probing mode)")
    elif device.type == "cuda" and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing on transformer backbone for VRAM efficiency")

    criterion = UnifiedTriKDLoss(
        hparams=hparams,
        embed_dim=512,
        loss_type=loss_type,
        alpha=alpha,
        lambda_nce=lambda_nce,
        temperature=temperature,
    ).to(device)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.projection.parameters() if p.requires_grad]
    scale_params = [criterion.logit_scale] if criterion.logit_scale.requires_grad else []

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": backbone_wd})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": head_wd})
    if scale_params:
        param_groups.append({"params": scale_params, "lr": head_lr, "weight_decay": 0.0})

    if not param_groups:
        raise ValueError("No trainable parameters found in model or criterion.")

    optimizer_cls = torch.optim.AdamW
    if device.type == "cuda":
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
            logger.info("Using bitsandbytes AdamW8bit optimizer (saves ~1.8 GB VRAM)")
        except Exception:
            optimizer_cls = torch.optim.AdamW
    optimizer = optimizer_cls(param_groups)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(round(total_steps * warmup_ratio))
    scheduler = build_cosine_warmup_scheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=0.05
    )

    use_amp = (device.type == "cuda")
    scaler = _make_grad_scaler(device, enabled=use_amp)

    evaluator = None
    if not skip_gallery_eval:
        gallery_candidates = [
            os.path.join(data_dir, "benchmark_gallery"),
            os.path.join(PROJECT_ROOT, "data", "benchmark_gallery"),
        ]
        gallery_dir = next((g for g in gallery_candidates if os.path.exists(g)), gallery_candidates[0])
        if os.path.exists(gallery_dir):
            try:
                evaluator = EpochEvaluator(
                    gallery_dir=gallery_dir,
                    reports_dir=os.path.join(output_dir, "reports"),
                    charts_dir=os.path.join(output_dir, "charts"),
                    device=device,
                )
            except Exception as exc:
                logger.warning("Skipping live Gallery EpochEvaluator (%s)", exc)

    logger.info(
        "Starting Visual TriKD v2 training: backbone=%s, head=%s, loss=%s, regime=%s, epochs=%d, eff_bs=%d, micro_bs=%d, device=%s, AMP=%s",
        backbone, head_type, loss_type, language_regime, epochs, effective_batch_size, micro_batch_size, device, use_amp,
    )

    best_val_mrr = -1.0
    best_val_r1 = -1.0
    best_val_cos = -1.0
    history: List[Dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_backbone:
            model.backbone.eval()

        stat_sums: Dict[str, float] = {}
        total_items = 0
        batch_logs: Dict[str, List[float]] = {"loss": [], "cos": []}
        pbar = tqdm(train_loader, desc=f"TriKD Epoch {epoch}/{epochs}")

        for batch in pbar:
            metrics = gradcache_step(
                model=model,
                criterion=criterion,
                batch=batch,
                micro_batch_size=micro_batch_size,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                max_grad_norm=1.0,
                update_queue=True,
                step_optimizer=True,
            )
            scheduler.step()

            bs = int(batch["img_emb"].size(0))
            total_items += bs
            for k, v in metrics.items():
                stat_sums[k] = stat_sums.get(k, 0.0) + v * bs
            batch_logs["loss"].append(metrics["loss"])
            batch_logs["cos"].append(metrics["mean_cos_sim"])
            pbar.set_postfix(
                {
                    "loss": f"{metrics['loss']:.4f}",
                    "cos": f"{metrics['mean_cos_sim']:.4f}",
                    "scale": f"{metrics['logit_scale']:.1f}",
                }
            )

        epoch_stats = {k: (v / max(1, total_items)) for k, v in stat_sums.items()}
        val_res = evaluate_visual_val(
            model=model,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            device=device,
            batch_size=micro_batch_size,
            max_length=max_length,
        )

        val_en = val_res["val_en"]
        val_ru = val_res["val_ru"]
        val_ru_yo = val_res["val_ru_yo_norm"]
        val_extra = val_res["val_extra"]

        if language_regime == "sequential_forgetting_ablation" and val_extra is not None:
            selection_mrr = float(val_extra["mrr"])
            selection_r1 = float(val_extra["recall_at_1"])
            val_cos = float(val_extra["mean_cos_with_teacher_en"] or val_ru["mean_cos_with_teacher_en"] or 0.0)
        else:
            selection_mrr = 0.5 * (float(val_ru["mrr"]) + float(val_en["mrr"]))
            selection_r1 = 0.5 * (float(val_ru["recall_at_1"]) + float(val_en["recall_at_1"]))
            val_cos = float(val_ru["mean_cos_with_teacher_en"] or 0.0)

        logger.info(
            "Epoch %d/%d - Train Loss: %.4f | Val EN R@1=%.2f%% MRR=%.4f | Val RU R@1=%.2f%% MRR=%.4f Cos(S,T)=%.4f",
            epoch, epochs, epoch_stats.get("loss", 0.0),
            val_en["recall_at_1"], val_en["mrr"],
            val_ru["recall_at_1"], val_ru["mrr"],
            val_cos,
        )

        epoch_ckpt = os.path.join(output_dir, f"student_epoch_{epoch}.pt")
        torch.save(model.state_dict(), epoch_ckpt)

        if val_cos > best_val_cos:
            best_val_cos = val_cos
            torch.save(model.state_dict(), os.path.join(output_dir, "student_best_cos.pt"))

        if selection_mrr > best_val_mrr:
            best_val_mrr = selection_mrr
            best_val_r1 = selection_r1
            target_best = best_model_path or os.path.join(output_dir, "student_best.pt")
            os.makedirs(os.path.dirname(os.path.abspath(target_best)), exist_ok=True)
            torch.save(model.state_dict(), target_best)
            logger.info("Saved new best student checkpoint '%s' (Val MRR=%.4f, R@1=%.2f%%)", target_best, best_val_mrr, best_val_r1)

        gallery_eval = None
        if evaluator is not None:
            try:
                gallery_eval = evaluator.evaluate_epoch(
                    student_model=model,
                    tokenizer=tokenizer,
                    epoch=epoch,
                    val_metrics={
                        "val_loss": epoch_stats.get("loss", 0.0),
                        "val_cos_sim": val_cos,
                        "val_mse": epoch_stats.get("loss_fd_sum", 0.0) / 512.0,
                    },
                    device=device,
                    batch_logs=batch_logs,
                )
            except Exception as exc:
                logger.warning("Gallery EpochEvaluator failed at epoch %d: %s", epoch, exc)

        record = {
            "epoch": epoch,
            "train_loss": epoch_stats.get("loss", 0.0),
            "train_cos_sim": epoch_stats.get("mean_cos_sim", 0.0),
            "train_en_cos": epoch_stats.get("mean_en_cos", 0.0),
            "train_ru_cos": epoch_stats.get("mean_ru_cos", 0.0),
            "loss_icl": epoch_stats.get("loss_icl", 0.0),
            "loss_crd": epoch_stats.get("loss_crd", 0.0),
            "loss_fd_sum": epoch_stats.get("loss_fd_sum", 0.0),
            "loss_ttc": epoch_stats.get("loss_ttc", 0.0),
            "loss_en_anchor": epoch_stats.get("loss_en_anchor", 0.0),
            "loss_cross_student": epoch_stats.get("loss_cross_student", 0.0),
            "logit_scale": epoch_stats.get("logit_scale", float(criterion.logit_scale.item())),
            "val_en": val_en,
            "val_ru": val_ru,
            "val_ru_yo_norm": val_ru_yo,
            "val_extra": val_extra,
            "val_mrr": selection_mrr,
            "val_r1": selection_r1,
            "val_cos_sim": val_cos,
            "gallery_eval": gallery_eval,
        }
        history.append(record)

    total_time = time.time() - start_time
    param_stats = count_parameters(model)
    v2_cfg = VisualTrainConfig(
        experiment_name=experiment_name,
        backbone=backbone,
        pooling=pooling,
        head_type=head_type,
        dropout=effective_dropout,
        loss_type=loss_type,
        language_regime=language_regime,
        epochs=epochs,
        micro_batch_size=micro_batch_size,
        effective_batch_size=effective_batch_size,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        backbone_weight_decay=backbone_wd,
        head_weight_decay=head_wd,
        warmup_ratio=warmup_ratio,
        max_length=max_length,
        yo_norm_prob=yo_norm_prob,
        seed=seed,
        trikd=hparams,
    )

    history_payload = {
        "config": asdict(v2_cfg),
        "runtime": {
            "device": str(device),
            "data_dir": data_dir,
            "output_dir": output_dir,
            "freeze_backbone": freeze_backbone,
            "init_checkpoint": init_checkpoint,
            "code_switch_prob": code_switch_prob,
        },
        "parameter_counts": param_stats,
        "total_time_sec": total_time,
        "best_val_mrr": best_val_mrr,
        "best_val_r1": best_val_r1,
        "best_val_cos_sim": best_val_cos,
        "history": history,
    }

    history_file = os.path.join(output_dir, "training_history.json")
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2, ensure_ascii=False)
    logger.info("Saved Visual TriKD v2 training history to '%s'", history_file)

    return {
        "best_val_mrr": best_val_mrr,
        "best_val_r1": best_val_r1,
        "best_val_cos_sim": best_val_cos,
        "history": history,
        "total_time": total_time,
        "config": asdict(v2_cfg),
    }


def parse_args():
    """Разбирает аргументы командной строки для обучения Recall Student (v1 и Visual TriKD v2)."""
    parser = argparse.ArgumentParser(description="Train Recall Student Model (v1 & Visual TriKD v2)")
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default="legacy_tatoeba",
        choices=["legacy_tatoeba", "visual_coco"],
        help="Training pipeline mode",
    )
    parser.add_argument("--backbone", type=str, default="cointegrated/rubert-tiny2", help="Transformer backbone name")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls"], help="Pooling method")
    parser.add_argument("--head-type", type=str, default="mlp", choices=["mlp", "linear"], help="Projection head type")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate (0.0 recommended for linear)")
    parser.add_argument(
        "--loss-type",
        type=str,
        default="align_infonce",
        choices=["mse", "cosine", "align", "align_infonce", "clip_trikd"],
        help="Distillation loss type",
    )
    parser.add_argument(
        "--language-regime",
        type=str,
        default="bilingual_en_ru",
        choices=["bilingual_en_ru", "multilingual_eu", "sequential_forgetting_ablation"],
        help="Language sampling regime for visual_coco mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory with dataset artifacts")
    parser.add_argument("--experiment-name", type=str, default="recall_distillation", help="Unique experiment name")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save experiment outputs")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs (default 3 v1 / 16 v2)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (legacy_tatoeba mode)")
    parser.add_argument("--effective-batch-size", type=int, default=256, help="GradCache effective batch size (visual_coco)")
    parser.add_argument("--micro-batch-size", type=int, default=64, help="GradCache micro-batch size (visual_coco)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Base learning rate (unused if backbone/head specified)")
    parser.add_argument("--lr-backbone", "--backbone-lr", dest="lr_backbone", type=float, default=None, help="Backbone LR")
    parser.add_argument("--lr-head", "--head-lr", dest="lr_head", type=float, default=None, help="Projection head LR")
    parser.add_argument("--backbone-wd", type=float, default=0.0, help="Backbone weight decay (visual_coco)")
    parser.add_argument("--head-wd", type=float, default=0.01, help="Projection head weight decay (visual_coco)")
    parser.add_argument("--warmup-ratio", type=float, default=0.08, help="Warmup ratio for cosine LR schedule")
    parser.add_argument("--max-length", type=int, default=64, help="Max token sequence length")
    parser.add_argument("--yo-norm-prob", type=float, default=0.5, help="Probability of ё->е normalization in train RU captions")
    parser.add_argument("--code-switch-prob", type=float, default=0.0, help="Optional EN+RU code-switch blend probability")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze transformer backbone (mCLIP/LiT probing)")
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight for Cosine loss in legacy alignment")
    parser.add_argument("--lambda-nce", type=float, default=0.2, help="Weight for In-Batch InfoNCE in legacy loss")
    parser.add_argument("--temperature", type=float, default=0.07, help="Temperature for legacy InfoNCE")
    parser.add_argument("--w-icl", type=float, default=1.0, help="TriKD L_ICL weight")
    parser.add_argument("--w-crd", type=float, default=1.0, help="TriKD L_CRD weight")
    parser.add_argument("--w-fd-sum", type=float, default=0.25, help="TriKD L_FD_sum weight")
    parser.add_argument("--w-ttc", type=float, default=0.5, help="TriKD L_TTC weight")
    parser.add_argument("--w-en-anchor", type=float, default=1.0, help="TriKD EN->EN anchor weight")
    parser.add_argument("--w-cross-student", type=float, default=0.25, help="TriKD RU<->EN student consistency weight")
    parser.add_argument("--queue-size", type=int, default=4096, help="TriKD FIFO memory queue size")
    parser.add_argument("--tau-crd", type=float, default=0.03, help="TriKD CRD KL temperature")
    parser.add_argument("--tau-ttc", type=float, default=0.05, help="TriKD TTC InfoNCE temperature")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--skip-gallery-eval", action="store_true", help="Skip live Gallery EpochEvaluator during training")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Compute device")
    parser.add_argument("--init-model-path", "--init-checkpoint", dest="init_model_path", type=str, default=None, help="Initial weights path")
    parser.add_argument("--best-model-path", type=str, default=None, help="Best weights save path")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 1-epoch smoke test on subsample")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dataset_mode == "visual_coco":
        trikd_hp = TriKDHyperparams(
            w_icl=args.w_icl,
            w_crd=args.w_crd,
            w_fd_sum=args.w_fd_sum,
            w_ttc=args.w_ttc,
            w_en_anchor=args.w_en_anchor,
            w_cross_student=args.w_cross_student,
            queue_size=args.queue_size,
            tau_crd=args.tau_crd,
            tau_ttc=args.tau_ttc,
        )
        train_visual_trikd(
            backbone=args.backbone,
            pooling=args.pooling,
            head_type=args.head_type,
            dropout=args.dropout,
            loss_type=args.loss_type,
            language_regime=args.language_regime,
            seed=args.seed,
            epochs=1 if args.smoke_test else (args.epochs if args.epochs is not None else 16),
            micro_batch_size=args.micro_batch_size,
            effective_batch_size=args.effective_batch_size,
            backbone_lr=args.lr_backbone if args.lr_backbone is not None else 3e-5,
            head_lr=args.lr_head if args.lr_head is not None else 3e-4,
            backbone_wd=args.backbone_wd,
            head_wd=args.head_wd,
            warmup_ratio=args.warmup_ratio,
            max_length=args.max_length,
            yo_norm_prob=args.yo_norm_prob,
            code_switch_prob=args.code_switch_prob,
            freeze_backbone=args.freeze_backbone,
            init_checkpoint=args.init_model_path,
            best_model_path=args.best_model_path,
            device_name=args.device,
            data_dir=args.data_dir,
            experiment_name=args.experiment_name,
            output_dir=args.output_dir,
            alpha=args.alpha,
            lambda_nce=args.lambda_nce,
            temperature=args.temperature,
            trikd_hparams=trikd_hp,
            num_workers=args.num_workers,
            skip_gallery_eval=args.skip_gallery_eval,
            smoke_test=args.smoke_test,
        )
    else:
        if args.loss_type == "clip_trikd":
            raise ValueError("--loss-type clip_trikd requires --dataset-mode visual_coco.")
        train_distillation(
            backbone=args.backbone,
            pooling=args.pooling,
            loss_type=args.loss_type,
            seed=args.seed,
            epochs=1 if args.smoke_test else (args.epochs if args.epochs is not None else 3),
            batch_size=32 if args.smoke_test else args.batch_size,
            lr=args.lr,
            lr_backbone=args.lr_backbone if args.lr_backbone is not None else 1.5e-5,
            lr_head=args.lr_head if args.lr_head is not None else 1e-4,
            alpha=args.alpha,
            lambda_nce=args.lambda_nce,
            temperature=args.temperature,
            device_name=args.device,
            data_dir=args.data_dir,
            experiment_name=args.experiment_name,
            output_dir=args.output_dir,
            init_model_path=args.init_model_path,
            best_model_path=args.best_model_path,
            smoke_test=args.smoke_test,
        )
