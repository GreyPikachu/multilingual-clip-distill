#!/usr/bin/env python3
"""
Recall Distillation — модульная архитектура Student-модели.

Модуль определяет компактную мультиязычную Student-модель (RecallStudent)
для мобильного семантического поиска (Android Recall) со сменными трансформер-бэкбонами:
1. Поддерживаемые бэкбоны:
   - `cointegrated/rubert-tiny2` (сверхлёгкий мобильный уровень, 3 слоя, hidden_dim=312).
   - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (сбалансированный мультиязычный уровень, 12 слоёв, hidden_dim=384).
   - `FacebookAI/xlm-roberta-base` (высокоёмкий мультиязычный уровень, 12 слоёв, hidden_dim=768).
2. Слой Mean Pooling с учётом маски внимания или пулинг по токену CLS (`mean` / `cls`).
3. Двухслойная нелинейная проекционная голова: hidden_dim -> 512 измерений (согласована с пространством текста/изображений CLIP).
4. Строгая L2-нормализация для получения выходных векторов единичной нормы.
"""

import os
import sys
import logging
import argparse
from typing import List, Dict, Any, Optional, Literal, Mapping, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizer

try:
    from memory_bank.contracts.experiment_pipeline_contract import PoolingType
except ImportError:
    PoolingType = Literal["mean", "cls"]

HeadType = Literal["linear", "mlp"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("RecallStudent")


class MeanPooling(nn.Module):
    """
    Слой усредняющего пулинга (Mean Pooling) с взвешиванием по маске внимания.
    """
    def __init__(self):
        """Инициализирует слой MeanPooling."""
        super().__init__()

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Усредняет скрытые состояния по не-PAD токенам с учётом маски внимания.

        Args:
            last_hidden_state: Тензор формы [batch_size, seq_len, hidden_dim]
            attention_mask: Тензор формы [batch_size, seq_len]
        Returns:
            Усреднённый эмбеддинг предложения формы [batch_size, hidden_dim]
        """
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask


class RecallStudent(nn.Module):
    """
    Модель RecallStudent для кросс-языковой семантической дистилляции.
    Поддерживает сменные бэкбоны, строгую валидацию пулинга, линейную или MLP-голову и выравнивание с 512D пространством CLIP.
    """
    def __init__(
        self,
        backbone_name: str = "cointegrated/rubert-tiny2",
        projection_dim: int = 512,
        pooling: PoolingType = "mean",
        dropout: Optional[float] = None,
        head_type: HeadType = "mlp",
    ):
        """
        Инициализирует Student-модель: загружает бэкбон, настраивает пулинг и проекционную голову.
        """
        super().__init__()
        self.backbone_name = backbone_name
        self.projection_dim = projection_dim

        # Строгая валидация метода пулинга в соответствии с контрактом PoolingType
        pooling_norm = str(pooling).lower().strip()
        if pooling_norm not in ("mean", "cls"):
            raise ValueError(
                f"Unsupported pooling type: '{pooling}'. Strictly must be one of ('mean', 'cls')."
            )
        self.pooling_type: PoolingType = pooling_norm  # type: ignore

        head_type_norm = str(head_type).lower().strip()
        if head_type_norm not in ("linear", "mlp"):
            raise ValueError(
                f"Unsupported head_type: '{head_type}'. Strictly must be one of ('linear', 'mlp')."
            )
        self.head_type: HeadType = head_type_norm  # type: ignore

        if dropout is None:
            effective_dropout = 0.0 if self.head_type == "linear" else 0.1
        else:
            effective_dropout = float(dropout)
        if effective_dropout < 0.0 or effective_dropout >= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {effective_dropout}")
        self.dropout_rate = effective_dropout

        logger.info(
            "Initializing RecallStudent with backbone: %s (pooling=%s, head_type=%s, dropout=%.2f)",
            backbone_name,
            self.pooling_type,
            self.head_type,
            effective_dropout,
        )
        try:
            try:
                self.backbone = AutoModel.from_pretrained(backbone_name, add_pooling_layer=False)
            except (TypeError, ValueError):
                self.backbone = AutoModel.from_pretrained(backbone_name)

            # Если у бэкбона остался неиспользуемый пулер, удаляем его во избежание оторванных градиентов и лишнего расхода памяти
            if hasattr(self.backbone, "pooler") and self.backbone.pooler is not None:
                self.backbone.pooler = None
        except Exception as exc:
            logger.error("Failed to load backbone '%s': %s", backbone_name, exc)
            raise

        hidden_size = self.backbone.config.hidden_size
        logger.info("Backbone hidden_size: %d, Target projection_dim: %d", hidden_size, projection_dim)

        if self.pooling_type == "mean":
            self.pooler = MeanPooling()
        elif self.pooling_type == "cls":
            self.pooler = None
        else:
            raise ValueError(f"Unsupported pooling type: {pooling}. Use 'mean' or 'cls'.")

        self.dropout = nn.Dropout(effective_dropout) if effective_dropout > 0.0 else nn.Identity()
        if self.head_type == "linear":
            self.projection = nn.Linear(hidden_size, projection_dim, bias=True)
        else:
            # Двухслойная нелинейная проекционная голова для глубокого кросс-языкового геометрического выравнивания
            self.projection = nn.Sequential(
                nn.Linear(hidden_size, hidden_size, bias=True),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(effective_dropout) if effective_dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden_size, projection_dim, bias=True),
            )
        self._init_projection_weights()

    def _init_projection_weights(self):
        """Инициализирует веса проекционной головы с помощью нормального распределения Ксавье (Xavier normal)."""
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход (forward pass), формирующий 512-мерные L2-нормализованные эмбеддинги.

        Args:
            input_ids: Тензор идентификаторов токенов [batch_size, seq_len]
            attention_mask: Маска внимания [batch_size, seq_len]
        Returns:
            Нормализованные эмбеддинги формы [batch_size, projection_dim]
        """
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state

        if self.pooling_type == "mean":
            pooled = self.pooler(last_hidden_state, attention_mask)
        else:
            pooled = last_hidden_state[:, 0, :]

        pooled = self.dropout(pooled)
        projected = self.projection(pooled)
        normalized = F.normalize(projected, p=2, dim=-1)
        return normalized

    @torch.no_grad()
    def encode_texts(
        self,
        texts: List[str],
        tokenizer: PreTrainedTokenizer,
        device: torch.device,
        batch_size: int = 64,
        max_length: int = 64,
    ) -> torch.Tensor:
        """
        Кодирует список исходных текстовых строк в L2-нормализованные эмбеддинги батчами.
        """
        self.eval()
        embeddings_list = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            batch_emb = self.forward(input_ids=input_ids, attention_mask=attention_mask)
            embeddings_list.append(batch_emb.cpu())

        return torch.cat(embeddings_list, dim=0)


def get_student_tokenizer(backbone_name: str = "cointegrated/rubert-tiny2") -> PreTrainedTokenizer:
    """Загружает и проверяет токенизатор для Student-модели."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        logger.info("Loaded tokenizer '%s', vocab_size=%d", backbone_name, tokenizer.vocab_size)
        return tokenizer
    except Exception as exc:
        logger.error("Failed to load tokenizer '%s': %s", backbone_name, exc)
        raise


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Подсчитывает общее число параметров, а также параметры бэкбона, проекции и обучаемые веса."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    projection_params = sum(p.numel() for p in model.projection.parameters())
    return {
        "total": total_params,
        "trainable": trainable_params,
        "backbone": backbone_params,
        "projection": projection_params,
    }


def verify_student_architecture(model: RecallStudent, device: torch.device) -> Dict[str, Any]:
    """
    Выполняет прямой проход, проверку L2-нормы и обратный проход (проверку протекания градиентов).
    """
    logger.info("Running architecture verification on device: %s", device)
    model.to(device)
    model.train()

    batch_size = 4
    seq_len = 16
    vocab_size = model.backbone.config.vocab_size

    dummy_input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
    dummy_attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    dummy_attention_mask[:, -4:] = 0

    outputs = model(dummy_input_ids, dummy_attention_mask)

    assert outputs.shape == (batch_size, model.projection_dim), (
        f"Expected shape ({batch_size}, {model.projection_dim}), got {outputs.shape}"
    )
    assert not torch.isnan(outputs).any(), "Found NaN in outputs"
    assert not torch.isinf(outputs).any(), "Found Inf in outputs"

    norms = torch.norm(outputs, p=2, dim=-1)
    max_norm_err = torch.max(torch.abs(norms - 1.0)).item()
    assert max_norm_err < 1e-5, f"L2 normalization failed, max deviation: {max_norm_err}"

    model.zero_grad()
    loss = outputs.sum()
    loss.backward()

    missing_grads = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                missing_grads.append(name)
            elif torch.isnan(param.grad).any():
                raise AssertionError(f"NaN gradient found in parameter: {name}")

    if missing_grads:
        raise AssertionError(f"Missing gradients in parameters: {missing_grads}")

    param_stats = count_parameters(model)
    logger.info(
        "Verification SUCCESS: Total params=%d (Backbone=%d, Projection=%d), Max Norm Err=%.2e",
        param_stats["total"],
        param_stats["backbone"],
        param_stats["projection"],
        max_norm_err,
    )

    return {
        "status": "success",
        "output_shape": list(outputs.shape),
        "max_norm_err": max_norm_err,
        "param_stats": param_stats,
    }


def safe_torch_load(path: str, map_location: Any = "cpu") -> Any:
    """Безопасно загружает артефакт PyTorch с учётом совместимости разных версий PyTorch."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)


def unwrap_checkpoint(ckpt: Any) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Нормализует сырой state_dict или словарь чекпоинта с метаданными в пару
    (cleaned_state_dict, metadata_dict). Удаляет опциональный префикс 'module.' от DDP.
    """
    meta: Dict[str, Any] = {}
    if isinstance(ckpt, Mapping) and ("state_dict" in ckpt or "model_state_dict" in ckpt):
        raw_sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or {}
        meta = {k: v for k, v in ckpt.items() if k not in ("state_dict", "model_state_dict")}
    elif isinstance(ckpt, Mapping):
        raw_sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)}")

    cleaned_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        key = k[7:] if k.startswith("module.") else k
        cleaned_sd[key] = v
    return cleaned_sd, meta


def infer_head_type_from_state_dict(
    state_dict: Mapping[str, Any],
    projection_dim: int = 512,
) -> HeadType:
    """
    Определяет по ключам чекпоинта тип проекционной головы: линейная ('linear') или 2-слойная MLP ('mlp').
    Корректно обрабатывает сырые state_dict, префиксы 'module.' и обёрнутые словари чекпоинтов.
    """
    sd, meta = unwrap_checkpoint(state_dict)
    meta_head = meta.get("head_type")
    if isinstance(meta_head, str) and meta_head.lower().strip() in ("linear", "mlp"):
        return meta_head.lower().strip()  # type: ignore

    if "projection.weight" in sd:
        return "linear"

    if "projection.0.weight" in sd:
        if "projection.4.weight" in sd or "projection.1.weight" in sd:
            return "mlp"
        w = sd["projection.0.weight"]
        if hasattr(w, "shape") and len(w.shape) == 2 and int(w.shape[0]) == projection_dim and int(w.shape[1]) != projection_dim:
            return "linear"
        return "mlp"

    logger.warning("Could not detect projection keys in state_dict; defaulting head_type='mlp'.")
    return "mlp"


def load_student_from_checkpoint(
    model_path: str,
    backbone_name: str,
    projection_dim: int = 512,
    pooling: PoolingType = "mean",
    head_type: str = "auto",
    dropout: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> Tuple[RecallStudent, Dict[str, Any]]:
    """
    Загружает модель RecallStudent из чекпоинта v1 (mlp) или v2 (linear) с автоопределением головы.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    raw_ckpt = safe_torch_load(model_path, map_location="cpu")
    state_dict, meta = unwrap_checkpoint(raw_ckpt)

    resolved_head = str(head_type).lower().strip()
    if resolved_head == "auto":
        resolved_head = infer_head_type_from_state_dict(state_dict, projection_dim=projection_dim)
    elif resolved_head not in ("linear", "mlp"):
        raise ValueError(f"Unsupported head_type: '{head_type}'. Expected 'auto', 'linear', or 'mlp'.")

    resolved_pooling = str(meta.get("pooling", pooling)).lower().strip()
    resolved_dropout = meta.get("dropout", dropout)

    model = RecallStudent(
        backbone_name=backbone_name,
        projection_dim=projection_dim,
        pooling=resolved_pooling,  # type: ignore
        dropout=resolved_dropout,
        head_type=resolved_head,  # type: ignore
    )
    model.load_state_dict(state_dict, strict=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, {"head_type": resolved_head, "pooling": resolved_pooling, "meta": meta}


def save_initial_model(model: RecallStudent, output_path: str = "models/student_init.pt") -> str:
    """Сохраняет начальный state_dict модели на диск."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        torch.save(model.state_dict(), output_path)
        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        logger.info("Successfully saved initial model weights to '%s' (%.2f MB)", output_path, file_size_mb)
        return output_path
    except Exception as exc:
        logger.error("Failed to save model to '%s': %s", output_path, exc)
        raise


def parse_args():
    """Разбирает аргументы командной строки для проверки и инициализации Student-модели."""
    parser = argparse.ArgumentParser(description="Recall Student Model Architecture")
    parser.add_argument("--backbone", type=str, default="cointegrated/rubert-tiny2", help="Backbone HuggingFace ID")
    parser.add_argument("--projection-dim", type=int, default=512, help="Projection dimension")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls"], help="Pooling method")
    parser.add_argument("--head-type", type=str, default="mlp", choices=["mlp", "linear"], help="Projection head type")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate (defaults to 0.0 for linear, 0.1 for mlp)")
    parser.add_argument("--output-path", type=str, default="models/student_init.pt", help="Path to save init model")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"], help="Device")
    parser.add_argument("--check", action="store_true", help="Run architecture verification and save init weights")
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    """Выбирает вычислительное устройство (MPS, CUDA или CPU) с учётом запроса пользователя."""
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    elif requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    elif requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    """Точка входа CLI для создания, проверки и сохранения начальных весов RecallStudent."""
    args = parse_args()
    device = select_device(args.device)
    logger.info("Selected compute device: %s", device)

    model = RecallStudent(
        backbone_name=args.backbone,
        projection_dim=args.projection_dim,
        pooling=args.pooling,
        dropout=args.dropout,
        head_type=args.head_type,
    )

    if args.check:
        results = verify_student_architecture(model, device)
        save_initial_model(model, args.output_path)
        print("\n--- ARCHITECTURE SUMMARY ---")
        for k, v in results["param_stats"].items():
            print(f"  {k}: {v:,} parameters")
        print(f"Output shape: {results['output_shape']}")
        print(f"Max L2 norm deviation: {results['max_norm_err']:.2e}")
        print(f"Weights saved: {args.output_path}")
        print("----------------------------\n")


if __name__ == "__main__":
    main()
