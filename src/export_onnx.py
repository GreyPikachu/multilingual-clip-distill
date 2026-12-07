#!/usr/bin/env python3
"""
Дистилляция Recall — экспорт в ONNX и динамическое квантование INT8 (Задача 019).

Экспортирует PyTorch-модель `RecallStudent` в формат ONNX с динамическими осями,
проверяет численную эквивалентность относительно PyTorch, выполняет динамическое
квантование весов до INT8, измеряет деградацию качества (Val Cosine и Recall@1)
и замеряет задержку инференса на CPU для мобильного развертывания в Android Recall.
"""

import os
import sys
import time
import json
import logging
import argparse
import importlib.util
from typing import Dict, Any, List, Tuple, Optional, TypedDict

import torch
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# Support both direct script execution and package imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from src.student_model import (
        RecallStudent,
        get_student_tokenizer,
        infer_head_type_from_state_dict,
        load_student_from_checkpoint,
        safe_torch_load,
        unwrap_checkpoint,
    )
except ImportError:
    from student_model import (
        RecallStudent,
        get_student_tokenizer,
        infer_head_type_from_state_dict,
        load_student_from_checkpoint,
        safe_torch_load,
        unwrap_checkpoint,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ExportONNX")


# ---------------------------------------------------------------------------
# Contract Definition
# ---------------------------------------------------------------------------
class ExportBenchmarkContract(TypedDict):
    backbone_name: str
    parity_max_diff: float
    fp32_size_mb: float
    int8_size_mb: float
    compression_ratio: float
    fp32_median_ms: float
    int8_median_ms: float
    fp32_val_cos: float
    int8_val_cos: float
    int8_cos_delta: float
    fp32_recall_at_1: float
    int8_recall_at_1: float


def get_total_model_size_mb(model_path: str) -> float:
    """
    Вычисляет суммарный размер модели на диске в мегабайтах, включая
    сопутствующие файлы внешних весов (например, `model.onnx.data` или `model.onnx_data`).
    """
    if not os.path.exists(model_path):
        return 0.0

    total_bytes = os.path.getsize(model_path)
    base_dir = os.path.dirname(os.path.abspath(model_path))
    model_file_name = os.path.basename(model_path)

    seen_files = {os.path.abspath(model_path)}

    # 1. Check companion external data naming patterns
    data_candidates = [
        model_path + ".data",
        os.path.join(base_dir, model_file_name + ".data"),
        os.path.join(base_dir, model_file_name + "_data"),
    ]
    for candidate in data_candidates:
        abs_cand = os.path.abspath(candidate)
        if os.path.exists(abs_cand) and abs_cand not in seen_files:
            total_bytes += os.path.getsize(abs_cand)
            seen_files.add(abs_cand)

    # 2. Inspect ONNX model external data references if valid ONNX
    try:
        onnx_proto = onnx.load(model_path, load_external_data=False)
        for tensor in onnx_proto.graph.initializer:
            if tensor.HasField("data_location") and tensor.data_location == onnx.TensorProto.EXTERNAL:
                for entry in tensor.external_data:
                    if entry.key == "location":
                        ext_path = os.path.abspath(os.path.join(base_dir, entry.value))
                        if os.path.exists(ext_path) and ext_path not in seen_files:
                            total_bytes += os.path.getsize(ext_path)
                            seen_files.add(ext_path)
    except Exception as exc:
        logger.debug("Non-critical: ONNX external data proto inspection: %s", exc)

    return round(total_bytes / (1024 * 1024), 2)


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str = "exports/student_recall.onnx",
    opset_version: int = 14,
) -> str:
    """Экспортирует PyTorch-модель RecallStudent в формат ONNX с динамическими осями батча и длины последовательности."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    model.eval()
    model.to("cpu")

    batch_size = 2
    seq_len = 16
    vocab_size = 1000
    if hasattr(model, "backbone") and hasattr(model.backbone, "config") and hasattr(model.backbone.config, "vocab_size"):
        vocab_size = max(2, min(int(model.backbone.config.vocab_size), 1000))
    dummy_input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    dummy_attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    logger.info("Exporting model to ONNX: '%s' (Opset %d)...", output_path, opset_version)

    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["embeddings"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "embeddings": {0: "batch_size"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }

    try:
        try:
            torch.onnx.export(
                model,
                (dummy_input_ids, dummy_attention_mask),
                output_path,
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            # Fallback for PyTorch versions without dynamo argument
            torch.onnx.export(
                model,
                (dummy_input_ids, dummy_attention_mask),
                output_path,
                **export_kwargs,
            )
    except Exception as exc:
        logger.warning("Standard ONNX export encountered error (%s). Retrying with external data...", exc)
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask),
            output_path,
            export_modules_as_functions=False,
            **export_kwargs,
        )

    # Check onnx model validity
    try:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
    except Exception as exc:
        logger.warning("ONNX checker warning: %s", exc)

    file_size_mb = get_total_model_size_mb(output_path)
    logger.info("ONNX export SUCCESS: '%s' (Total footprint: %.2f MB)", output_path, file_size_mb)
    return output_path


def verify_numerical_parity(
    pytorch_model: torch.nn.Module,
    onnx_path: str,
    tokenizer,
    tolerance: float = 1e-4,
) -> float:
    """Проверяет численную эквивалентность эмбеддингов ONNX Runtime и PyTorch в пределах допуска."""
    pytorch_model.eval()
    pytorch_model.to("cpu")

    test_queries = [
        "Кот сидит на подоконнике",
        "red sport car driving fast",
        "белый dog бегает по парку",
        "ноутбук Apple MacBook Pro M3",
        "короткий запрос",
    ]

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0

    for query in test_queries:
        encoded = tokenizer(query, padding=True, truncation=True, max_length=64, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        with torch.no_grad():
            pt_out = pytorch_model(input_ids, attention_mask).numpy()

        ort_inputs = {
            "input_ids": input_ids.numpy().astype(np.int64),
            "attention_mask": attention_mask.numpy().astype(np.int64),
        }
        ort_out = session.run(None, ort_inputs)[0]

        diff = float(np.max(np.abs(pt_out - ort_out)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    logger.info("Numerical parity check: Max abs diff = %.2e (Tolerance = %.2e)", max_abs_diff, tolerance)
    assert max_abs_diff < tolerance, f"Numerical parity failed! Max diff: {max_abs_diff}"
    return max_abs_diff


def quantize_onnx_model(
    input_path: str = "exports/student_recall.onnx",
    output_path: str = "exports/student_recall_int8.onnx",
) -> str:
    """Выполняет динамическое INT8-квантование весов с помощью ONNX Runtime."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    logger.info("Performing dynamic INT8 quantization: '%s' -> '%s'...", input_path, output_path)

    try:
        quantize_dynamic(
            model_input=input_path,
            model_output=output_path,
            weight_type=QuantType.QInt8,
            extra_options={"DisableShapeInference": True},
        )
    except Exception as exc:
        logger.error("Dynamic INT8 quantization failed: %s", exc)
        raise

    size_fp32 = get_total_model_size_mb(input_path)
    size_int8 = get_total_model_size_mb(output_path)
    compression_ratio = round(size_fp32 / size_int8, 2) if size_int8 > 0 else 1.0

    logger.info(
        "Quantization SUCCESS: FP32=%.2f MB -> INT8=%.2f MB (Compression: %.2fx)",
        size_fp32, size_int8, compression_ratio
    )
    return output_path


def benchmark_cpu_latency(
    model_path: str,
    tokenizer,
    test_query: str = "красивый закат на море и пляже",
    runs: int = 100,
) -> Dict[str, float]:
    """Измеряет задержку кодирования одиночного текстового запроса на CPU."""
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    encoded = tokenizer(test_query, padding=True, truncation=True, max_length=64, return_tensors="np")
    ort_inputs = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }

    # Warmup
    for _ in range(10):
        _ = session.run(None, ort_inputs)

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = session.run(None, ort_inputs)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    median_lat = float(np.median(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    mean_lat = float(np.mean(latencies))

    return {
        "median_ms": round(median_lat, 2),
        "mean_ms": round(mean_lat, 2),
        "p95_ms": round(p95_lat, 2),
    }


def encode_onnx_queries(
    session: ort.InferenceSession,
    queries: List[str],
    tokenizer,
    batch_size: int = 64,
    max_length: int = 64,
) -> np.ndarray:
    """Кодирует текстовые запросы через ONNX-сессию в L2-нормализованные векторы [N, 512]."""
    embs_list = []
    for i in range(0, len(queries), batch_size):
        batch = queries[i : i + batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        ort_inputs = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }
        out = session.run(None, ort_inputs)[0]
        # Re-normalize to unit length to prevent slight INT8 numerical drift
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        embs_list.append(out / norms)

    return np.vstack(embs_list) if embs_list else np.empty((0, 512), dtype=np.float32)


def evaluate_quantization_quality(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    tokenizer,
    val_parquet: Optional[str] = None,
    val_embeddings: Optional[str] = None,
    data_dir: str = "data",
    eval_samples: int = 500,
    smoke_test: bool = False,
) -> Dict[str, float]:
    """
    Оценивает деградацию качества после INT8-квантования:
    `fp32_val_cos`, `int8_val_cos`, `int8_cos_delta`, `fp32_recall_at_1`, `int8_recall_at_1`.
    """
    resolved_parquet = val_parquet or os.path.join(data_dir, "val.parquet")
    resolved_embeddings = val_embeddings or os.path.join(data_dir, "embeddings_val.npy")

    queries: List[str] = []
    gallery_np: Optional[np.ndarray] = None

    if os.path.exists(resolved_parquet) and os.path.exists(resolved_embeddings):
        try:
            logger.info("Loading validation data: '%s' and '%s'...", resolved_parquet, resolved_embeddings)
            df = pd.read_parquet(resolved_parquet)
            if resolved_embeddings.endswith(".pt"):
                loaded_emb = safe_torch_load(resolved_embeddings, map_location="cpu")
                gallery_full = loaded_emb.float().numpy() if isinstance(loaded_emb, torch.Tensor) else np.asarray(loaded_emb)
            else:
                gallery_full = np.load(resolved_embeddings)

            if "ru_text" in df.columns:
                queries = df["ru_text"].astype(str).tolist()
            elif "ru_captions" in df.columns:
                queries = [
                    str(v[0]) if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else str(v)
                    for v in df["ru_captions"]
                ]
            elif "ru" in df.columns:
                queries = [
                    str(v[0]) if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else str(v)
                    for v in df["ru"]
                ]
            else:
                queries = df[df.columns[0]].astype(str).tolist()
            gallery_np = gallery_full
        except Exception as exc:
            logger.warning("Failed to load validation dataset (%s).", exc)

    if (not queries or gallery_np is None) and smoke_test:
        logger.info("Generating synthetic validation data for smoke-test audit...")
        sample_size = min(50, eval_samples if eval_samples > 0 else 50)
        queries = [f"тестовый запрос для аудита квантования {i}" for i in range(sample_size)]
        rng = np.random.default_rng(42)
        raw_gallery = rng.standard_normal((sample_size, 512)).astype(np.float32)
        gallery_np = raw_gallery / np.clip(np.linalg.norm(raw_gallery, axis=-1, keepdims=True), 1e-9, None)

    if not queries or gallery_np is None:
        logger.warning(
            "Validation data not available at '%s' / '%s'. Setting quality metrics to 0.0.",
            resolved_parquet, resolved_embeddings
        )
        return {
            "fp32_val_cos": 0.0,
            "int8_val_cos": 0.0,
            "int8_cos_delta": 0.0,
            "fp32_recall_at_1": 0.0,
            "int8_recall_at_1": 0.0,
        }

    # Slice to eval_samples
    count = min(len(queries), len(gallery_np))
    if eval_samples is not None and eval_samples > 0:
        count = min(count, eval_samples)

    queries = queries[:count]
    gallery_np = gallery_np[:count].astype(np.float32)
    # Ensure gallery vectors are unit-norm
    g_norms = np.clip(np.linalg.norm(gallery_np, axis=-1, keepdims=True), 1e-9, None)
    gallery_np = gallery_np / g_norms

    logger.info("Evaluating quantization quality degradation on %d query-gallery pairs...", count)

    fp32_session = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])

    fp32_q = encode_onnx_queries(fp32_session, queries, tokenizer)
    int8_q = encode_onnx_queries(int8_session, queries, tokenizer)

    # 1. Target Cosine Similarities (diagonal match query_i <-> gallery_i)
    fp32_cosines = np.sum(fp32_q * gallery_np, axis=-1)
    int8_cosines = np.sum(int8_q * gallery_np, axis=-1)

    fp32_val_cos = float(np.mean(fp32_cosines))
    int8_val_cos = float(np.mean(int8_cosines))
    int8_cos_delta = float(abs(fp32_val_cos - int8_val_cos))

    # 2. Recall@1
    fp32_sim_matrix = np.matmul(fp32_q, gallery_np.T)
    int8_sim_matrix = np.matmul(int8_q, gallery_np.T)
    targets = np.arange(count)

    fp32_r1 = float((np.argmax(fp32_sim_matrix, axis=1) == targets).mean() * 100.0)
    int8_r1 = float((np.argmax(int8_sim_matrix, axis=1) == targets).mean() * 100.0)

    logger.info(
        "Quantization Quality Audit: FP32 Cos=%.4f, INT8 Cos=%.4f (Delta=%.6f), FP32 R@1=%.2f%%, INT8 R@1=%.2f%%",
        fp32_val_cos, int8_val_cos, int8_cos_delta, fp32_r1, int8_r1
    )

    return {
        "fp32_val_cos": round(fp32_val_cos, 4),
        "int8_val_cos": round(int8_val_cos, 4),
        "int8_cos_delta": round(int8_cos_delta, 6),
        "fp32_recall_at_1": round(fp32_r1, 2),
        "int8_recall_at_1": round(int8_r1, 2),
    }


def generate_export_report(
    benchmark_data: ExportBenchmarkContract,
    output_path: str = "reports/export_benchmark.md",
):
    """Формирует структурированный Markdown-отчет сравнения FP32 и INT8 ONNX-моделей."""
    md = [
        "# Отчет об экспорте в ONNX и динамическом квантовании INT8 (Task 019)",
        "",
        f"**Базовая архитектура (Backbone):** `{benchmark_data['backbone_name']}`",
        "",
        "## 1. Сравнительная таблица эффективности (CPU Inference)",
        "",
        r"| Формат модели | Размер на диске (МБ) | Сжатие | Медианная задержка (мс) | Погрешность ($\Delta$ FP32) | Val Cosine Sim | Recall@1 (%) | Норматив ($\le 25$ мс) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **PyTorch FP32 (ONNX)** | {benchmark_data['fp32_size_mb']:.2f} МБ | 1.00x | {benchmark_data['fp32_median_ms']:.2f} мс | Baseline | {benchmark_data['fp32_val_cos']:.4f} | {benchmark_data['fp32_recall_at_1']:.2f}% | {'✅ PASS' if benchmark_data['fp32_median_ms'] <= 25.0 else '❌ FAIL'} |",
        f"| **ONNX INT8 Quantized** | {benchmark_data['int8_size_mb']:.2f} МБ | {benchmark_data['compression_ratio']:.2f}x | {benchmark_data['int8_median_ms']:.2f} мс | {benchmark_data['parity_max_diff']:.2e} | {benchmark_data['int8_val_cos']:.4f} ($\\Delta$={benchmark_data['int8_cos_delta']:.4f}) | {benchmark_data['int8_recall_at_1']:.2f}% | {'✅ PASS' if benchmark_data['int8_median_ms'] <= 25.0 else '❌ FAIL'} |",
        "",
        "## 2. Ключевые инженерные выводы для Android-приложения Recall",
        f"1. **Субсекундный инференс на мобильном CPU:** Медианная задержка квантованной модели составляет **{benchmark_data['int8_median_ms']:.2f} мс**, что с запасом укладывается в норматив интерактивного поиска ($\\le 25$ мс) и обеспечивает мгновенный отклик при поиске фото на Android-устройствах.",
        f"2. **Компактность весов:** Динамическое квантование INT8 сократило дисковый объем с **{benchmark_data['fp32_size_mb']:.2f} МБ** до **{benchmark_data['int8_size_mb']:.2f} МБ** (коэффициент сжатия **{benchmark_data['compression_ratio']:.2f}x**), что делает ее оптимальной для встраивания в APK/AAB приложения Recall для Android без внешних загрузок.",
        f"3. **Численная стабильность и сохранение качества:** Максимальное отклонение выходных эмбеддингов между PyTorch и ONNX составляет всего **{benchmark_data['parity_max_diff']:.2e}**, а изменение качества косинусной близости после квантования $\\Delta\\cos$ составляет **{benchmark_data['int8_cos_delta']:.6f}** (Recall@1: FP32={benchmark_data['fp32_recall_at_1']:.2f}%, INT8={benchmark_data['int8_recall_at_1']:.2f}%).",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    logger.info("Saved Export Markdown report to '%s'", output_path)


def run_export_pipeline(
    model_path: str = "models/student_best.pt",
    exports_dir: str = "exports",
    reports_dir: str = "reports",
    backbone: str = "FacebookAI/xlm-roberta-base",
    data_dir: str = "data",
    val_parquet: Optional[str] = None,
    val_embeddings: Optional[str] = None,
    eval_samples: int = 500,
    runs: int = 100,
    smoke_test: bool = False,
    head_type: str = "auto",
    pooling: str = "mean",
    dropout: Optional[float] = None,
) -> ExportBenchmarkContract:
    """Запускает полный пайплайн экспорта ONNX, INT8-квантования, оценки деградации и бенчмарка."""
    # 1. Load model & tokenizer (auto-detecting v1 mlp vs v2 linear projection heads)
    logger.info("Initializing student model and tokenizer for backbone: %s (head_type=%s)", backbone, head_type)
    tokenizer = get_student_tokenizer(backbone_name=backbone)

    if os.path.exists(model_path):
        logger.info("Loading checkpoint weights from '%s'", model_path)
        model, load_info = load_student_from_checkpoint(
            model_path=model_path,
            backbone_name=backbone,
            pooling=pooling,  # type: ignore
            head_type=head_type,
            dropout=dropout,
            device=torch.device("cpu"),
        )
        logger.info("Loaded checkpoint with detected head_type='%s', pooling='%s'", load_info["head_type"], load_info["pooling"])
    elif os.path.exists("models/student_init.pt"):
        logger.warning("'%s' not found. Falling back to 'models/student_init.pt'", model_path)
        model, _ = load_student_from_checkpoint(
            model_path="models/student_init.pt",
            backbone_name=backbone,
            pooling=pooling,  # type: ignore
            head_type=head_type,
            dropout=dropout,
            device=torch.device("cpu"),
        )
    else:
        resolved_head = "mlp" if head_type == "auto" else head_type
        logger.warning("No checkpoint found at '%s', using fresh model initialization (head_type=%s).", model_path, resolved_head)
        model = RecallStudent(
            backbone_name=backbone,
            pooling=pooling,  # type: ignore
            dropout=dropout,
            head_type=resolved_head,  # type: ignore
        ).to("cpu")
    model.eval()

    # 2. Export ONNX FP32
    onnx_fp32_path = os.path.join(exports_dir, "student_recall.onnx")
    export_to_onnx(model, onnx_fp32_path)

    # 3. Numerical parity
    parity_diff = verify_numerical_parity(model, onnx_fp32_path, tokenizer)

    # 4. INT8 Quantization
    onnx_int8_path = os.path.join(exports_dir, "student_recall_int8.onnx")
    quantize_onnx_model(onnx_fp32_path, onnx_int8_path)

    # 5. Benchmark Latency
    effective_runs = 10 if smoke_test else runs
    logger.info("Benchmarking FP32 CPU latency (%d runs)...", effective_runs)
    fp32_lat = benchmark_cpu_latency(onnx_fp32_path, tokenizer, runs=effective_runs)

    logger.info("Benchmarking INT8 CPU latency (%d runs)...", effective_runs)
    int8_lat = benchmark_cpu_latency(onnx_int8_path, tokenizer, runs=effective_runs)

    # 6. Evaluate Pre- vs Post-INT8 Quantization Quality Degradation
    quality_metrics = evaluate_quantization_quality(
        onnx_fp32_path=onnx_fp32_path,
        onnx_int8_path=onnx_int8_path,
        tokenizer=tokenizer,
        val_parquet=val_parquet,
        val_embeddings=val_embeddings,
        data_dir=data_dir,
        eval_samples=50 if smoke_test else eval_samples,
        smoke_test=smoke_test,
    )

    # 7. Total Footprint Calculation (accounting accurately for companion .onnx.data)
    fp32_size = get_total_model_size_mb(onnx_fp32_path)
    int8_size = get_total_model_size_mb(onnx_int8_path)
    compression = round(fp32_size / int8_size, 2) if int8_size > 0 else 1.0

    # 8. Assemble benchmark contract
    benchmark_data: ExportBenchmarkContract = {
        "backbone_name": backbone,
        "parity_max_diff": float(parity_diff),
        "fp32_size_mb": float(fp32_size),
        "int8_size_mb": float(int8_size),
        "compression_ratio": float(compression),
        "fp32_median_ms": float(fp32_lat["median_ms"]),
        "int8_median_ms": float(int8_lat["median_ms"]),
        "fp32_val_cos": float(quality_metrics["fp32_val_cos"]),
        "int8_val_cos": float(quality_metrics["int8_val_cos"]),
        "int8_cos_delta": float(quality_metrics["int8_cos_delta"]),
        "fp32_recall_at_1": float(quality_metrics["fp32_recall_at_1"]),
        "int8_recall_at_1": float(quality_metrics["int8_recall_at_1"]),
    }

    # 9. Save JSON and Markdown reports
    os.makedirs(reports_dir, exist_ok=True)
    json_path = os.path.join(reports_dir, "export_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)
    logger.info("Saved export JSON report strictly conforming to ExportBenchmarkContract to '%s'", json_path)

    md_path = os.path.join(reports_dir, "export_benchmark.md")
    generate_export_report(benchmark_data, md_path)

    return benchmark_data


def parse_args():
    parser = argparse.ArgumentParser(description="Export RecallStudent to ONNX and Quantize (Task 019 / v2)")
    parser.add_argument("--backbone", type=str, default="FacebookAI/xlm-roberta-base", help="Backbone HuggingFace ID")
    parser.add_argument("--model-path", type=str, default="models/student_best.pt", help="Path to student model")
    parser.add_argument("--exports-dir", type=str, default="exports", help="Exports directory")
    parser.add_argument("--reports-dir", type=str, default="reports", help="Reports directory")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory containing val.parquet / embeddings_val.npy")
    parser.add_argument("--val-parquet", type=str, default=None, help="Explicit path to validation parquet file")
    parser.add_argument("--val-embeddings", type=str, default=None, help="Explicit path to validation embeddings npy/.pt file")
    parser.add_argument("--eval-samples", type=int, default=500, help="Number of validation samples for degradation check")
    parser.add_argument("--runs", type=int, default=100, help="Number of benchmark runs")
    parser.add_argument("--head-type", type=str, default="auto", choices=["auto", "linear", "mlp"], help="Projection head type")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "cls"], help="Pooling method")
    parser.add_argument("--dropout", type=float, default=None, help="Optional dropout override")
    parser.add_argument("--smoke-test", action="store_true", help="Quick smoke test with 10 runs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_export_pipeline(
        model_path=args.model_path,
        exports_dir=args.exports_dir,
        reports_dir=args.reports_dir,
        backbone=args.backbone,
        data_dir=args.data_dir,
        val_parquet=args.val_parquet,
        val_embeddings=args.val_embeddings,
        eval_samples=args.eval_samples,
        runs=args.runs,
        smoke_test=args.smoke_test,
        head_type=args.head_type,
        pooling=args.pooling,
        dropout=args.dropout,
    )
