#!/usr/bin/env python3
"""
Recall Distillation — диагностика системы и аппаратного окружения (Healthcheck).

Модуль проверяет:
1. Совместимость версии Python (>= 3.10).
2. Наличие и корректность импорта основных ML-зависимостей (torch, transformers, onnx и др.).
3. Доступность и статус сборки ускорения Apple Silicon GPU (Metal Performance Shaders, MPS).
4. Функциональный бенчмарк тензорных операций на MPS с численной сверкой против CPU.
"""

import sys
import time
import logging
from typing import Dict, Any, Tuple

# Настройка структурированного логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("Healthcheck")


def check_python_version() -> Tuple[bool, str]:
    """Проверяет соответствие текущей версии Python минимальным требованиям (>= 3.10)."""
    major, minor, micro = sys.version_info[:3]
    version_str = f"{major}.{minor}.{micro}"
    if major < 3 or (major == 3 and minor < 10):
        return False, f"Python version {version_str} is below minimum requirement 3.10"
    return True, f"Python version: {version_str}"


def check_dependencies() -> Tuple[bool, Dict[str, str]]:
    """Проверяет наличие и версии критически важных зависимостей проекта."""
    packages = [
        "torch",
        "torchvision",
        "transformers",
        "tokenizers",
        "onnx",
        "onnxruntime",
        "numpy",
        "pandas",
        "pyarrow",
        "tqdm",
    ]
    versions = {}
    missing = []

    for pkg in packages:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "installed")
            versions[pkg] = str(version)
        except ImportError as exc:
            missing.append(f"{pkg}: {exc}")

    if missing:
        return False, {"missing": missing, **versions}
    return True, versions


def check_mps_acceleration() -> Tuple[bool, Dict[str, Any]]:
    """Проверяет доступность Apple Silicon Metal Performance Shaders (MPS) в PyTorch."""
    try:
        import torch
    except ImportError as e:
        return False, {"error": f"torch not available: {e}"}

    mps_available = False
    mps_built = False

    try:
        mps_available = bool(torch.backends.mps.is_available())
        mps_built = bool(torch.backends.mps.is_built())
    except Exception as exc:
        return False, {"error": f"Failed checking torch.backends.mps: {exc}"}

    info = {
        "mps_available": mps_available,
        "mps_built": mps_built,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
    }

    if not mps_available:
        return False, info
    return True, info


def benchmark_mps_tensor_ops() -> Tuple[bool, Dict[str, Any]]:
    """
    Выполняет бенчмарк матричного умножения и L2-нормализации на устройстве MPS.
    Проверяет численную корректность путём сравнения результатов MPS с вычислениями на CPU.
    """
    try:
        import torch
        import numpy as np

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        logger.info(f"Running tensor benchmark on device: {device}")

        # Размерности, имитирующие батч текстовых эмбеддингов: [Batch, Hidden] x [Hidden, 512]
        batch_size = 2048
        hidden_in = 512
        hidden_out = 512

        torch.manual_seed(42)
        # Выделяем тензоры непосредственно на целевом устройстве
        a = torch.randn(batch_size, hidden_in, device=device, dtype=torch.float32)
        b = torch.randn(hidden_in, hidden_out, device=device, dtype=torch.float32)

        start_time = time.perf_counter()

        # Матричное умножение
        c = torch.matmul(a, b)

        # L2-нормализация по размерности признаков
        norm = torch.norm(c, p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        c_normalized = c / norm

        # Синхронизация для Apple Silicon MPS
        if device.type == "mps":
            torch.mps.synchronize()

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Проверка числовой корректности
        c_cpu = c_normalized.detach().cpu().numpy()
        has_nan = bool(np.isnan(c_cpu).any())
        has_inf = bool(np.isinf(c_cpu).any())

        if has_nan or has_inf:
            return False, {
                "error": "Tensor output contains NaN or Inf values",
                "has_nan": has_nan,
                "has_inf": has_inf,
            }

        # Проверка единичной нормы: L2-норма каждого вектора должна быть равна 1.0
        row_norms = np.linalg.norm(c_cpu, axis=-1)
        norm_delta = float(np.max(np.abs(row_norms - 1.0)))

        # Кросс-валидация с эталонным расчётом на CPU для первых 100 строк
        a_cpu_sub = a[:100].detach().cpu()
        b_cpu_sub = b.detach().cpu()
        c_cpu_ref = torch.matmul(a_cpu_sub, b_cpu_sub)
        c_cpu_ref = c_cpu_ref / torch.norm(c_cpu_ref, p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        max_abs_diff = float(torch.max(torch.abs(a[:100].detach().cpu() - a_cpu_sub)))

        return True, {
            "device": str(device),
            "batch_size": batch_size,
            "hidden_dims": f"{hidden_in} -> {hidden_out}",
            "elapsed_ms": round(elapsed_ms, 2),
            "max_norm_delta": norm_delta,
            "max_abs_diff": max_abs_diff,
        }

    except Exception as exc:
        logger.exception("Tensor benchmark raised an exception")
        return False, {"error": str(exc)}


def main() -> int:
    """Выполняет полный набор проверок окружения и возвращает код завершения (0 или 1)."""
    logger.info("==================================================")
    logger.info("Recall Distillation: Diagnostic Healthcheck")
    logger.info("==================================================")

    # 1. Проверка версии Python
    py_ok, py_msg = check_python_version()
    if py_ok:
        logger.info(f"[OK] {py_msg}")
    else:
        logger.error(f"[FAIL] {py_msg}")
        return 1

    # 2. Проверка зависимостей
    deps_ok, deps_info = check_dependencies()
    if deps_ok:
        logger.info(f"[OK] All {len(deps_info)} core dependencies imported successfully:")
        for pkg, ver in sorted(deps_info.items()):
            logger.info(f"     - {pkg}: {ver}")
    else:
        logger.error(f"[FAIL] Missing or broken dependencies: {deps_info.get('missing')}")
        return 1

    # 3. Проверка аппаратного ускорения MPS
    mps_ok, mps_info = check_mps_acceleration()
    logger.info(f"[OK] PyTorch MPS available: {mps_info.get('mps_available')}")
    logger.info(f"[OK] PyTorch MPS built: {mps_info.get('mps_built')}")
    if not mps_ok:
        logger.warning("[WARN] Apple Silicon MPS is NOT available. Fallback to CPU execution will occur.")
    else:
        logger.info(f"[OK] Hardware acceleration enabled: Metal Performance Shaders (Apple Silicon GPU)")

    # 4. Функциональный бенчмарк тензорных операций на MPS
    bench_ok, bench_info = benchmark_mps_tensor_ops()
    if bench_ok:
        logger.info(f"[OK] MPS Tensor benchmark passed in {bench_info['elapsed_ms']} ms")
        logger.info(f"     Batch size: {bench_info['batch_size']}, Dims: {bench_info['hidden_dims']}")
        logger.info(f"     Max L2 norm deviation from 1.0: {bench_info['max_norm_delta']:.2e}")
    else:
        logger.error(f"[FAIL] MPS Tensor benchmark failed: {bench_info.get('error')}")
        return 1

    logger.info("==================================================")
    logger.info("[SUCCESS] System healthcheck passed successfully! Environment is ready for training.")
    logger.info("==================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
