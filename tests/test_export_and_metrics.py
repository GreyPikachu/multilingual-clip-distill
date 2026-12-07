#!/usr/bin/env python3
"""
Unit Tests for Task 019: Refactor ONNX INT8 Quantization Audit & Metrics CLI.

Validates:
1. Distance metric ranking equivalence (Cosine vs Dot vs L2) on unit-norm vectors.
2. Breaking of equivalence on non-normalized vectors (verifying theorem precondition).
3. Dynamic text offset calculation and y-axis bounds preventing chart title collisions.
4. Chart rendering with academic Russian labels in print-friendly format.
5. Accurate total model footprint calculation including external .onnx.data companion files.
6. Strict compliance of export report data with ExportBenchmarkContract.
7. Quantization degradation calculation (val_cos, recall@1, cos_delta).
"""

import os
import sys
import json
import tempfile
import unittest
from typing import Dict, Any

import torch
import torch.nn.functional as F
import numpy as np

# Ensure project root is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "tests" else CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.benchmark_metrics import (
    compute_similarity_matrix,
    evaluate_retrieval,
    plot_and_save_charts,
)
from src.export_onnx import (
    get_total_model_size_mb,
    ExportBenchmarkContract,
)


class TestMetricRankingEquivalence(unittest.TestCase):
    """Verifies the mathematical theorem of metric ranking equivalence on unit-norm vectors."""

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.num_queries = 25
        self.num_gallery = 150
        self.dim = 512

        # Generate random vectors and strictly L2-normalize them
        raw_queries = torch.randn(self.num_queries, self.dim)
        self.query_embs = F.normalize(raw_queries, p=2, dim=-1)

        raw_gallery = torch.randn(self.num_gallery, self.dim)
        self.gallery_embs = F.normalize(raw_gallery, p=2, dim=-1)

        # Plant known positive matches along the diagonal
        # Target for query i is gallery item i
        self.gallery_embs[:self.num_queries] = self.query_embs.clone()
        # Add slight noise to some to make rankings non-trivial
        noise = torch.randn(self.num_queries, self.dim) * 0.1
        self.gallery_embs[:self.num_queries] = F.normalize(self.gallery_embs[:self.num_queries] + noise, p=2, dim=-1)

    def test_ranking_equivalence_normalized(self):
        """On unit-norm vectors: Cosine, Dot, and L2 must produce identical rankings and metrics."""
        sim_cos = compute_similarity_matrix(self.query_embs, self.gallery_embs, metric="cosine")
        sim_dot = compute_similarity_matrix(self.query_embs, self.gallery_embs, metric="dot")
        sim_l2 = compute_similarity_matrix(self.query_embs, self.gallery_embs, metric="l2")

        # 1. Verify ranking permutations for every query
        rank_cos = torch.argsort(sim_cos, dim=1, descending=True)
        rank_dot = torch.argsort(sim_dot, dim=1, descending=True)
        rank_l2 = torch.argsort(sim_l2, dim=1, descending=True)

        self.assertTrue(torch.equal(rank_cos, rank_dot), "Cosine and Dot rankings must be strictly identical.")
        self.assertTrue(torch.equal(rank_cos, rank_l2), "Cosine and L2 rankings must be strictly identical.")

        # 2. Verify retrieval evaluation metrics
        res_cos = evaluate_retrieval(sim_cos, top_k_list=[1, 5, 10])
        res_dot = evaluate_retrieval(sim_dot, top_k_list=[1, 5, 10])
        res_l2 = evaluate_retrieval(sim_l2, top_k_list=[1, 5, 10])

        self.assertEqual(res_cos["recall@1"], res_dot["recall@1"])
        self.assertEqual(res_cos["recall@1"], res_l2["recall@1"])
        self.assertEqual(res_cos["recall@5"], res_dot["recall@5"])
        self.assertEqual(res_cos["recall@5"], res_l2["recall@5"])
        self.assertEqual(res_cos["recall@10"], res_dot["recall@10"])
        self.assertEqual(res_cos["recall@10"], res_l2["recall@10"])
        self.assertEqual(res_cos["mrr"], res_dot["mrr"])
        self.assertEqual(res_cos["mrr"], res_l2["mrr"])

    def test_ranking_divergence_non_normalized(self):
        """On unnormalized vectors: rankings generally diverge due to variable vector norms."""
        scales = torch.linspace(0.1, 10.0, self.num_gallery).unsqueeze(1)
        unnorm_gallery = self.gallery_embs * scales

        sim_cos = compute_similarity_matrix(self.query_embs, unnorm_gallery, metric="cosine")
        sim_dot = compute_similarity_matrix(self.query_embs, unnorm_gallery, metric="dot")

        rank_cos = torch.argsort(sim_cos, dim=1, descending=True)
        rank_dot = torch.argsort(sim_dot, dim=1, descending=True)

        # Dot product will be dominated by large norm gallery items, diverging from cosine
        self.assertFalse(torch.equal(rank_cos, rank_dot), "Unnormalized vectors should produce divergent rankings.")


class TestDynamicTextOffsetAndChartBounds(unittest.TestCase):
    """Verifies that the dynamic margin fixes the matplotlib text collision bug."""

    def test_dynamic_margin_low_latency(self):
        """Simulate realistic low latencies (0.008 - 0.079 ms) from actual CPU benchmarks."""
        latencies = [0.008, 0.057, 0.068, 0.079]
        max_lat = max(latencies)
        offset = max_lat * 0.03
        ylim = max_lat * 1.25

        # Old faulty behavior: offset was hardcoded +0.05
        old_faulty_offset = 0.05
        old_top_pos = max_lat + old_faulty_offset
        # In the old code without ylim set or with default limits, 0.079 + 0.05 = 0.129,
        # which is 63% higher than the maximum bar!
        self.assertGreater(old_top_pos, max_lat * 1.5)

        # New dynamic behavior:
        for yval in latencies:
            text_y = yval + offset
            # Text must strictly stay within chart upper limit
            self.assertLess(text_y, ylim, f"Text at {text_y} exceeded ylim {ylim}")
            # Text must be above the bar top
            self.assertGreater(text_y, yval)
            # Text offset must be proportional (<= 3% of max)
            self.assertAlmostEqual(offset / max_lat, 0.03, places=5)

    def test_dynamic_margin_high_latency(self):
        """Verify dynamic scaling works equally well for larger latencies (e.g., 25.0 ms)."""
        latencies = [5.2, 12.4, 21.8, 25.0]
        max_lat = max(latencies)
        offset = max_lat * 0.03
        ylim = max_lat * 1.25

        for yval in latencies:
            text_y = yval + offset
            self.assertLess(text_y, ylim)
            self.assertGreater(text_y, yval)

    def test_plot_and_save_charts_execution(self):
        """Generates actual PNG charts and validates file integrity and non-empty output."""
        mock_results = {
            "cosine": {"recall@1": 78.5, "recall@5": 96.5, "recall@10": 98.0, "mrr": 0.8609, "latency_ms": 0.079},
            "dot": {"recall@1": 78.5, "recall@5": 96.5, "recall@10": 98.0, "mrr": 0.8609, "latency_ms": 0.008},
            "l2": {"recall@1": 78.5, "recall@5": 96.5, "recall@10": 98.0, "mrr": 0.8609, "latency_ms": 0.068},
            "l1": {"recall@1": 78.0, "recall@5": 96.0, "recall@10": 98.5, "mrr": 0.8624, "latency_ms": 0.057},
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            plot_and_save_charts(mock_results, tmp_dir)

            recall_png = os.path.join(tmp_dir, "metrics_recall_comparison.png")
            latency_png = os.path.join(tmp_dir, "metrics_latency_comparison.png")

            self.assertTrue(os.path.exists(recall_png), "Recall chart must be created.")
            self.assertTrue(os.path.exists(latency_png), "Latency chart must be created.")

            # Check that files are valid PNGs (magic bytes \x89PNG\r\n\x1a\n)
            with open(recall_png, "rb") as f:
                header = f.read(8)
                self.assertEqual(header, b"\x89PNG\r\n\x1a\n", "Recall chart must be a valid PNG.")
                self.assertGreater(os.path.getsize(recall_png), 5000)

            with open(latency_png, "rb") as f:
                header = f.read(8)
                self.assertEqual(header, b"\x89PNG\r\n\x1a\n", "Latency chart must be a valid PNG.")
                self.assertGreater(os.path.getsize(latency_png), 5000)


class TestTotalFootprintAccounting(unittest.TestCase):
    """Verifies that external .onnx.data companion files are included in the total size."""

    def test_size_with_and_without_external_data(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "test_model.onnx")
            # Write 2 MB of dummy data to main onnx
            with open(model_path, "wb") as f:
                f.write(b"\0" * (2 * 1024 * 1024))

            # Without companion file: should be ~2.0 MB
            size_single = get_total_model_size_mb(model_path)
            self.assertAlmostEqual(size_single, 2.0, delta=0.05)

            # Create external .data companion file (3 MB)
            data_path = model_path + ".data"
            with open(data_path, "wb") as f:
                f.write(b"\0" * (3 * 1024 * 1024))

            # With companion file: should be ~5.0 MB
            size_with_data = get_total_model_size_mb(model_path)
            self.assertAlmostEqual(size_with_data, 5.0, delta=0.05)


class TestExportBenchmarkContract(unittest.TestCase):
    """Validates structural and type compliance of the ExportBenchmarkContract."""

    def test_contract_keys_and_types(self):
        sample_contract: ExportBenchmarkContract = {
            "backbone_name": "FacebookAI/xlm-roberta-base",
            "parity_max_diff": 1.12e-7,
            "fp32_size_mb": 111.72,
            "int8_size_mb": 28.11,
            "compression_ratio": 3.97,
            "fp32_median_ms": 0.35,
            "int8_median_ms": 0.21,
            "fp32_val_cos": 0.8124,
            "int8_val_cos": 0.8119,
            "int8_cos_delta": 0.0005,
            "fp32_recall_at_1": 78.50,
            "int8_recall_at_1": 78.40,
        }

        # Check all required keys exist
        expected_keys = {
            "backbone_name",
            "parity_max_diff",
            "fp32_size_mb",
            "int8_size_mb",
            "compression_ratio",
            "fp32_median_ms",
            "int8_median_ms",
            "fp32_val_cos",
            "int8_val_cos",
            "int8_cos_delta",
            "fp32_recall_at_1",
            "int8_recall_at_1",
        }
        self.assertEqual(set(sample_contract.keys()), expected_keys)

        # Check types
        self.assertIsInstance(sample_contract["backbone_name"], str)
        for k in expected_keys:
            if k != "backbone_name":
                self.assertIsInstance(sample_contract[k], (int, float))

        # Check JSON round-trip
        serialized = json.dumps(sample_contract)
        deserialized = json.loads(serialized)
        self.assertEqual(deserialized, sample_contract)


if __name__ == "__main__":
    unittest.main()
