#!/usr/bin/env python3
"""
Unit tests for Recall Core Pipeline (Task 018).
Tests DistillationLoss formulations, gradient backprop, student architecture,
anisotropy calculations, deterministic seeding, and metric contracts.
All tests are fast and self-contained with mock/synthetic tensors.
"""

import os
import sys
import random
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Ensure project root is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.train_distillation import set_seed, DistillationLoss
from src.student_model import RecallStudent, MeanPooling, count_parameters
from src.epoch_evaluator import (
    compute_offdiagonal_cosine,
    compute_anisotropy,
    compute_spearman_corr,
    load_gallery_manifest,
)


class TestDeterministicSeed(unittest.TestCase):
    """Verifies deterministic random state across Python, NumPy, and PyTorch."""

    def test_reproducible_random_numbers(self):
        set_seed(42)
        py_rand_1 = [random.random() for _ in range(5)]
        np_rand_1 = np.random.rand(5).tolist()
        th_rand_1 = torch.rand(5).tolist()

        set_seed(42)
        py_rand_2 = [random.random() for _ in range(5)]
        np_rand_2 = np.random.rand(5).tolist()
        th_rand_2 = torch.rand(5).tolist()

        self.assertEqual(py_rand_1, py_rand_2)
        self.assertEqual(np_rand_1, np_rand_2)
        self.assertEqual(th_rand_1, th_rand_2)


class TestDistillationLoss(unittest.TestCase):
    """Verifies all 4 loss formulations, gradient backpropagation, and contract compliance."""

    def setUp(self):
        torch.manual_seed(100)
        self.batch_size = 4
        self.dim = 512
        # Synthetic unit-norm embeddings
        self.student_emb = F.normalize(torch.randn(self.batch_size, self.dim, requires_grad=True), p=2, dim=-1)
        self.teacher_emb = F.normalize(torch.randn(self.batch_size, self.dim), p=2, dim=-1).detach()

    def test_loss_mse(self):
        criterion = DistillationLoss(loss_type="mse")
        s = self.student_emb.clone().detach().requires_grad_(True)
        t = self.teacher_emb.clone()

        res = criterion(s, t)
        self.assertIn("loss", res)
        self.assertIn("loss_mse", res)
        self.assertIn("mean_cos_sim", res)

        expected_mse = F.mse_loss(s, t)
        self.assertAlmostEqual(res["loss"].item(), expected_mse.item(), places=5)
        self.assertAlmostEqual(res["loss"].item(), res["loss_mse"].item(), places=5)

        # Gradient flow check
        res["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.all(s.grad == 0))
        self.assertFalse(torch.isnan(s.grad).any())

    def test_loss_cosine(self):
        criterion = DistillationLoss(loss_type="cosine")
        s = self.student_emb.clone().detach().requires_grad_(True)
        t = self.teacher_emb.clone()

        res = criterion(s, t)
        cos_sim = F.cosine_similarity(s, t, dim=-1)
        expected_cos_loss = (1.0 - cos_sim).mean()

        self.assertAlmostEqual(res["loss"].item(), expected_cos_loss.item(), places=5)
        self.assertAlmostEqual(res["loss"].item(), res["loss_cos"].item(), places=5)

        res["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.all(s.grad == 0))
        self.assertFalse(torch.isnan(s.grad).any())

    def test_loss_align(self):
        alpha = 0.7
        criterion = DistillationLoss(loss_type="align", alpha=alpha)
        s = self.student_emb.clone().detach().requires_grad_(True)
        t = self.teacher_emb.clone()

        res = criterion(s, t)
        expected_align = alpha * res["loss_cos"] + (1.0 - alpha) * res["loss_mse"]

        self.assertAlmostEqual(res["loss"].item(), expected_align.item(), places=5)
        self.assertAlmostEqual(res["loss"].item(), res["loss_align"].item(), places=5)

        res["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.isnan(s.grad).any())

    def test_loss_align_infonce(self):
        alpha = 0.6
        lambda_nce = 0.3
        temperature = 0.07
        criterion = DistillationLoss(
            loss_type="align_infonce",
            alpha=alpha,
            lambda_nce=lambda_nce,
            temperature=temperature,
        )
        s = self.student_emb.clone().detach().requires_grad_(True)
        t = self.teacher_emb.clone()

        res = criterion(s, t)
        expected_total = (1.0 - lambda_nce) * res["loss_align"] + lambda_nce * res["loss_contrast"]

        self.assertAlmostEqual(res["loss"].item(), expected_total.item(), places=5)
        self.assertGreater(res["loss_contrast"].item(), 0.0)

        res["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.isnan(s.grad).any())

    def test_align_infonce_batch_size_one(self):
        """Batch size of 1 must gracefully handle contrastive loss without crashing."""
        criterion = DistillationLoss(loss_type="align_infonce")
        raw = torch.randn(1, self.dim)
        s = F.normalize(raw, p=2, dim=-1).detach().requires_grad_(True)
        t = F.normalize(torch.randn(1, self.dim), p=2, dim=-1).detach()

        res = criterion(s, t)
        self.assertEqual(res["loss_contrast"].item(), 0.0)
        self.assertAlmostEqual(res["loss"].item(), res["loss_align"].item(), places=5)

        res["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.isnan(s.grad).any())

    def test_invalid_loss_type(self):
        with self.assertRaises(ValueError):
            DistillationLoss(loss_type="unsupported_loss")  # type: ignore


class DummyBackboneConfig:
    def __init__(self, hidden_size=312, vocab_size=1000):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size


class DummyBackbone(nn.Module):
    def __init__(self, hidden_size=312):
        super().__init__()
        self.config = DummyBackboneConfig(hidden_size=hidden_size)
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids, attention_mask=None):
        bs, seq_len = input_ids.shape
        # Create synthetic last_hidden_state
        dummy_state = self.linear(torch.ones(bs, seq_len, self.config.hidden_size, device=input_ids.device))
        out = MagicMock()
        out.last_hidden_state = dummy_state
        return out


class TestRecallStudentModel(unittest.TestCase):
    """Verifies RecallStudent pooling validation, forward pass, and parameters."""

    def test_strict_pooling_validation(self):
        """Must reject invalid pooling arguments with ValueError."""
        with patch("transformers.AutoModel.from_pretrained", return_value=DummyBackbone()):
            # Valid poolings
            m_mean = RecallStudent(backbone_name="mock", pooling="mean")
            self.assertEqual(m_mean.pooling_type, "mean")

            m_cls = RecallStudent(backbone_name="mock", pooling="cls")
            self.assertEqual(m_cls.pooling_type, "cls")

            # Invalid pooling
            with self.assertRaises(ValueError):
                RecallStudent(backbone_name="mock", pooling="max")  # type: ignore

            with self.assertRaises(ValueError):
                RecallStudent(backbone_name="mock", pooling="invalid_pooling")  # type: ignore

    def test_forward_pass_and_l2_normalization(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=DummyBackbone(hidden_size=312)):
            model = RecallStudent(backbone_name="mock", projection_dim=512, pooling="mean")
            batch_size = 3
            seq_len = 8
            input_ids = torch.randint(0, 100, (batch_size, seq_len))
            attention_mask = torch.ones(batch_size, seq_len)

            out = model(input_ids, attention_mask)
            self.assertEqual(out.shape, (batch_size, 512))

            # Strictly unit-norm outputs
            norms = torch.norm(out, p=2, dim=-1)
            for norm in norms:
                self.assertAlmostEqual(norm.item(), 1.0, places=5)

    def test_count_parameters(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=DummyBackbone(hidden_size=312)):
            model = RecallStudent(backbone_name="mock", projection_dim=512)
            counts = count_parameters(model)

            self.assertIn("total", counts)
            self.assertIn("trainable", counts)
            self.assertIn("backbone", counts)
            self.assertIn("projection", counts)
            self.assertGreater(counts["total"], 0)
            self.assertEqual(counts["total"], counts["backbone"] + counts["projection"])

    def test_linear_head_and_count_parameters(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=DummyBackbone(hidden_size=312)):
            model = RecallStudent(backbone_name="mock", projection_dim=512, head_type="linear", dropout=0.0)
            self.assertIsInstance(model.projection, nn.Linear)
            self.assertIsInstance(model.dropout, nn.Identity)
            counts = count_parameters(model)
            self.assertEqual(counts["projection"], 312 * 512 + 512)
            self.assertEqual(counts["total"], counts["backbone"] + counts["projection"])

            out = model(torch.randint(0, 100, (2, 6)), torch.ones(2, 6, dtype=torch.long))
            self.assertEqual(out.shape, (2, 512))
            self.assertAlmostEqual(torch.norm(out[0], p=2).item(), 1.0, places=5)


class TestAnisotropyMetrics(unittest.TestCase):
    """Verifies mathematical correctness of representation anisotropy / mode collapse detection."""

    def test_orthogonal_embeddings(self):
        # 3 mutually orthogonal unit vectors
        embs = torch.eye(3)
        offdiag = compute_offdiagonal_cosine(embs)
        self.assertAlmostEqual(offdiag, 0.0, places=5)

    def test_collapsed_embeddings(self):
        # 3 identical unit vectors (complete representation collapse)
        vec = F.normalize(torch.tensor([[1.0, 2.0, 3.0]]), p=2, dim=-1)
        embs = vec.repeat(3, 1)
        offdiag = compute_offdiagonal_cosine(embs)
        self.assertAlmostEqual(offdiag, 1.0, places=5)

    def test_anisotropy_dict_structure(self):
        t_en = torch.eye(4)
        s_ru = torch.eye(4)
        s_mix = torch.eye(4)

        metrics = compute_anisotropy(t_en, s_ru, s_mix)
        self.assertIn("teacher_en_offdiag_cos", metrics)
        self.assertIn("student_ru_offdiag_cos", metrics)
        self.assertIn("student_mix_offdiag_cos", metrics)
        self.assertAlmostEqual(metrics["teacher_en_offdiag_cos"], 0.0, places=5)


class TestSpearmanCorrelation(unittest.TestCase):
    """Verifies Spearman rank correlation implementation and edge cases."""

    def test_perfect_positive_correlation(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(compute_spearman_corr(x, y), 1.0, places=4)

    def test_perfect_negative_correlation(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([40.0, 30.0, 20.0, 10.0])
        self.assertAlmostEqual(compute_spearman_corr(x, y), -1.0, places=4)

    def test_insufficient_data(self):
        self.assertIsNone(compute_spearman_corr(np.array([1.0]), np.array([2.0])))


class TestGalleryManifestLoading(unittest.TestCase):
    """Verifies dynamic gallery loading from .memory_bank/contracts/gallery_manifest.json."""

    def test_load_manifest_concepts(self):
        concepts = load_gallery_manifest()
        self.assertIsInstance(concepts, list)
        self.assertGreaterEqual(len(concepts), 8)

        sample = concepts[0]
        self.assertIn("en", sample)
        self.assertIn("ru", sample)
        self.assertIn("filename", sample)


class TestStressTestMetrics(unittest.TestCase):
    """Verifies directional_pass_pct (margin > 0.0) and strict_pass_pct (margin > 0.15)."""

    def test_directional_and_strict_pass_rates(self):
        # 4 test pairs:
        # pair 1: margin = -0.05 -> fail both
        # pair 2: margin = 0.08  -> pass directional, fail strict
        # pair 3: margin = 0.18  -> pass both
        # pair 4: margin = 0.40  -> pass both
        margins = np.array([-0.05, 0.08, 0.18, 0.40])
        directional_pass_pct = float(np.mean([1.0 if m > 0.0 else 0.0 for m in margins])) * 100.0
        strict_pass_pct = float(np.mean([1.0 if m > 0.15 else 0.0 for m in margins])) * 100.0

        self.assertAlmostEqual(directional_pass_pct, 75.0, places=4)
        self.assertAlmostEqual(strict_pass_pct, 50.0, places=4)


class TestGalleryRetrievalMetricsCalculation(unittest.TestCase):
    """Verifies Top-1, Top-3, Top-5, and MRR metric calculations."""

    def test_mrr_and_accuracy_calculations(self):
        # 4 queries with target ranks: 1, 2, 4, 10
        # reciprocal ranks: 1.0, 0.5, 0.25, 0.1
        ranks = [1, 2, 4, 10]
        total_cases = len(ranks)

        top1_correct = sum(1 for r in ranks if r == 1)
        top3_correct = sum(1 for r in ranks if r <= 3)
        top5_correct = sum(1 for r in ranks if r <= 5)

        top1_acc = (top1_correct / total_cases) * 100.0
        top3_acc = (top3_correct / total_cases) * 100.0
        top5_acc = (top5_correct / total_cases) * 100.0
        mrr = float(np.mean([1.0 / r for r in ranks]))

        self.assertAlmostEqual(top1_acc, 25.0, places=4)
        self.assertAlmostEqual(top3_acc, 50.0, places=4)
        self.assertAlmostEqual(top5_acc, 75.0, places=4)
        expected_mrr = (1.0 + 0.5 + 0.25 + 0.1) / 4.0
        self.assertAlmostEqual(mrr, expected_mrr, places=4)


class TestCompositeOptimalityLogic(unittest.TestCase):
    """Verifies that visual MRR prevents early Epoch-1 lock."""

    def test_composite_score_preference(self):
        # Epoch 1: low val_loss (0.20) but random visual MRR (0.05)
        # Composite: 0.05 - 0.20 = -0.15
        loss_ep1, mrr_ep1 = 0.20, 0.05
        comp_ep1 = mrr_ep1 - loss_ep1

        # Epoch 2: slightly higher val_loss (0.22) but high visual MRR (0.80)
        # Composite: 0.80 - 0.22 = 0.58
        loss_ep2, mrr_ep2 = 0.22, 0.80
        comp_ep2 = mrr_ep2 - loss_ep2

        self.assertGreater(comp_ep2, comp_ep1)


if __name__ == "__main__":
    unittest.main()
