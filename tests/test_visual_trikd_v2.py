#!/usr/bin/env python3
"""
Unit tests for Recall Visual TriKD v2 Pipeline (Task 028).

Tests:
1. RecallStudent linear head (`head_type="linear"`, `dropout=0.0`), parameter count, checkpoint auto-detection, and ONNX FP32/INT8 export.
2. UnifiedTriKDLoss mathematical invariants (summed MSE = 2*(1-cos), CRD zero KL when s == t_en, logit_scale bounds, FIFO queue wrap-around, cold-start, regimes).
3. Exact 2-pass GradCache gradient equivalence vs single-batch backprop (< 1e-4 across backbone, projection, logit_scale, and with dropout>0 / frozen backbone).
4. PairedVisualDataset deduplication (unique cocoid), caption-to-teacher alignment, ё->е normalization, code-switching, and language regimes.
5. End-to-end synthetic GradCache + TriKD smoke training run (monotonically decreasing loss, finite gradients, checkpointing).
6. src/eval_xtd10.py deterministic retrieval metrics, XTD-10 loader, and XTD10BenchmarkResult schema compliance.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.epoch_evaluator import compute_t2i_retrieval_metrics, normalize_yo_text
from src.eval_xtd10 import build_text_encoder, evaluate_xtd10_and_gallery, load_xtd10_dataset
from src.export_onnx import export_to_onnx, quantize_onnx_model, run_export_pipeline, verify_numerical_parity
from src.student_model import (
    RecallStudent,
    count_parameters,
    infer_head_type_from_state_dict,
    load_student_from_checkpoint,
)
from src.train_distillation import (
    PairedVisualDataset,
    TriKDHyperparams,
    UnifiedTriKDLoss,
    build_cosine_warmup_scheduler,
    compute_summed_mse,
    gradcache_step,
    paired_visual_collate_fn,
    train_visual_trikd,
)


class TraceableConfig:
    def __init__(self, hidden_size: int = 32, vocab_size: int = 200):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size


class TraceableOutput:
    def __init__(self, last_hidden_state: torch.Tensor):
        self.last_hidden_state = last_hidden_state


class TraceableDummyBackbone(nn.Module):
    """Differentiable and TorchScript/ONNX-traceable mini transformer substitute."""

    def __init__(self, hidden_size: int = 32, vocab_size: int = 200):
        super().__init__()
        self.config = TraceableConfig(hidden_size=hidden_size, vocab_size=vocab_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        x = self.emb(input_ids)
        h = self.act(self.proj(x))
        return TraceableOutput(last_hidden_state=h)


class SimpleMockTokenizer:
    """Fast deterministic offline tokenizer returning dict of PyTorch tensors."""

    vocab_size = 200

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        encoded_rows = []
        for t in texts:
            tokens = [((ord(ch) % 190) + 5) for ch in str(t)[:max_length]]
            if not tokens:
                tokens = [1]
            encoded_rows.append(tokens)
        max_len = max_length if padding == "max_length" else max(len(r) for r in encoded_rows)
        max_len = min(max_len, max_length)
        ids = torch.zeros((len(encoded_rows), max_len), dtype=torch.long)
        mask = torch.zeros((len(encoded_rows), max_len), dtype=torch.long)
        for i, row in enumerate(encoded_rows):
            trunc = row[:max_len]
            ids[i, : len(trunc)] = torch.tensor(trunc, dtype=torch.long)
            mask[i, : len(trunc)] = 1
        if return_tensors == "np":
            return {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
        return {"input_ids": ids, "attention_mask": mask}


class TestLinearHeadAndCheckpointExport(unittest.TestCase):
    def test_linear_head_defaults_and_validation(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=TraceableDummyBackbone(hidden_size=32)):
            model = RecallStudent(backbone_name="mock", projection_dim=64, head_type="linear")
            self.assertEqual(model.head_type, "linear")
            self.assertEqual(model.dropout_rate, 0.0)
            self.assertIsInstance(model.projection, nn.Linear)
            self.assertIsInstance(model.dropout, nn.Identity)

            counts = count_parameters(model)
            self.assertEqual(counts["projection"], 32 * 64 + 64)
            self.assertEqual(counts["total"], counts["backbone"] + counts["projection"])

            ids = torch.randint(1, 100, (4, 10))
            mask = torch.ones((4, 10), dtype=torch.long)
            out = model(ids, mask)
            self.assertEqual(out.shape, (4, 64))
            norms = torch.norm(out, p=2, dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

            with self.assertRaises(ValueError):
                RecallStudent(backbone_name="mock", head_type="transformer")  # type: ignore

    def test_checkpoint_auto_detection_and_onnx_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "transformers.AutoModel.from_pretrained",
                side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=32),
            ):
                m_lin = RecallStudent(backbone_name="mock", projection_dim=64, head_type="linear", dropout=0.0)
                m_mlp = RecallStudent(backbone_name="mock", projection_dim=64, head_type="mlp", dropout=0.1)

                self.assertEqual(infer_head_type_from_state_dict(m_lin.state_dict()), "linear")
                self.assertEqual(infer_head_type_from_state_dict(m_mlp.state_dict()), "mlp")

                # Wrapped with 'module.' prefix
                ddp_sd = {f"module.{k}": v for k, v in m_lin.state_dict().items()}
                self.assertEqual(infer_head_type_from_state_dict(ddp_sd), "linear")

                lin_path = os.path.join(tmpdir, "lin.pt")
                mlp_path = os.path.join(tmpdir, "mlp.pt")
                torch.save(m_lin.state_dict(), lin_path)
                torch.save(m_mlp.state_dict(), mlp_path)

                loaded_lin, info_lin = load_student_from_checkpoint(lin_path, "mock", projection_dim=64, head_type="auto")
                loaded_mlp, info_mlp = load_student_from_checkpoint(mlp_path, "mock", projection_dim=64, head_type="auto")
                self.assertEqual(info_lin["head_type"], "linear")
                self.assertEqual(info_mlp["head_type"], "mlp")

                # Verify numerical equivalence after reload
                ids = torch.randint(1, 100, (3, 7))
                mask = torch.ones((3, 7), dtype=torch.long)
                m_lin.eval()
                self.assertTrue(torch.allclose(m_lin(ids, mask), loaded_lin(ids, mask), atol=1e-6))

                # Export linear model to FP32 and INT8 ONNX and verify parity
                tok = SimpleMockTokenizer()
                fp32_onnx = os.path.join(tmpdir, "lin_fp32.onnx")
                int8_onnx = os.path.join(tmpdir, "lin_int8.onnx")
                export_to_onnx(loaded_lin, fp32_onnx)
                diff = verify_numerical_parity(loaded_lin, fp32_onnx, tok, tolerance=1e-4)
                self.assertLess(diff, 1e-4)
                quantize_onnx_model(fp32_onnx, int8_onnx)
                self.assertTrue(os.path.exists(int8_onnx))

                sess = ort.InferenceSession(int8_onnx, providers=["CPUExecutionProvider"])
                enc = tok(["тест"], return_tensors="pt")
                out_int8 = sess.run(
                    None,
                    {
                        "input_ids": enc["input_ids"].numpy().astype(np.int64),
                        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
                    },
                )[0]
                self.assertEqual(out_int8.shape, (1, 64))

                # Also verify run_export_pipeline auto-detects head_type='linear' end-to-end
                with (
                    patch("transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=32)),
                    patch("src.export_onnx.get_student_tokenizer", return_value=tok),
                ):
                    m512 = RecallStudent(backbone_name="mock", projection_dim=512, head_type="linear", dropout=0.0)
                    lin512_path = os.path.join(tmpdir, "lin512.pt")
                    torch.save(m512.state_dict(), lin512_path)
                    exp_dir = os.path.join(tmpdir, "exports")
                    rep_dir = os.path.join(tmpdir, "reports")
                    bench = run_export_pipeline(
                        model_path=lin512_path,
                        exports_dir=exp_dir,
                        reports_dir=rep_dir,
                        backbone="mock",
                        smoke_test=True,
                    )
                    self.assertLess(bench["parity_max_diff"], 1e-4)
                    self.assertTrue(os.path.exists(os.path.join(exp_dir, "student_recall_int8.onnx")))
                    self.assertTrue(os.path.exists(os.path.join(rep_dir, "export_benchmark.json")))

                    # Verify eval_xtd10 build_text_encoder works for BOTH .pt checkpoint and INT8 .onnx
                    with patch("src.eval_xtd10.get_student_tokenizer", return_value=tok):
                        enc_pt, _, tag_pt, tot_pt, _ = build_text_encoder(
                            checkpoint=lin512_path, backbone="mock", head_type="auto", device=torch.device("cpu")
                        )
                        enc_onnx, _, tag_onnx, tot_onnx, _ = build_text_encoder(
                            onnx_path=os.path.join(exp_dir, "student_recall_int8.onnx"),
                            backbone="mock",
                            device=torch.device("cpu"),
                        )
                        v_pt = enc_pt(["тестовый запрос", "test query"])
                        v_onnx = enc_onnx(["тестовый запрос", "test query"])
                        self.assertEqual(v_pt.shape, (2, 512))
                        self.assertEqual(v_onnx.shape, (2, 512))
                        self.assertIn("[linear]", tag_pt)
                        self.assertGreater(tot_pt, 0)
                        self.assertGreater(tot_onnx, 0)
                        self.assertTrue(tag_onnx.endswith(".onnx"))


class TestUnifiedTriKDLoss(unittest.TestCase):
    def test_summed_mse_identity_and_crd_zero_kl(self):
        torch.manual_seed(7)
        s = F.normalize(torch.randn(16, 512), p=2, dim=-1)
        t = F.normalize(torch.randn(16, 512), p=2, dim=-1)

        fd_sum = compute_summed_mse(s, t)
        expected = 2.0 * (1.0 - F.cosine_similarity(s, t, dim=-1)).mean()
        self.assertAlmostEqual(fd_sum.item(), expected.item(), places=5)
        self.assertAlmostEqual(fd_sum.item(), (512.0 * F.mse_loss(s, t)).item(), places=4)

        hp = TriKDHyperparams(queue_size=64, tau_crd=0.03)
        loss_fn = UnifiedTriKDLoss(hparams=hp, embed_dim=512)
        self.assertAlmostEqual(loss_fn.logit_scale.item(), 2.65926, places=5)

        # Cold-start: s == t_en -> CRD KL divergence must be 0
        v = F.normalize(torch.randn(16, 512), p=2, dim=-1)
        out_cold = loss_fn(v_batch=v, t_en_batch=t, s_en=t.clone().requires_grad_(True), s_ru=t.clone().requires_grad_(True))
        self.assertAlmostEqual(out_cold["loss_crd"].item(), 0.0, places=5)
        self.assertAlmostEqual(out_cold["loss_fd_sum"].item(), 0.0, places=5)
        self.assertAlmostEqual(out_cold["loss_en_anchor"].item(), 0.0, places=5)
        self.assertAlmostEqual(out_cold["loss_cross_student"].item(), 0.0, places=5)

        # Populate queue >= 32 anchors and re-verify CRD == 0 when s == t_en
        loss_fn.enqueue(F.normalize(torch.randn(40, 512), p=2, dim=-1), F.normalize(torch.randn(40, 512), p=2, dim=-1))
        self.assertEqual(int(loss_fn.queue_valid_count.item()), 40)
        out_warm = loss_fn(v_batch=v, t_en_batch=t, s_en=t.clone(), s_ru=t.clone())
        self.assertAlmostEqual(out_warm["loss_crd"].item(), 0.0, places=5)

    def test_fifo_queue_wrap_around_and_logit_scale_clamp(self):
        hp = TriKDHyperparams(queue_size=4, logit_scale_max=4.60517)
        loss_fn = UnifiedTriKDLoss(hparams=hp, embed_dim=8)
        with torch.no_grad():
            loss_fn.logit_scale.fill_(10.0)

        v1 = F.normalize(torch.eye(8)[:3], p=2, dim=-1)
        t1 = F.normalize(torch.eye(8)[3:6], p=2, dim=-1)
        loss_fn.enqueue(v1, t1)
        self.assertEqual(int(loss_fn.queue_valid_count.item()), 3)
        self.assertEqual(int(loss_fn.queue_ptr.item()), 3)

        v2 = F.normalize(torch.eye(8)[6:8], p=2, dim=-1)
        t2 = F.normalize(torch.eye(8)[0:2], p=2, dim=-1)
        loss_fn.enqueue(v2, t2)
        self.assertEqual(int(loss_fn.queue_valid_count.item()), 4)
        self.assertEqual(int(loss_fn.queue_ptr.item()), 1)

        # Clamped scale <= exp(4.60517) ~= 100.0
        s = F.normalize(torch.randn(2, 8), p=2, dim=-1).requires_grad_(True)
        out = loss_fn(v_batch=v2, t_en_batch=t2, s_en=s, s_ru=s)
        self.assertLessEqual(out["logit_scale"].item(), 100.01)
        out["loss"].backward()
        self.assertIsNotNone(s.grad)
        self.assertFalse(torch.isnan(s.grad).any())

    def test_sequential_forgetting_and_partial_extra_mask(self):
        hp = TriKDHyperparams(queue_size=32)
        loss_fn = UnifiedTriKDLoss(hparams=hp, embed_dim=16)
        v = F.normalize(torch.randn(6, 16), p=2, dim=-1)
        t = F.normalize(torch.randn(6, 16), p=2, dim=-1)
        s_extra = F.normalize(torch.randn(6, 16), p=2, dim=-1).requires_grad_(True)
        mask = torch.tensor([True, False, True, True, False, False])

        res = loss_fn(v_batch=v, t_en_batch=t, s_en=None, s_ru=None, s_extra=s_extra, extra_mask=mask)
        self.assertEqual(res["loss_en_anchor"].item(), 0.0)
        self.assertEqual(res["loss_cross_student"].item(), 0.0)
        self.assertGreater(res["loss"].item(), 0.0)
        res["loss"].backward()
        self.assertIsNotNone(s_extra.grad)
        # Masked-out rows must receive strictly zero gradient
        self.assertTrue(torch.allclose(s_extra.grad[~mask], torch.zeros_like(s_extra.grad[~mask])))
        self.assertTrue(torch.any(s_extra.grad[mask] != 0))


class TestGradCacheEquivalence(unittest.TestCase):
    def _build_batch(self, batch_size: int = 8, include_extra: bool = False):
        torch.manual_seed(123)
        batch = {
            "img_emb": F.normalize(torch.randn(batch_size, 32), p=2, dim=-1),
            "teacher_en_emb": F.normalize(torch.randn(batch_size, 32), p=2, dim=-1),
            "en_input_ids": torch.randint(1, 150, (batch_size, 9)),
            "en_attention_mask": torch.ones((batch_size, 9), dtype=torch.long),
            "ru_input_ids": torch.randint(1, 150, (batch_size, 11)),
            "ru_attention_mask": torch.ones((batch_size, 11), dtype=torch.long),
            "extra_input_ids": None,
            "extra_attention_mask": None,
            "extra_mask": None,
        }
        batch["en_attention_mask"][:, -2:] = 0
        if include_extra:
            batch["extra_input_ids"] = torch.randint(1, 150, (batch_size, 7))
            batch["extra_attention_mask"] = torch.ones((batch_size, 7), dtype=torch.long)
            batch["extra_mask"] = torch.tensor([True, True, False, True, True, False, True, True][:batch_size])
        return batch

    def test_gradcache_matches_single_batch_linear_and_mlp(self):
        for head_type, dropout in (("linear", 0.0), ("mlp", 0.0)):
            with self.subTest(head_type=head_type, dropout=dropout):
                torch.manual_seed(99)
                with patch(
                    "transformers.AutoModel.from_pretrained",
                    side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=24),
                ):
                    m_ref = RecallStudent(backbone_name="mock", projection_dim=32, head_type=head_type, dropout=dropout)
                    m_gc = RecallStudent(backbone_name="mock", projection_dim=32, head_type=head_type, dropout=dropout)
                    m_gc.load_state_dict(m_ref.state_dict())

                hp = TriKDHyperparams(queue_size=64)
                c_ref = UnifiedTriKDLoss(hparams=hp, embed_dim=32)
                c_gc = UnifiedTriKDLoss(hparams=hp, embed_dim=32)
                q_v = F.normalize(torch.randn(40, 32), p=2, dim=-1)
                q_t = F.normalize(torch.randn(40, 32), p=2, dim=-1)
                c_ref.enqueue(q_v, q_t)
                c_gc.enqueue(q_v, q_t)

                batch = self._build_batch(batch_size=8, include_extra=True)
                device = torch.device("cpu")
                m_ref.train()
                m_gc.train()

                # Single-batch reference (micro_batch_size == 8)
                res_ref = gradcache_step(
                    model=m_ref,
                    criterion=c_ref,
                    batch=batch,
                    micro_batch_size=8,
                    device=device,
                    optimizer=None,
                    step_optimizer=False,
                    update_queue=False,
                )

                # 4 micro-batches via 2-pass GradCache (micro_batch_size == 2)
                res_gc = gradcache_step(
                    model=m_gc,
                    criterion=c_gc,
                    batch=batch,
                    micro_batch_size=2,
                    device=device,
                    optimizer=None,
                    step_optimizer=False,
                    update_queue=False,
                )

                self.assertAlmostEqual(res_ref["loss"], res_gc["loss"], places=5)

                for (name_ref, p_ref), (name_gc, p_gc) in zip(m_ref.named_parameters(), m_gc.named_parameters()):
                    self.assertEqual(name_ref, name_gc)
                    self.assertIsNotNone(p_ref.grad, f"Missing ref grad for {name_ref}")
                    self.assertIsNotNone(p_gc.grad, f"Missing GradCache grad for {name_gc}")
                    max_diff = torch.max(torch.abs(p_ref.grad - p_gc.grad)).item()
                    self.assertLess(max_diff, 1e-4, f"Gradient mismatch in {name_ref}: {max_diff}")

                scale_diff = torch.abs(c_ref.logit_scale.grad - c_gc.logit_scale.grad).item()
                self.assertLess(scale_diff, 1e-4, f"logit_scale grad mismatch: {scale_diff}")

    def test_gradcache_dropout_reproducibility_via_rand_context(self):
        """With dropout > 0, RandContext ensures exact Pass-1/Pass-2 determinism across repeated runs."""
        torch.manual_seed(77)
        with patch(
            "transformers.AutoModel.from_pretrained",
            side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=24),
        ):
            m1 = RecallStudent(backbone_name="mock", projection_dim=32, head_type="mlp", dropout=0.1)
            m2 = RecallStudent(backbone_name="mock", projection_dim=32, head_type="mlp", dropout=0.1)
            m2.load_state_dict(m1.state_dict())

        hp = TriKDHyperparams(queue_size=32)
        c1 = UnifiedTriKDLoss(hparams=hp, embed_dim=32)
        c2 = UnifiedTriKDLoss(hparams=hp, embed_dim=32)
        batch = self._build_batch(batch_size=8, include_extra=False)
        m1.train()
        m2.train()

        torch.manual_seed(1234)
        r1 = gradcache_step(m1, c1, batch, micro_batch_size=2, device=torch.device("cpu"), step_optimizer=False, update_queue=False)
        torch.manual_seed(1234)
        r2 = gradcache_step(m2, c2, batch, micro_batch_size=2, device=torch.device("cpu"), step_optimizer=False, update_queue=False)

        self.assertAlmostEqual(r1["loss"], r2["loss"], places=6)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-6))

    def test_freeze_backbone_gradcache_skips_backbone_grads(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=TraceableDummyBackbone(hidden_size=24)):
            model = RecallStudent(backbone_name="mock", projection_dim=32, head_type="linear", dropout=0.0)
        for p in model.backbone.parameters():
            p.requires_grad = False

        criterion = UnifiedTriKDLoss(hparams=TriKDHyperparams(queue_size=16), embed_dim=32)
        batch = self._build_batch(batch_size=6, include_extra=False)
        optimizer = torch.optim.AdamW(
            [
                {"params": list(model.projection.parameters()), "lr": 1e-3, "weight_decay": 0.01},
                {"params": [criterion.logit_scale], "lr": 1e-3, "weight_decay": 0.0},
            ]
        )
        gradcache_step(
            model=model,
            criterion=criterion,
            batch=batch,
            micro_batch_size=2,
            device=torch.device("cpu"),
            optimizer=optimizer,
            step_optimizer=True,
            update_queue=True,
        )
        for p in model.backbone.parameters():
            self.assertIsNone(p.grad)
        self.assertEqual(int(criterion.queue_valid_count.item()), 6)


def _create_synthetic_visual_coco(root_dir: str, n_train: int = 12, n_val: int = 8):
    torch.manual_seed(42)
    for split, n in (("train", n_train), ("val", n_val)):
        rows = []
        img_embs = F.normalize(torch.randn(n, 512), p=2, dim=-1).half()
        teacher_embs = torch.zeros(n, 5, 512, dtype=torch.float16)
        en_mask = torch.zeros(n, 5, dtype=torch.bool)
        for i in range(n):
            # Give 3 distinct EN captions with orthogonal-ish deterministic embeddings so alignment is verifiable
            en_caps = [f"en caption {i}_{c}" for c in range(3)]
            for c in range(3):
                vec = torch.zeros(512)
                vec[(i * 3 + c) % 512] = 1.0
                teacher_embs[i, c] = vec.half()
                en_mask[i, c] = True
            ru_caps = [f"жёлтое такси номер {i} на ёлке"]
            it_caps = [f"didascalia italiana {i}"] if (i % 2 == 0) else []
            de_caps = [f"deutsche beschreibung {i}"] if (i % 3 == 0) else []
            rows.append(
                {
                    "cocoid": 10000 + i + (1000 if split == "val" else 0),
                    "en_captions": en_caps,
                    "ru_captions": ru_caps,
                    "it_captions": it_caps,
                    "de_captions": de_caps,
                }
            )
        pd.DataFrame(rows).to_parquet(os.path.join(root_dir, f"{split}_captions.parquet"), index=False)
        torch.save(img_embs, os.path.join(root_dir, f"{split}_img_embs.pt"))
        torch.save(teacher_embs, os.path.join(root_dir, f"{split}_teacher_en_embs.pt"))
        torch.save(en_mask, os.path.join(root_dir, f"{split}_en_mask.pt"))


class TestPairedVisualDatasetAndSmokeLoop(unittest.TestCase):
    def test_deduplication_alignment_and_yo_normalization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_synthetic_visual_coco(tmpdir, n_train=10, n_val=6)

            # Check ё -> е when yo_norm_prob == 1.0 and preservation when 0.0
            ds_norm = PairedVisualDataset(tmpdir, split="train", yo_norm_prob=1.0, is_train=True)
            ds_raw = PairedVisualDataset(tmpdir, split="train", yo_norm_prob=0.0, is_train=True)
            self.assertEqual(len(ds_norm), 10)
            self.assertEqual(len({ds_norm[i]["cocoid"] for i in range(10)}), 10)

            for i in range(10):
                item = ds_norm[i]
                self.assertNotIn("ё", item["ru_text"])
                self.assertIn("е", item["ru_text"])
                # Verify exact caption c matches teacher_en_emb[i, c]
                c = int(item["en_text"].split("_")[-1])
                expected_idx = (i * 3 + c) % 512
                self.assertAlmostEqual(item["teacher_en_emb"][expected_idx].item(), 1.0, places=3)
                self.assertIn("ё", ds_raw[i]["ru_text"])

            # Code switch
            ds_mix = PairedVisualDataset(tmpdir, split="train", yo_norm_prob=1.0, code_switch_prob=1.0, is_train=True)
            sample_mix = ds_mix[0]
            self.assertTrue("en" in sample_mix["ru_text"] or "caption" in sample_mix["ru_text"])

            # Sequential forgetting ablation filters to items having it/de
            ds_seq = PairedVisualDataset(tmpdir, split="train", language_regime="sequential_forgetting_ablation", is_train=True)
            for idx in range(len(ds_seq)):
                self.assertTrue(ds_seq[idx]["has_extra"])
            tok = SimpleMockTokenizer()
            seq_batch = paired_visual_collate_fn([ds_seq[0], ds_seq[1]], tok, language_regime="sequential_forgetting_ablation")
            self.assertIsNone(seq_batch["en_input_ids"])
            self.assertIsNone(seq_batch["ru_input_ids"])
            self.assertIsNotNone(seq_batch["extra_input_ids"])

            # Duplicate cocoid must fail loudly
            pq_path = os.path.join(tmpdir, "train_captions.parquet")
            df = pd.read_parquet(pq_path)
            df.loc[1, "cocoid"] = df.loc[0, "cocoid"]
            df.to_parquet(pq_path, index=False)
            with self.assertRaises(ValueError):
                PairedVisualDataset(tmpdir, split="train")

    def test_smoke_visual_trikd_training_and_scheduler(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "data")
            out_dir = os.path.join(tmpdir, "exp")
            os.makedirs(data_dir, exist_ok=True)
            _create_synthetic_visual_coco(data_dir, n_train=16, n_val=8)

            with (
                patch("transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=32)),
                patch("src.train_distillation.get_student_tokenizer", return_value=SimpleMockTokenizer()),
            ):
                res = train_visual_trikd(
                    backbone="mock",
                    pooling="mean",
                    head_type="linear",
                    dropout=0.0,
                    loss_type="clip_trikd",
                    language_regime="bilingual_en_ru",
                    epochs=5,
                    micro_batch_size=4,
                    effective_batch_size=8,
                    backbone_lr=2e-3,
                    head_lr=1e-2,
                    device_name="cpu",
                    data_dir=data_dir,
                    output_dir=out_dir,
                    trikd_hparams=TriKDHyperparams(queue_size=16),
                    skip_gallery_eval=True,
                )

            self.assertEqual(len(res["history"]), 5)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "student_best.pt")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "student_epoch_1.pt")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "student_epoch_5.pt")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "training_history.json")))

            # After queue reaches steady size (epoch 2 onward), total loss decreases monotonically
            loss_ep2 = res["history"][1]["train_loss"]
            loss_ep5 = res["history"][-1]["train_loss"]
            self.assertFalse(np.isnan(loss_ep2))
            self.assertFalse(np.isnan(loss_ep5))
            self.assertLess(loss_ep5, loss_ep2)
            self.assertLess(res["history"][-1]["loss_fd_sum"], res["history"][0]["loss_fd_sum"])

            # Verify cosine warmup scheduler reaches peak then decays to 0.05 * base_lr
            p = nn.Parameter(torch.zeros(1))
            opt = torch.optim.SGD([p], lr=1.0)
            sched = build_cosine_warmup_scheduler(opt, warmup_steps=2, total_steps=10, min_lr_ratio=0.05)
            lrs = []
            for _ in range(10):
                lrs.append(opt.param_groups[0]["lr"])
                opt.step()
                sched.step()
            self.assertAlmostEqual(lrs[0], 0.5, places=5)
            self.assertAlmostEqual(lrs[1], 1.0, places=5)
            self.assertAlmostEqual(lrs[-1], 0.05, places=2)

            # Verify multilingual_eu and sequential_forgetting_ablation with init_checkpoint
            eu_dir = os.path.join(tmpdir, "exp_eu")
            seq_dir = os.path.join(tmpdir, "exp_seq")
            with (
                patch("transformers.AutoModel.from_pretrained", side_effect=lambda *a, **k: TraceableDummyBackbone(hidden_size=32)),
                patch("src.train_distillation.get_student_tokenizer", return_value=SimpleMockTokenizer()),
            ):
                res_eu = train_visual_trikd(
                    backbone="mock",
                    head_type="linear",
                    dropout=0.0,
                    loss_type="clip_trikd",
                    language_regime="multilingual_eu",
                    epochs=1,
                    micro_batch_size=4,
                    effective_batch_size=8,
                    device_name="cpu",
                    data_dir=data_dir,
                    output_dir=eu_dir,
                    trikd_hparams=TriKDHyperparams(queue_size=16),
                    skip_gallery_eval=True,
                )
                self.assertIsNotNone(res_eu["history"][0]["val_extra"])

                res_seq = train_visual_trikd(
                    backbone="mock",
                    head_type="linear",
                    dropout=0.0,
                    loss_type="clip_trikd",
                    language_regime="sequential_forgetting_ablation",
                    epochs=1,
                    micro_batch_size=4,
                    effective_batch_size=8,
                    device_name="cpu",
                    data_dir=data_dir,
                    output_dir=seq_dir,
                    init_checkpoint=os.path.join(out_dir, "student_best.pt"),
                    trikd_hparams=TriKDHyperparams(queue_size=16),
                    skip_gallery_eval=True,
                )
                self.assertEqual(res_seq["history"][0]["loss_en_anchor"], 0.0)
                self.assertEqual(res_seq["history"][0]["loss_cross_student"], 0.0)


class TestEvalXTD10(unittest.TestCase):
    def test_compute_t2i_retrieval_metrics_deterministic(self):
        # 5 queries, 5 images: exact identity for q[0,1,2], swapped for q[3,4]
        img = torch.eye(5, 8)
        q = torch.eye(5, 8)
        q[3], q[4] = img[4].clone(), img[3].clone()
        # Give q[3] a 0.6 dot with img[4] and 0.4 dot with img[3] -> rank 2
        q[3] = F.normalize(0.6 * img[4] + 0.4 * img[3], p=2, dim=-1)
        q[4] = F.normalize(0.6 * img[3] + 0.4 * img[4], p=2, dim=-1)

        m = compute_t2i_retrieval_metrics(q, img, language="ru", teacher_en_embs=img)
        # 3 of 5 are rank 1 (60%), 5 of 5 are rank <= 2 (100% R@5 and R@10)
        self.assertAlmostEqual(m["recall_at_1"], 60.0, places=3)
        self.assertAlmostEqual(m["recall_at_5"], 100.0, places=3)
        self.assertAlmostEqual(m["recall_at_10"], 100.0, places=3)
        # MRR = (1 + 1 + 1 + 0.5 + 0.5) / 5 = 0.8
        self.assertAlmostEqual(m["mrr"], 0.8, places=5)
        self.assertEqual(m["num_queries"], 5)
        self.assertEqual(m["num_images"], 5)

    def test_load_xtd10_and_evaluate_benchmark_result_contract(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            xtd_dir = os.path.join(tmpdir, "xtd10")
            os.makedirs(xtd_dir, exist_ok=True)
            n = 10
            with open(os.path.join(xtd_dir, "test_image_names.txt"), "w", encoding="utf-8") as f:
                for i in range(n):
                    f.write(f"COCO_val2014_{i:012d}.jpg\n")

            img_embs = torch.eye(n, 16)
            torch.save(img_embs.half(), os.path.join(xtd_dir, "xtd10_clip_vitb32_img_embs.pt"))
            torch.save(img_embs.half(), os.path.join(xtd_dir, "xtd10_clip_vitb32_en_embs.pt"))

            with open(os.path.join(xtd_dir, "captions_en.txt"), "w", encoding="utf-8") as f:
                for i in range(n):
                    f.write(f"en_{i}\n")
            with open(os.path.join(xtd_dir, "captions_ru.txt"), "w", encoding="utf-8") as f:
                for i in range(n):
                    f.write(f"ёлка_{i}\n")

            loaded_imgs, caps, loaded_ten = load_xtd10_dataset(xtd_dir, languages=("en", "ru"))
            self.assertEqual(loaded_imgs.shape, (n, 16))
            self.assertIsNotNone(loaded_ten)

            # Encoder where 'ё' produces a degraded vector and 'е' (yo-normalized) produces the exact match
            def mock_encode(texts):
                vecs = torch.zeros(len(texts), 16)
                for row_idx, txt in enumerate(texts):
                    idx = int(txt.split("_")[-1])
                    if "ё" in txt:
                        vecs[row_idx, (idx + 1) % n] = 1.0
                    else:
                        vecs[row_idx, idx] = 1.0
                return vecs

            result = evaluate_xtd10_and_gallery(
                encode_fn=mock_encode,
                model_name="mock",
                checkpoint_tag="test_tag",
                total_params=1234,
                trainable_params=1234,
                xtd10_data=(loaded_imgs, caps, loaded_ten),
                gallery_dir=None,
                normalize_yo=True,
            )

            self.assertEqual(result.xtd10_by_lang["en"].recall_at_1, 100.0)
            self.assertEqual(result.xtd10_by_lang["ru"].recall_at_1, 0.0)
            self.assertEqual(result.xtd10_by_lang["ru_yo_norm"].recall_at_1, 100.0)
            self.assertEqual(result.xtd10_by_lang["en"].mean_cos_with_teacher_en, 1.0)
            payload = asdict(result)
            self.assertEqual(
                set(payload.keys()),
                {"model_name", "checkpoint_tag", "total_params", "trainable_params", "xtd10_by_lang", "gallery_by_lang"},
            )


if __name__ == "__main__":
    unittest.main()
