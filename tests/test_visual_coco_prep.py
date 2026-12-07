#!/usr/bin/env python3
"""Offline unit tests for Task 027: Zero-Leakage Visual COCO preparation."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prepare_visual_coco as prep  # noqa: E402


def _make_jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    """Create valid JPEG image bytes in memory for synthetic parquet shards."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _write_synthetic_shard(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write a synthetic multilingual-coco parquet shard with struct image column."""
    table = pa.table(
        {
            "cocoid": pa.array([r["cocoid"] for r in rows], type=pa.int64()),
            "filename": pa.array([r.get("filename", "") for r in rows], type=pa.string()),
            "en": pa.array([r["en"] for r in rows], type=pa.list_(pa.string())),
            "ru": pa.array([r["ru"] for r in rows], type=pa.list_(pa.string())),
            "it": pa.array([r.get("it") for r in rows], type=pa.list_(pa.string())),
            "de": pa.array([r.get("de") for r in rows], type=pa.list_(pa.string())),
            "image": pa.array(
                [r["image"] for r in rows],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


class MockCLIPProcessor:
    """Deterministic lightweight mock for CLIPProcessor."""

    def __call__(self, images=None, text=None, return_tensors="pt", **kwargs):
        if images is not None:
            # Encode mean RGB channel values into tensor so each image yields a distinct vector
            vals = []
            for img in images:
                arr = np.asarray(img, dtype=np.float32).reshape(-1, 3)  # [H*W, 3]
                mean_rgb = torch.from_numpy(arr.mean(axis=0)) / 255.0 + 0.05
                vals.append(mean_rgb)
            return {"pixel_values": torch.stack(vals, dim=0)}
        if text is not None:
            # Encode deterministic hash signature of each string into input_ids
            ids = []
            for s in text:
                sig = [float(sum(ord(ch) * (k + 1) for k, ch in enumerate(s)) % 997 + 1), float(len(s) + 1)]
                ids.append(sig)
            return {"input_ids": torch.tensor(ids, dtype=torch.float32)}
        raise ValueError("Either images or text must be provided.")


class MockCLIPVisionModel:
    """Deterministic mock for CLIPVisionModelWithProjection returning 512-D embeddings."""

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return []

    def __call__(self, pixel_values: torch.Tensor, **kwargs):
        batch = pixel_values.shape[0]
        embeds = torch.zeros((batch, 512), dtype=torch.float32, device=pixel_values.device)
        embeds[:, :3] = pixel_values
        embeds[:, 3] = 1.0
        return SimpleNamespace(image_embeds=embeds)


class MockCLIPTextModel:
    """Deterministic mock for CLIPTextModelWithProjection returning 512-D embeddings."""

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return []

    def __call__(self, input_ids: torch.Tensor, **kwargs):
        batch = input_ids.shape[0]
        embeds = torch.zeros((batch, 512), dtype=torch.float32, device=input_ids.device)
        embeds[:, 0] = input_ids[:, 0] / 100.0
        embeds[:, 1] = input_ids[:, 1] / 10.0
        embeds[:, 2] = 1.0
        return SimpleNamespace(text_embeds=embeds)


def test_parse_xtd10_cocoids_and_validation(tmp_path: Path) -> None:
    names_file = tmp_path / "test_image_names.txt"
    names_file.write_text(
        "\n".join(
            [
                "COCO_val2014_000000391895.jpg",
                "val2014/COCO_val2014_000000000042.jpg",
                "000000581929.jpg",
                "",
                "COCO_val2014_000000391895.jpg",  # duplicate entry
            ]
        ),
        encoding="utf-8",
    )
    ids = prep.parse_xtd10_cocoids(str(names_file))
    assert ids == {391895, 42, 581929}

    with pytest.raises(FileNotFoundError):
        prep.parse_xtd10_cocoids(str(tmp_path / "missing.txt"))

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        prep.parse_xtd10_cocoids(str(empty_file))

    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("COCO_val2014_000000123.png\n", encoding="utf-8")
    with pytest.raises(ValueError):
        prep.parse_xtd10_cocoids(str(bad_file))


def test_caption_cleaning_and_yo_normalization() -> None:
    raw = ["  A   cat\n\t on  mat ", "", None, "   ", "Two   dogs", "3", "4", "5", "6"]
    cleaned = prep.clean_caption_list(raw, max_captions=5)
    assert cleaned == ["A cat on mat", "Two dogs", "3", "4", "5"]

    # Include composed 'ё'/'Ё' and NFD decomposed 'е\u0308'
    ru_raw = prep.clean_caption_list(["Чёрный   кот", "Ёжик е\u0308ст яблоко"])
    assert ru_raw == ["Чёрный кот", "Ёжик ёст яблоко"]
    ru_yo = [prep.normalize_yo(c) for c in ru_raw]
    assert ru_yo == ["Черный кот", "Ежик ест яблоко"]


def test_deterministic_split_reproducibility_and_disjointness() -> None:
    cocoids = [105, 12, 999, 42, 77, 300, 18, 250, 501, 600]
    train_a, val_a = prep.split_train_val_indices(cocoids, val_size=3, seed=42)
    # Permute input order and verify exact same cocoid partition!
    rev = list(reversed(cocoids))
    train_b, val_b = prep.split_train_val_indices(rev, val_size=3, seed=42)

    val_ids_a = {cocoids[i] for i in val_a}
    val_ids_b = {rev[i] for i in val_b}
    train_ids_a = {cocoids[i] for i in train_a}
    train_ids_b = {rev[i] for i in train_b}

    assert val_ids_a == val_ids_b
    assert train_ids_a == train_ids_b
    assert len(val_ids_a) == 3
    assert len(train_ids_a) == 7
    assert val_ids_a.isdisjoint(train_ids_a)

    # Different seed changes the split
    _, val_c = prep.split_train_val_indices(cocoids, val_size=3, seed=123)
    val_ids_c = {cocoids[i] for i in val_c}
    assert val_ids_c != val_ids_a

    # Clamping when val_size >= N (small limit-images / smoke subset)
    train_s, val_s = prep.split_train_val_indices(cocoids, val_size=2500, seed=42)
    assert len(val_s) >= 1 and len(train_s) >= 1
    assert len(val_s) + len(train_s) == len(cocoids)


def test_end_to_end_visual_coco_prep_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Create XTD-10 exclusion file with 2 test IDs
    xtd10_file = tmp_path / "test_image_names.txt"
    xtd10_file.write_text(
        "COCO_val2014_000000000100.jpg\nCOCO_val2014_000000000200.jpg\n",
        encoding="utf-8",
    )

    # 2. Build synthetic restval and train shards
    remote_shards_dir = tmp_path / "remote_hf"
    restval_shard = remote_shards_dir / "data" / "restval-00000-of-00001.parquet"
    train_shard = remote_shards_dir / "data" / "train-00000-of-00001.parquet"

    _write_synthetic_shard(
        restval_shard,
        [
            # Leak row -> MUST be excluded
            {
                "cocoid": 100,
                "filename": "COCO_val2014_000000000100.jpg",
                "en": ["leaked image"],
                "ru": ["утечка"],
                "it": ["fuga"],
                "de": ["Leck"],
                "image": {"bytes": _make_jpeg_bytes((255, 0, 0)), "path": None},
            },
            # Valid row with 3 EN captions, 2 RU with ё, empty IT/DE
            {
                "cocoid": 101,
                "filename": "COCO_val2014_000000000101.jpg",
                "en": ["red apple", "", "crimson apple", "apple on table"],
                "ru": ["красное яблоко", "чёрное яблоко на столе"],
                "it": None,
                "de": ["", " "],
                "image": {"bytes": _make_jpeg_bytes((200, 10, 10)), "path": None},
            },
            # Missing RU -> MUST be skipped
            {
                "cocoid": 102,
                "filename": "COCO_val2014_000000000102.jpg",
                "en": ["blue sky"],
                "ru": ["", "   "],
                "it": ["cielo blu"],
                "de": ["blauer Himmel"],
                "image": {"bytes": _make_jpeg_bytes((0, 0, 255)), "path": None},
            },
            # Valid row with 5 EN captions
            {
                "cocoid": 103,
                "filename": "COCO_val2014_000000000103.jpg",
                "en": ["green tree", "tall oak", "green forest", "park tree", "leafy tree", "extra sixth"],
                "ru": ["зелёное дерево"],
                "it": ["albero verde"],
                "de": ["grüner Baum"],
                "image": {"bytes": _make_jpeg_bytes((10, 200, 10)), "path": None},
            },
            # Corrupt image bytes -> MUST be skipped gracefully
            {
                "cocoid": 104,
                "filename": "COCO_val2014_000000000104.jpg",
                "en": ["corrupt image"],
                "ru": ["битая картинка"],
                "it": ["rotto"],
                "de": ["kaputt"],
                "image": {"bytes": b"not-a-valid-jpeg", "path": None},
            },
        ],
    )

    _write_synthetic_shard(
        train_shard,
        [
            # Second XTD-10 leak row -> MUST be excluded
            {
                "cocoid": 200,
                "filename": "COCO_val2014_000000000200.jpg",
                "en": ["another leak"],
                "ru": ["еще утечка"],
                "it": [],
                "de": [],
                "image": {"bytes": _make_jpeg_bytes((128, 128, 128)), "path": None},
            },
            # Duplicate cocoid 101 -> MUST be deduplicated
            {
                "cocoid": 101,
                "filename": "COCO_val2014_000000000101.jpg",
                "en": ["duplicate apple"],
                "ru": ["дубликат"],
                "it": [],
                "de": [],
                "image": {"bytes": _make_jpeg_bytes((200, 10, 10)), "path": None},
            },
            # Valid rows
            {
                "cocoid": 201,
                "filename": "COCO_train2014_000000000201.jpg",
                "en": ["yellow bus"],
                "ru": ["жёлтый автобус"],
                "it": ["autobus giallo"],
                "de": ["gelber Bus"],
                "image": {"bytes": _make_jpeg_bytes((240, 240, 20)), "path": None},
            },
            {
                "cocoid": 202,
                "filename": "COCO_train2014_000000000202.jpg",
                "en": ["white cat", "fluffy kitten"],
                "ru": ["белый кот", "пушистый котёнок"],
                "it": ["gatto bianco"],
                "de": ["weiße Katze"],
                "image": {"bytes": _make_jpeg_bytes((245, 245, 245)), "path": None},
            },
            {
                "cocoid": 203,
                "filename": "COCO_train2014_000000000203.jpg",
                "en": ["black dog", "dark puppy"],
                "ru": ["чёрная собака"],
                "it": ["cane nero"],
                "de": ["schwarzer Hund"],
                "image": {"bytes": _make_jpeg_bytes((20, 20, 20)), "path": None},
            },
            {
                "cocoid": 204,
                "filename": "COCO_train2014_000000000204.jpg",
                "en": ["orange sunset", "evening sky"],
                "ru": ["оранжевый закат"],
                "it": ["tramonto arancione"],
                "de": ["orangener Sonnenuntergang"],
                "image": {"bytes": _make_jpeg_bytes((250, 120, 20)), "path": None},
            },
        ],
    )

    # 3. Mock HfFileSystem and hf_hub_download
    class FakeHfFileSystem:
        def glob(self, pattern: str) -> List[str]:
            if "restval-" in pattern:
                return ["datasets/romrawinjp/multilingual-coco/data/restval-00000-of-00001.parquet"]
            if "train-" in pattern:
                return ["datasets/romrawinjp/multilingual-coco/data/train-00000-of-00001.parquet"]
            return []

    def fake_hf_hub_download(repo_id: str, filename: str, repo_type: str, local_dir: str, **kwargs) -> str:
        src_file = remote_shards_dir / filename
        dst_file = Path(local_dir) / filename
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_bytes(src_file.read_bytes())
        return str(dst_file)

    monkeypatch.setattr(prep, "HfFileSystem", FakeHfFileSystem)
    monkeypatch.setattr(prep, "hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr(
        prep,
        "load_clip_models",
        lambda model_name, device: (MockCLIPProcessor(), MockCLIPVisionModel(), MockCLIPTextModel()),
    )

    raw_shards_dir = tmp_path / "raw_cache"
    output_dir = tmp_path / "visual_coco_v2"

    summary = prep.prepare_visual_coco(
        xtd10_names_file=str(xtd10_file),
        raw_shards_dir=str(raw_shards_dir),
        output_dir=str(output_dir),
        val_size=2,
        seed=42,
        vision_batch_size=2,
        text_batch_size=3,
        device_pref="cpu",
    )

    # 11 raw rows total (5 restval + 6 train), 2 leaked (100, 200), 1 dup (101), 1 bad ru (102), 1 corrupt img (104)
    # => 6 unique valid kept images: {101, 103, 201, 202, 203, 204}
    assert summary.total_raw_images == 11
    assert summary.excluded_xtd10_overlap == 2
    assert summary.train_images == 4
    assert summary.val_images == 2
    assert summary.available_languages == ["en", "ru", "it", "de"]
    assert summary.img_emb_dtype == "float16"
    assert summary.teacher_emb_dtype == "float16"
    assert summary.embedding_dim == 512

    # Check manifest.json strict VisualPrepSummary schema round-trip
    manifest_data = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    reloaded_summary = prep.VisualPrepSummary(**manifest_data)
    assert reloaded_summary == summary

    # Verify both splits: shapes, dtypes, norms, masks, row alignment, zero leakage
    xtd10_ids = {100, 200}
    seen_split_cocoids: Dict[str, set] = {}
    mock_proc = MockCLIPProcessor()
    mock_text = MockCLIPTextModel()

    for split, expected_n in [("train", 4), ("val", 2)]:
        table = pq.read_table(output_dir / f"{split}_captions.parquet")
        rows = table.to_pylist()
        img_embs = torch.load(output_dir / f"{split}_img_embs.pt", weights_only=True)
        teacher_embs = torch.load(output_dir / f"{split}_teacher_en_embs.pt", weights_only=True)
        en_mask = torch.load(output_dir / f"{split}_en_mask.pt", weights_only=True)

        assert len(rows) == expected_n
        assert img_embs.shape == (expected_n, 512)
        assert img_embs.dtype == torch.float16
        assert teacher_embs.shape == (expected_n, 5, 512)
        assert teacher_embs.dtype == torch.float16
        assert en_mask.shape == (expected_n, 5)
        assert en_mask.dtype == torch.bool

        split_ids = {r["cocoid"] for r in rows}
        seen_split_cocoids[split] = split_ids
        assert split_ids.isdisjoint(xtd10_ids)

        # Verify L2 unit norms and 1-to-1 caption alignment
        img_norms = img_embs.float().norm(dim=-1)
        assert torch.allclose(img_norms, torch.ones_like(img_norms), atol=1e-2)

        for i, row in enumerate(rows):
            en_caps = row["en"]
            assert 1 <= len(en_caps) <= 5
            assert row["num_en"] == len(en_caps)
            assert int(en_mask[i].sum().item()) == len(en_caps)
            assert all("ё" not in c and "Ё" not in c for c in row["ru_yo_clean"])

            for slot in range(5):
                if slot < len(en_caps):
                    assert bool(en_mask[i, slot]) is True
                    # Recompute mock embedding for exact caption string to verify 1-to-1 row alignment
                    inp = mock_proc(text=[en_caps[slot]], return_tensors="pt")
                    raw_vec = mock_text(**inp).text_embeds[0]
                    expected_vec = (raw_vec / raw_vec.norm(p=2)).to(torch.float16)
                    assert torch.allclose(teacher_embs[i, slot], expected_vec, atol=1e-3)
                else:
                    assert bool(en_mask[i, slot]) is False
                    assert torch.all(teacher_embs[i, slot] == 0.0)

    assert seen_split_cocoids["train"].isdisjoint(seen_split_cocoids["val"])
    assert seen_split_cocoids["train"] | seen_split_cocoids["val"] == {101, 103, 201, 202, 203, 204}


def test_cli_max_shards_zero_limit_and_local_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xtd10_file = tmp_path / "test_image_names.txt"
    xtd10_file.write_text("COCO_val2014_000000000999.jpg\n", encoding="utf-8")

    local_dir = tmp_path / "local_shards"
    restval_shard = local_dir / "data" / "restval-00000-of-00002.parquet"
    train_shard = local_dir / "data" / "train-00000-of-00002.parquet"

    _write_synthetic_shard(
        restval_shard,
        [
            {
                "cocoid": i,
                "filename": f"{i}.jpg",
                "en": [f"caption {i}"],
                "ru": [f"подпись {i}"],
                "it": [],
                "de": [],
                "image": {"bytes": _make_jpeg_bytes((i * 20 % 255, 50, 100)), "path": None},
            }
            for i in range(1, 7)
        ],
    )
    # Train shard should NOT be read when --max-train-shards 0
    _write_synthetic_shard(
        train_shard,
        [
            {
                "cocoid": 500,
                "filename": "500.jpg",
                "en": ["should be skipped"],
                "ru": ["должно быть пропущено"],
                "it": [],
                "de": [],
                "image": {"bytes": _make_jpeg_bytes((1, 2, 3)), "path": None},
            }
        ],
    )

    monkeypatch.setattr(
        prep,
        "load_clip_models",
        lambda model_name, device: (MockCLIPProcessor(), MockCLIPVisionModel(), MockCLIPTextModel()),
    )

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_visual_coco.py",
            "--xtd10-names-file",
            str(xtd10_file),
            "--raw-shards-dir",
            str(local_dir),
            "--output-dir",
            str(out_dir),
            "--max-restval-shards",
            "1",
            "--max-train-shards",
            "0",
            "--limit-images",
            "4",
            "--val-size",
            "1",
            "--local-shards-only",
            "--device",
            "cpu",
        ],
    )

    exit_code = prep.main()
    assert exit_code == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_images"] + manifest["val_images"] == 4
    assert manifest["val_images"] == 1
    assert manifest["available_languages"] == ["en", "ru"]

    train_ids = {r["cocoid"] for r in pq.read_table(out_dir / "train_captions.parquet").to_pylist()}
    val_ids = {r["cocoid"] for r in pq.read_table(out_dir / "val_captions.parquet").to_pylist()}
    assert 500 not in train_ids and 500 not in val_ids


def test_smoke_test_cli_and_error_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reject source 'val' split because its Russian captions are empty
    with pytest.raises(ValueError, match="Unsupported split 'val'"):
        prep.discover_and_fetch_shards(
            repo_id=prep.DEFAULT_REPO_ID,
            splits=["val"],
            raw_shards_dir=str(tmp_path / "shards"),
            local_shards_only=True,
        )

    # Reject limit_images=0
    with pytest.raises(ValueError, match="limit_images"):
        prep.process_shards_incrementally(
            shard_paths=[],
            xtd10_ids={1},
            processor=MockCLIPProcessor(),
            vision_model=MockCLIPVisionModel(),
            text_model=MockCLIPTextModel(),
            device=torch.device("cpu"),
            limit_images=0,
        )

    # Verify --smoke-test mode end-to-end offline with mocked CLIP
    monkeypatch.setattr(
        prep,
        "load_clip_models",
        lambda model_name, device: (MockCLIPProcessor(), MockCLIPVisionModel(), MockCLIPTextModel()),
    )
    smoke_out = tmp_path / "smoke_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_visual_coco.py",
            "--smoke-test",
            "--output-dir",
            str(smoke_out),
            "--device",
            "cpu",
        ],
    )
    assert prep.main() == 0

    manifest = json.loads((smoke_out / "manifest.json").read_text(encoding="utf-8"))
    # 16 synthetic images: 2 excluded as XTD-10 (id 1, 2), 1 empty ru (id 3) => 13 kept (10 train, 3 val)
    assert manifest["total_raw_images"] == 16
    assert manifest["excluded_xtd10_overlap"] == 2
    assert manifest["train_images"] == 10
    assert manifest["val_images"] == 3
    assert manifest["available_languages"] == ["en", "ru", "it", "de"]
    assert not (smoke_out / "_smoke_raw").exists()

