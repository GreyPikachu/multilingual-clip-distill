#!/usr/bin/env python3
"""
Unit tests for gallery manifest loading, concept URL resolution,
image validation, and legacy cartoon PNG cleanup.

All network calls are strictly mocked for isolated, deterministic execution.
"""

import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from PIL import Image, ImageDraw

from tests.download_real_gallery import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MIN_BYTES,
    FALLBACK_URLS,
    clean_legacy_pngs,
    download_benchmark_gallery,
    download_image,
    load_manifest,
    resolve_concept_url,
    validate_image_file,
)


def create_test_jpeg_bytes(min_bytes: int = 15000) -> bytes:
    """Generates valid JPEG bytes exceeding min_bytes."""
    img = Image.new("RGB", (640, 480))
    draw = ImageDraw.Draw(img)
    for i in range(80):
        draw.rectangle(
            [i * 7, i * 5, i * 7 + 40, i * 5 + 40],
            fill=((i * 13) % 256, (i * 29) % 256, (i * 47) % 256),
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    data = buf.getvalue()
    if len(data) < min_bytes:
        # Increase dimensions if needed
        img_large = Image.new("RGB", (1024, 768))
        draw_l = ImageDraw.Draw(img_large)
        for i in range(150):
            draw_l.rectangle(
                [i * 6, i * 4, i * 6 + 50, i * 4 + 50],
                fill=((i * 23) % 256, (i * 37) % 256, (i * 59) % 256),
            )
        buf_l = io.BytesIO()
        img_large.save(buf_l, format="JPEG", quality=95)
        data = buf_l.getvalue()
    return data


def create_tiny_jpeg_bytes() -> bytes:
    """Generates a tiny valid JPEG image (under 10 KB)."""
    img = Image.new("RGB", (32, 32), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=50)
    return buf.getvalue()


class MockHTTPResponse:
    """Context manager mock for urllib.request.urlopen."""

    def __init__(self, data: bytes, status: int = 200):
        self.data = data
        self.status = status

    def read(self) -> bytes:
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class TestGalleryManifestContract(unittest.TestCase):
    """Verifies compliance with .memory_bank/contracts/gallery_manifest.json."""

    def setUp(self):
        self.manifest_path = DEFAULT_MANIFEST_PATH

    def test_manifest_file_exists(self):
        self.assertTrue(
            os.path.isfile(self.manifest_path),
            f"Manifest file must exist at {self.manifest_path}",
        )

    def test_manifest_schema_and_counts(self):
        manifest = load_manifest(self.manifest_path)
        self.assertEqual(manifest.get("version"), "1.0.0")
        self.assertEqual(manifest.get("target_count"), 20)
        self.assertEqual(manifest.get("format"), "jpg")
        self.assertEqual(manifest.get("min_file_bytes"), 10240)

        concepts = manifest.get("concepts", [])
        self.assertEqual(len(concepts), 20, "Manifest must contain exactly 20 concepts")

    def test_every_concept_has_valid_fields_and_resolvable_url(self):
        manifest = load_manifest(self.manifest_path)
        concepts = manifest.get("concepts", [])
        seen_ids = set()

        for idx, concept in enumerate(concepts):
            cid = concept.get("id")
            filename = concept.get("filename")
            self.assertTrue(cid, f"Concept #{idx} must have non-empty id")
            self.assertNotIn(cid, seen_ids, f"Concept id '{cid}' must be unique")
            seen_ids.add(cid)

            self.assertTrue(
                filename and filename.endswith(".jpg"),
                f"Filename for '{cid}' must end with .jpg, got '{filename}'",
            )
            self.assertEqual(
                filename,
                f"{cid}.jpg",
                f"Filename '{filename}' does not match expected '{cid}.jpg'",
            )

            # Multilingual metadata completeness
            self.assertTrue(concept.get("en"), f"Concept '{cid}' missing 'en'")
            self.assertTrue(concept.get("ru"), f"Concept '{cid}' missing 'ru'")
            self.assertTrue(concept.get("be"), f"Concept '{cid}' missing 'be'")
            self.assertTrue(concept.get("mix"), f"Concept '{cid}' missing 'mix'")

            # URL resolution check
            url = resolve_concept_url(concept)
            self.assertTrue(
                url.startswith("https://images.unsplash.com/"),
                f"Concept '{cid}' URL must be an Unsplash CDN URL, got '{url}'",
            )

    def test_load_manifest_errors(self):
        with self.assertRaises(FileNotFoundError):
            load_manifest("/non/existent/path/manifest.json")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(json.dumps({"version": "1.0.0"}))
            invalid_tmp = f.name
        try:
            with self.assertRaises(ValueError):
                load_manifest(invalid_tmp)
        finally:
            if os.path.exists(invalid_tmp):
                os.remove(invalid_tmp)


class TestLegacyCleanup(unittest.TestCase):
    """Tests purging legacy cartoon .png files."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="gallery_cleanup_test_")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_clean_legacy_pngs(self):
        # Create legacy png files and some jpg files
        png_names = ["airplane_sky.png", "black_cat.png", "random_cartoon.png"]
        jpg_names = ["red_sports_car.jpg", "sleeping_cat.jpg"]

        for name in png_names:
            with open(os.path.join(self.test_dir, name), "w") as f:
                f.write("legacy_png_content")

        for name in jpg_names:
            with open(os.path.join(self.test_dir, name), "w") as f:
                f.write("real_photo_content")

        removed = clean_legacy_pngs(self.test_dir)
        self.assertEqual(set(removed), set(png_names))

        remaining = os.listdir(self.test_dir)
        self.assertEqual(set(remaining), set(jpg_names))

    def test_clean_legacy_pngs_nonexistent_dir(self):
        removed = clean_legacy_pngs("/non/existent/directory_path")
        self.assertEqual(removed, [])


class TestImageValidation(unittest.TestCase):
    """Tests file size, extension, and PIL format validation."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="img_val_test_")
        self.valid_jpeg_bytes = create_test_jpeg_bytes(min_bytes=15000)
        self.tiny_jpeg_bytes = create_tiny_jpeg_bytes()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_valid_jpeg(self):
        file_path = os.path.join(self.test_dir, "sample.jpg")
        with open(file_path, "wb") as f:
            f.write(self.valid_jpeg_bytes)

        self.assertTrue(validate_image_file(file_path, min_bytes=10240))

    def test_file_too_small(self):
        file_path = os.path.join(self.test_dir, "tiny.jpg")
        with open(file_path, "wb") as f:
            f.write(self.tiny_jpeg_bytes)

        self.assertLess(os.path.getsize(file_path), 10240)
        self.assertFalse(validate_image_file(file_path, min_bytes=10240))

    def test_wrong_extension(self):
        file_path = os.path.join(self.test_dir, "sample.png")
        with open(file_path, "wb") as f:
            f.write(self.valid_jpeg_bytes)

        self.assertFalse(validate_image_file(file_path, min_bytes=10240))

    def test_corrupt_data(self):
        file_path = os.path.join(self.test_dir, "corrupt.jpg")
        with open(file_path, "wb") as f:
            f.write(b"this is not a valid jpeg image binary payload" * 500)

        self.assertFalse(validate_image_file(file_path, min_bytes=10240))

    def test_nonexistent_file(self):
        self.assertFalse(validate_image_file(os.path.join(self.test_dir, "missing.jpg")))


class TestDownloadLogicMocked(unittest.TestCase):
    """Tests download_image and download_benchmark_gallery with mocked HTTP."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="download_test_")
        self.valid_jpeg_bytes = create_test_jpeg_bytes(min_bytes=15000)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    @patch("urllib.request.urlopen")
    def test_download_image_success(self, mock_urlopen):
        mock_urlopen.return_value = MockHTTPResponse(self.valid_jpeg_bytes)

        dest_path = os.path.join(self.test_dir, "test_car.jpg")
        url = "https://images.unsplash.com/sample_photo"

        ok = download_image(url, dest_path, timeout=5, max_retries=1, min_bytes=10240)
        self.assertTrue(ok)
        self.assertTrue(os.path.isfile(dest_path))
        self.assertFalse(os.path.exists(dest_path + ".part.jpg"))
        self.assertFalse(os.path.exists(dest_path + ".tmp"))
        self.assertTrue(validate_image_file(dest_path, min_bytes=10240))

    @patch("urllib.request.urlopen")
    def test_download_image_skip_if_already_valid(self, mock_urlopen):
        dest_path = os.path.join(self.test_dir, "cached.jpg")
        with open(dest_path, "wb") as f:
            f.write(self.valid_jpeg_bytes)

        ok = download_image(
            "https://images.unsplash.com/sample_photo",
            dest_path,
            min_bytes=10240,
        )
        self.assertTrue(ok)
        mock_urlopen.assert_not_called()

    @patch("urllib.request.urlopen")
    def test_download_image_retries_and_fails_cleanly(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

        dest_path = os.path.join(self.test_dir, "failed.jpg")
        with patch("time.sleep"):  # Speed up tests
            ok = download_image(
                "https://images.unsplash.com/bad_url",
                dest_path,
                timeout=2,
                max_retries=2,
                min_bytes=10240,
            )

        self.assertFalse(ok)
        self.assertFalse(os.path.exists(dest_path))
        self.assertFalse(os.path.exists(dest_path + ".part.jpg"))
        self.assertFalse(os.path.exists(dest_path + ".tmp"))
        self.assertEqual(mock_urlopen.call_count, 2)

    @patch("urllib.request.urlopen")
    def test_download_benchmark_gallery_all_20_mocked(self, mock_urlopen):
        mock_urlopen.return_value = MockHTTPResponse(self.valid_jpeg_bytes)

        # Plant a legacy png to ensure cleanup runs
        legacy_png = os.path.join(self.test_dir, "airplane_sky.png")
        with open(legacy_png, "w") as f:
            f.write("legacy cartoon")

        success_count = download_benchmark_gallery(
            manifest_path=DEFAULT_MANIFEST_PATH,
            output_dir=self.test_dir,
            clean_legacy=True,
            timeout=5,
            max_retries=1,
        )

        self.assertEqual(success_count, 20)
        self.assertFalse(os.path.exists(legacy_png), "Legacy PNG must be cleaned up")

        # Verify all 20 jpg files exist and are valid
        files = os.listdir(self.test_dir)
        self.assertEqual(len(files), 20)
        for f in files:
            self.assertTrue(f.endswith(".jpg"))
            full_path = os.path.join(self.test_dir, f)
            self.assertTrue(validate_image_file(full_path, min_bytes=10240))


if __name__ == "__main__":
    unittest.main()
