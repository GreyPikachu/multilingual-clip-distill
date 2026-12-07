#!/usr/bin/env python3
"""
Downloads real-world, high-resolution benchmark gallery photos from open CDN
for realistic visual search evaluation of CLIP ViT-B/32 and Recall Student.

Conforms strictly to .memory_bank/contracts/gallery_manifest.json.
"""

import argparse
import glob
import io
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DownloadGallery")

# Default paths relative to repository root
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MANIFEST_PATH: str = os.path.join(
    PROJECT_ROOT, ".memory_bank", "contracts", "gallery_manifest.json"
)
DEFAULT_OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "data", "benchmark_gallery")

DEFAULT_USER_AGENT: str = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
DEFAULT_TIMEOUT: int = 20
DEFAULT_RETRIES: int = 3
DEFAULT_MIN_BYTES: int = 10240

# Verified open-license high-resolution Unsplash photo URLs for concepts
# where gallery_manifest.json specifies unsplash_query rather than unsplash_url.
FALLBACK_URLS: Dict[str, str] = {
    "smiling_woman": "https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=800&q=80",
    "airplane_sky": "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=800&q=80",
    "golden_retriever": "https://images.unsplash.com/photo-1552053831-71594a27632d?w=800&q=80",
    "ocean_waves": "https://images.unsplash.com/photo-1505118380757-91f5f5632de0?w=800&q=80",
    "vintage_clock": "https://images.unsplash.com/photo-1563861826100-9cb868fdbe1c?w=800&q=80",
    "modern_kitchen": "https://images.unsplash.com/photo-1556911220-e15b29be8c8f?w=800&q=80",
    "bicycle_street": "https://images.unsplash.com/photo-1485965120184-e220f721d03e?w=800&q=80",
    "acoustic_guitar": "https://images.unsplash.com/photo-1510915361894-db8b60106cb1?w=800&q=80",
    "red_apple": "https://images.unsplash.com/photo-1560806887-1e4cd0b6cbd6?w=800&q=80",
    "starry_night_sky": "https://images.unsplash.com/photo-1506703719100-a0f3a48c0f86?w=800&q=80",
    "yellow_taxi": "https://images.unsplash.com/photo-1518709268805-4e9042af9f23?w=800&q=80",
    "laptop_desk": "https://images.unsplash.com/photo-1498050108023-c5249f4df085?w=800&q=80",
}

LEGACY_CARTOON_FILENAMES: List[str] = [
    "airplane_sky.png",
    "black_cat.png",
    "delicious_pizza.png",
    "green_forest.png",
    "hot_coffee.png",
    "red_sports_car.png",
    "snowy_mountain.png",
    "sunset_beach.png",
]


def load_manifest(manifest_path: str = DEFAULT_MANIFEST_PATH) -> Dict[str, Any]:
    """
    Loads and validates the gallery manifest JSON.
    """
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Gallery manifest not found at: {manifest_path}")

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.error("Failed to parse manifest JSON '%s': %s", manifest_path, exc)
        raise

    if "concepts" not in data or not isinstance(data["concepts"], list):
        raise ValueError("Invalid manifest format: 'concepts' array missing")

    return data


def clean_legacy_pngs(output_dir: str = DEFAULT_OUTPUT_DIR) -> List[str]:
    """
    Purges obsolete cartoon .png files from the target gallery directory.
    Returns the list of removed filenames.
    """
    removed: List[str] = []
    if not os.path.isdir(output_dir):
        return removed

    # 1. Purge all *.png files in output_dir
    png_pattern = os.path.join(output_dir, "*.png")
    for file_path in glob.glob(png_pattern):
        try:
            os.remove(file_path)
            basename = os.path.basename(file_path)
            removed.append(basename)
            logger.info("Purged legacy cartoon image: %s", basename)
        except OSError as exc:
            logger.warning("Failed to remove legacy file '%s': %s", file_path, exc)

    # 2. Verify known legacy names specifically
    for legacy_name in LEGACY_CARTOON_FILENAMES:
        legacy_path = os.path.join(output_dir, legacy_name)
        if os.path.exists(legacy_path):
            try:
                os.remove(legacy_path)
                if legacy_name not in removed:
                    removed.append(legacy_name)
                    logger.info("Purged legacy cartoon image: %s", legacy_name)
            except OSError as exc:
                logger.warning("Failed to remove legacy file '%s': %s", legacy_path, exc)

    return removed


def validate_image_file(
    file_path: str,
    min_bytes: int = DEFAULT_MIN_BYTES,
    allow_tmp_extension: bool = False,
) -> bool:
    """
    Validates that a downloaded file is a valid JPEG image:
    - File exists
    - Filename ends with .jpg or .jpeg (or .tmp / .tmp.jpg when downloading)
    - Size >= min_bytes
    - Valid RGB / decodable image verified via PIL
    """
    if not os.path.isfile(file_path):
        logger.debug("Validation failed: '%s' does not exist", file_path)
        return False

    ext = os.path.splitext(file_path)[1].lower()
    valid_exts = (".jpg", ".jpeg")
    if allow_tmp_extension:
        valid_exts = (".jpg", ".jpeg", ".tmp")

    if ext not in valid_exts and not (allow_tmp_extension and file_path.endswith((".tmp", ".tmp.jpg"))):
        logger.warning("Validation failed for '%s': extension is '%s', expected .jpg", file_path, ext)
        return False

    size = os.path.getsize(file_path)
    if size < min_bytes:
        logger.warning(
            "Validation failed for '%s': file size %d bytes is under min_file_bytes %d",
            file_path,
            size,
            min_bytes,
        )
        return False

    try:
        with Image.open(file_path) as img:
            img.verify()

        # Re-open to verify full decode and format integrity
        with Image.open(file_path) as img:
            img.load()
            if img.format not in ("JPEG", "MPO"):
                logger.warning(
                    "Validation failed for '%s': format is '%s', expected JPEG",
                    file_path,
                    img.format,
                )
                return False
        return True
    except Exception as exc:
        logger.warning("Validation failed for '%s': corrupt image data (%s)", file_path, exc)
        return False


def resolve_concept_url(concept: Dict[str, Any]) -> str:
    """
    Resolves the download URL for a concept entry:
    - Uses 'unsplash_url' if explicitly defined.
    - Falls back to verified direct Unsplash photo URLs mapped to concept 'id'.
    """
    url = concept.get("unsplash_url")
    if url and isinstance(url, str) and url.startswith("http"):
        return url

    cid = concept.get("id", "")
    if cid in FALLBACK_URLS:
        return FALLBACK_URLS[cid]

    query = concept.get("unsplash_query", "")
    raise ValueError(
        f"Cannot resolve download URL for concept '{cid}' (query: '{query}'). "
        f"Provide 'unsplash_url' or map in FALLBACK_URLS."
    )


def download_image(
    url: str,
    dest_path: str,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_RETRIES,
    min_bytes: int = DEFAULT_MIN_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
) -> bool:
    """
    Downloads an image from URL to dest_path with retries, timeout, and validation.
    Uses atomic write via temporary file to prevent partial or corrupted downloads.
    """
    if os.path.exists(dest_path) and validate_image_file(dest_path, min_bytes=min_bytes):
        logger.info("Image already exists and is valid: '%s'", os.path.basename(dest_path))
        return True

    tmp_path = dest_path + ".part.jpg"
    headers = {"User-Agent": user_agent}

    for attempt in range(1, max_retries + 1):
        logger.info(
            "Fetching '%s' (attempt %d/%d) from %s",
            os.path.basename(dest_path),
            attempt,
            max_retries,
            url,
        )
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()

            with open(tmp_path, "wb") as f:
                f.write(data)

            if validate_image_file(tmp_path, min_bytes=min_bytes, allow_tmp_extension=True):
                os.replace(tmp_path, dest_path)
                logger.info(
                    "Saved '%s' (%.1f KB) successfully",
                    os.path.basename(dest_path),
                    len(data) / 1024.0,
                )
                return True
            else:
                logger.warning(
                    "Image validation failed for temporary file '%s' on attempt %d",
                    tmp_path,
                    attempt,
                )
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        except (urllib.error.URLError, urllib.error.HTTPError, OSError, Exception) as exc:
            logger.warning(
                "Attempt %d/%d failed for '%s': %s",
                attempt,
                max_retries,
                os.path.basename(dest_path),
                exc,
            )
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if attempt < max_retries:
            time.sleep(1.0 * attempt)

    logger.error(
        "Failed to download and validate '%s' after %d attempts",
        os.path.basename(dest_path),
        max_retries,
    )
    return False


def download_benchmark_gallery(
    manifest_path: str = DEFAULT_MANIFEST_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    clean_legacy: bool = True,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_RETRIES,
) -> int:
    """
    Downloads and verifies all benchmark photos defined in the gallery manifest.
    Returns the count of successfully validated images in output_dir.
    """
    manifest = load_manifest(manifest_path)
    concepts: List[Dict[str, Any]] = manifest.get("concepts", [])
    target_count: int = manifest.get("target_count", len(concepts))
    min_bytes: int = manifest.get("min_file_bytes", DEFAULT_MIN_BYTES)

    os.makedirs(output_dir, exist_ok=True)

    if clean_legacy:
        purged = clean_legacy_pngs(output_dir)
        if purged:
            logger.info("Cleaned %d legacy cartoon PNG files from '%s'", len(purged), output_dir)

    logger.info(
        "Starting download of %d benchmark photos to '%s' (min size: %d bytes)...",
        len(concepts),
        output_dir,
        min_bytes,
    )

    success_count = 0
    for idx, concept in enumerate(concepts, 1):
        filename = concept.get("filename", f"{concept.get('id')}.jpg")
        dest_path = os.path.join(output_dir, filename)

        try:
            url = resolve_concept_url(concept)
        except ValueError as err:
            logger.error("Skipping concept #%d ('%s'): %s", idx, concept.get("id"), err)
            continue

        ok = download_image(
            url=url,
            dest_path=dest_path,
            timeout=timeout,
            max_retries=max_retries,
            min_bytes=min_bytes,
        )
        if ok:
            success_count += 1

    logger.info(
        "Benchmark gallery download summary: %d/%d valid images in '%s'",
        success_count,
        target_count,
        output_dir,
    )
    return success_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download real HD benchmark photos for visual search evaluation"
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST_PATH,
        help="Path to gallery manifest JSON (default: .memory_bank/contracts/gallery_manifest.json)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for benchmark gallery images (default: data/benchmark_gallery)",
    )
    parser.add_argument(
        "--clean-legacy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Purge legacy .png files from target directory (default: True)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="HTTP request timeout in seconds (default: 20)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="Maximum retry attempts per image (default: 3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    success_count = download_benchmark_gallery(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        clean_legacy=args.clean_legacy,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    manifest = load_manifest(args.manifest)
    target = manifest.get("target_count", 20)

    if success_count < target:
        logger.error(
            "Benchmark gallery download incomplete: got %d, expected %d",
            success_count,
            target,
        )
        sys.exit(1)
    else:
        logger.info("All %d benchmark images successfully verified.", success_count)
        sys.exit(0)


if __name__ == "__main__":
    main()
