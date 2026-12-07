#!/usr/bin/env python3
"""
Recall Distillation - Real Visual Photo Retrieval Benchmark.
Encodes images from data/benchmark_gallery/ using CLIP Vision Encoder (ViT-B/32).
Searches the gallery using Student text encoder across English, Russian, and Belarusian.
Verifies Top-1 Rank accuracy and logs results.
"""

import os
import sys
import glob
from typing import List, Dict

import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPVisionModelWithProjection

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "tests" else CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.student_model import RecallStudent, get_student_tokenizer

GALLERY_DIR = os.path.join(PROJECT_ROOT, "data/benchmark_gallery")

TEST_CASES = [
    {
        "target_file": "red_sports_car.png",
        "en": "red sports car",
        "ru": "красная спортивная машина",
        "be": "чырвоная спартыўная машына",
    },
    {
        "target_file": "sunset_beach.png",
        "en": "sunset on the beach",
        "ru": "закат на пляже",
        "be": "захад сонца на пляжы",
    },
    {
        "target_file": "black_cat.png",
        "en": "black cat",
        "ru": "черный кот",
        "be": "чорны кот",
    },
    {
        "target_file": "snowy_mountain.png",
        "en": "snowy mountain",
        "ru": "заснеженная гора",
        "be": "заснежаная гара",
    },
    {
        "target_file": "hot_coffee.png",
        "en": "cup of hot coffee",
        "ru": "чашка горячего кофе",
        "be": "кубак гарачай кавы",
    },
    {
        "target_file": "airplane_sky.png",
        "en": "airplane in the sky",
        "ru": "самолет в небе",
        "be": "самалёт у небе",
    },
    {
        "target_file": "green_forest.png",
        "en": "green forest",
        "ru": "зеленый лес",
        "be": "зялёны лес",
    },
    {
        "target_file": "delicious_pizza.png",
        "en": "delicious pizza",
        "ru": "вкусная пицца",
        "be": "смачная піца",
    },
]

REAL_TEST_CASES = [
    {
        "target_file": "red_sports_car.jpg",
        "en": "red sports car",
        "ru": "красная спортивная машина",
        "be": "чырвоная спартыўная машына",
    },
    {
        "target_file": "sleeping_cat.jpg",
        "en": "sleeping cat",
        "ru": "спящий кот",
        "be": "спячы кот",
    },
    {
        "target_file": "cup_of_coffee.jpg",
        "en": "cup of coffee",
        "ru": "чашка кофе",
        "be": "кубак кавы",
    },
    {
        "target_file": "pasta_dish.jpg",
        "en": "plate of pasta",
        "ru": "тарелка пасты",
        "be": "талерка пасты",
    },
    {
        "target_file": "night_city.jpg",
        "en": "night city",
        "ru": "ночной город",
        "be": "начны горад",
    },
    {
        "target_file": "snow_mountains.jpg",
        "en": "snow mountains",
        "ru": "заснеженные горы",
        "be": "заснежаныя горы",
    },
    {
        "target_file": "tropical_beach.jpg",
        "en": "tropical beach",
        "ru": "тропический пляж",
        "be": "трапічны пляж",
    },
    {
        "target_file": "autumn_forest.jpg",
        "en": "autumn forest",
        "ru": "осенний лес",
        "be": "восеньскі лес",
    },
]

TEST_CASES = REAL_TEST_CASES


def run_visual_search(checkpoint_path: str = "models/student_best.pt", device_name: str = "auto"):
    device = torch.device(
        "mps" if torch.backends.mps.is_available() and device_name == "auto" else (device_name if device_name != "auto" else "cpu")
    )
    print(f"Loading CLIP Vision Encoder on device: {device}...")
    clip_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(clip_name)
    vision_model = CLIPVisionModelWithProjection.from_pretrained(clip_name).to(device)
    vision_model.eval()

    # 1. Encode all gallery images (both real .jpg and .png)
    image_paths = sorted(glob.glob(os.path.join(GALLERY_DIR, "*.jpg")) + glob.glob(os.path.join(GALLERY_DIR, "*.png")))
    image_names = [os.path.basename(p) for p in image_paths]
    print(f"Encoding {len(image_paths)} gallery images: {image_names}")

    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(images=images, return_tensors="pt").to(device)

    with torch.no_grad():
        img_out = vision_model(**inputs)
        img_embs = torch.nn.functional.normalize(img_out.image_embeds, p=2, dim=-1).cpu()

    # 2. Load Student Model
    print(f"Loading Student model from: {checkpoint_path}...")
    student_tok = get_student_tokenizer()
    student = RecallStudent().to(device)
    student.load_state_dict(torch.load(checkpoint_path, map_location=device))
    student.eval()

    # 3. Test Retrieval
    print("\n" + "=" * 90)
    print("VISUAL GALLERY SEARCH BENCHMARK (STUDENT TEXT -> REAL IMAGE EMBEDDINGS)")
    print("=" * 90)

    for lang_code, lang_name in [("en", "English"), ("ru", "Русский"), ("be", "Беларуская")]:
        print(f"\n--- ТЕСТИРОВАНИЕ НА ЯЗЫКЕ: {lang_name.upper()} ---")
        correct_top1 = 0
        total = len(TEST_CASES)

        for case in TEST_CASES:
            query = case[lang_code]
            target_img = case["target_file"]

            with torch.no_grad():
                q_vec = student.encode_texts([query], student_tok, device=device).cpu().squeeze(0)

            # Cosine similarity with all gallery images
            sims = torch.matmul(img_embs, q_vec)
            sorted_indices = torch.argsort(sims, descending=True)
            top1_idx = sorted_indices[0].item()
            top1_img = image_names[top1_idx]
            top1_sim = sims[top1_idx].item()

            is_hit = (top1_img == target_img)
            if is_hit:
                correct_top1 += 1
                status = "PASS [TOP-1]"
            else:
                # Find rank
                rank = (sorted_indices == image_names.index(target_img)).nonzero(as_tuple=True)[0].item() + 1
                status = f"FAIL (Rank {rank})"

            print(f"  Запрос: \"{query:<26}\" -> Найдено фото: {top1_img:<20} (cos={top1_sim:.4f}) | {status}")

        acc = (correct_top1 / total) * 100
        print(f"ИТОГ ДЛЯ {lang_name.upper()}: Top-1 Точность = {acc:.1f}% ({correct_top1}/{total})")

    print("\n" + "=" * 90)


if __name__ == "__main__":
    chk = sys.argv[1] if len(sys.argv) > 1 else "models/student_best.pt"
    run_visual_search(chk)
