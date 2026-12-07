#!/usr/bin/env python3
"""
Recall Distillation - Rigorous Identity & Cross-Lingual Verification Test.
Tests the core acceptance criteria:
1. Student(English) == Teacher(English) (Identity mapping on identical text)
2. Student(Russian) == Teacher(English) (Cross-lingual semantic alignment)
3. Negative discrimination (Unrelated queries must have small cosine / large angle)
"""

import os
import sys
import math
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from transformers import CLIPTokenizer, CLIPTextModelWithProjection

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "tests" else CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.student_model import RecallStudent, get_student_tokenizer

TEST_PAIRS = [
    ("red sports car", "красная спортивная машина"),
    ("sunset on the beach", "закат на пляже"),
    ("black cat", "черный кот"),
    ("snowy mountain", "заснеженная гора"),
    ("green forest", "зеленый лес"),
    ("smiling woman", "улыбающаяся женщина"),
    ("cup of hot coffee", "чашка горячего кофе"),
    ("airplane in the sky", "самолет в небе"),
    ("city skyline at night", "городской пейзаж ночью"),
    ("golden retriever puppy", "щенок золотистого ретривера"),
    ("ocean waves", "океанские волны"),
    ("old vintage clock", "старинные винтажные часы"),
    ("plate of delicious pasta", "тарелка вкусной пасты"),
    ("modern kitchen interior", "современный интерьер кухни"),
    ("fireworks in the night sky", "фейерверк в ночном небе"),
    ("person riding a bicycle", "человек едущий на велосипеде"),
    ("books on a wooden shelf", "книги на деревянной полке"),
    ("red apple on a table", "красное яблоко на столе"),
    ("yellow taxi cab", "желтое такси"),
    ("blue butterfly on a flower", "синяя бабочка на цветке"),
]


def cos_to_angle(cos_val: float) -> float:
    """Converts cosine similarity [-1, 1] to angle in degrees [0, 180]."""
    clamped = max(-1.0, min(1.0, float(cos_val)))
    return math.degrees(math.acos(clamped))


def run_verification(model_path: str = "models/student_best.pt", device_name: str = "auto") -> Dict:
    device = torch.device("mps" if torch.backends.mps.is_available() and device_name == "auto" else (device_name if device_name != "auto" else "cpu"))
    print(f"Running verification on device: {device}")

    # 1. Load Teacher
    print("Loading Teacher model (CLIP ViT-B/32)...")
    teacher_name = "openai/clip-vit-base-patch32"
    teacher_tok = CLIPTokenizer.from_pretrained(teacher_name)
    teacher_model = CLIPTextModelWithProjection.from_pretrained(teacher_name).to(device)
    teacher_model.eval()

    # 2. Load Student
    print(f"Loading Student model from '{model_path}'...")
    student_tok = get_student_tokenizer()
    student_model = RecallStudent().to(device)
    student_model.load_state_dict(torch.load(model_path, map_location=device))
    student_model.eval()

    en_texts = [p[0] for p in TEST_PAIRS]
    ru_texts = [p[1] for p in TEST_PAIRS]

    # 3. Compute Teacher Embeddings for English
    with torch.no_grad():
        t_tokens = teacher_tok(en_texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        t_out = teacher_model(**t_tokens)
        t_embs = t_out.text_embeds
        t_embs = torch.nn.functional.normalize(t_embs, p=2, dim=-1).cpu()

    # 4. Compute Student Embeddings for English and Russian
    s_en_embs = student_model.encode_texts(en_texts, student_tok, device=device, batch_size=32)
    s_ru_embs = student_model.encode_texts(ru_texts, student_tok, device=device, batch_size=32)

    # 5. Evaluate Metrics
    results = []
    for i in range(len(TEST_PAIRS)):
        en_query = en_texts[i]
        ru_query = ru_texts[i]

        t_vec = t_embs[i]
        s_en_vec = s_en_embs[i]
        s_ru_vec = s_ru_embs[i]

        # Identity metric: Student(EN) vs Teacher(EN)
        cos_identity = float(torch.dot(s_en_vec, t_vec).item())
        deg_identity = cos_to_angle(cos_identity)

        # Cross-lingual metric: Student(RU) vs Teacher(EN)
        cos_cross = float(torch.dot(s_ru_vec, t_vec).item())
        deg_cross = cos_to_angle(cos_cross)

        # Negative baseline: Student(EN) vs Teacher(Unrelated EN at i+1)
        neg_idx = (i + 5) % len(TEST_PAIRS)
        t_neg_vec = t_embs[neg_idx]
        cos_neg = float(torch.dot(s_en_vec, t_neg_vec).item())
        deg_neg = cos_to_angle(cos_neg)

        results.append({
            "en": en_query,
            "ru": ru_query,
            "cos_identity": cos_identity,
            "deg_identity": deg_identity,
            "cos_cross": cos_cross,
            "deg_cross": deg_cross,
            "cos_neg": cos_neg,
            "deg_neg": deg_neg,
        })

    # Summary
    mean_cos_id = np.mean([r["cos_identity"] for r in results])
    mean_deg_id = np.mean([r["deg_identity"] for r in results])
    mean_cos_cross = np.mean([r["cos_cross"] for r in results])
    mean_deg_cross = np.mean([r["deg_cross"] for r in results])
    mean_cos_neg = np.mean([r["cos_neg"] for r in results])
    mean_deg_neg = np.mean([r["deg_neg"] for r in results])

    print("\n" + "="*80)
    print("DETAILED RESULTS (20 BENCHMARK QUERIES)")
    print("="*80)
    print(f"{'#':<3} | {'English Query':<25} | {'Identity Cos':<12} | {'Identity Deg':<12} | {'Cross-RU Cos':<12} | {'Cross-RU Deg':<12}")
    print("-" * 80)
    for idx, r in enumerate(results, 1):
        print(f"{idx:<3} | {r['en']:<25} | {r['cos_identity']:<12.4f} | {r['deg_identity']:<11.2f}° | {r['cos_cross']:<12.4f} | {r['deg_cross']:<11.2f}°")
    print("-" * 80)
    print(f"AVERAGE IDENTITY (Student EN == Teacher EN): Cosine = {mean_cos_id:.4f}, Angle = {mean_deg_id:.2f}°")
    print(f"AVERAGE CROSS-LINGUAL (Student RU == Teacher EN): Cosine = {mean_cos_cross:.4f}, Angle = {mean_deg_cross:.2f}°")
    print(f"AVERAGE NEGATIVE (Unrelated EN vs Teacher EN): Cosine = {mean_cos_neg:.4f}, Angle = {mean_deg_neg:.2f}°")
    print("="*80)

    return {
        "results": results,
        "mean_cos_id": mean_cos_id,
        "mean_deg_id": mean_deg_id,
        "mean_cos_cross": mean_cos_cross,
        "mean_deg_cross": mean_deg_cross,
        "mean_cos_neg": mean_cos_neg,
        "mean_deg_neg": mean_deg_neg,
    }


if __name__ == "__main__":
    chk = sys.argv[1] if len(sys.argv) > 1 else "models/student_best.pt"
    run_verification(chk)
