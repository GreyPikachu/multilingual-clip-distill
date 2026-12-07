#!/usr/bin/env python3
"""
Recall Distillation - Automated QA Benchmark Suite.
Tests Student model against Teacher (CLIP ViT-B/32) across English, Russian, and Belarusian.
Maintains persistent historical evaluation logs in reports/evaluation_history.json and reports/evaluation_history.md.
"""

import os
import sys
import json
import math
import time
import argparse
from datetime import datetime
from typing import List, Dict, Tuple

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import CLIPTokenizer, CLIPTextModelWithProjection

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == "tests" else CURRENT_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.student_model import RecallStudent, get_student_tokenizer

# 20 Standardized Tri-Lingual Benchmark Queries
BENCHMARK_QUERIES = [
    {
        "en": "red sports car",
        "ru": "красная спортивная машина",
        "be": "чырвоная спартыўная машына",
    },
    {
        "en": "sunset on the beach",
        "ru": "закат на пляже",
        "be": "захад сонца на пляжы",
    },
    {
        "en": "black cat",
        "ru": "черный кот",
        "be": "чорны кот",
    },
    {
        "en": "snowy mountain",
        "ru": "заснеженная гора",
        "be": "заснежаная гара",
    },
    {
        "en": "green forest",
        "ru": "зеленый лес",
        "be": "зялёны лес",
    },
    {
        "en": "smiling woman",
        "ru": "улыбающаяся женщина",
        "be": "усмешлівая жанчына",
    },
    {
        "en": "cup of hot coffee",
        "ru": "чашка горячего кофе",
        "be": "кубак гарачай кавы",
    },
    {
        "en": "airplane in the sky",
        "ru": "самолет в небе",
        "be": "самалёт у небе",
    },
    {
        "en": "city skyline at night",
        "ru": "городской пейзаж ночью",
        "be": "гарадскі пейзаж уначы",
    },
    {
        "en": "golden retriever puppy",
        "ru": "щенок золотистого ретривера",
        "be": "шчанюк залацістага рэтрывера",
    },
    {
        "en": "ocean waves",
        "ru": "океанские волны",
        "be": "акіянскія хвалі",
    },
    {
        "en": "old vintage clock",
        "ru": "старинные винтажные часы",
        "be": "старадаўні вінresource гадзіннік",
    },
    {
        "en": "plate of delicious pasta",
        "ru": "тарелка вкусной пасты",
        "be": "талерка смачнай пасты",
    },
    {
        "en": "modern kitchen interior",
        "ru": "современный интерьер кухни",
        "be": "сучасны інтэр'ер кухні",
    },
    {
        "en": "fireworks in the night sky",
        "ru": "фейерверк в ночном небе",
        "be": "феерверк у начным небе",
    },
    {
        "en": "person riding a bicycle",
        "ru": "человек едущий на велосипеде",
        "be": "чалавек на веласіпедзе",
    },
    {
        "en": "books on a wooden shelf",
        "ru": "книги на деревянной полке",
        "be": "кнігі на драўлянай паліцы",
    },
    {
        "en": "red apple on a table",
        "ru": "красное яблоко на столе",
        "be": "чырвоны яблык на стале",
    },
    {
        "en": "yellow taxi cab",
        "ru": "желтое такси",
        "be": "жоўтае таксі",
    },
    {
        "en": "blue butterfly on a flower",
        "ru": "синяя бабочка на цветке",
        "be": "сіні матылёк на кветцы",
    },
]


def cos_to_angle(val: float) -> float:
    clamped = max(-1.0, min(1.0, float(val)))
    return math.degrees(math.acos(clamped))


def update_history_and_generate_artifacts(new_entry: Dict, reports_dir: str = "reports"):
    os.makedirs(reports_dir, exist_ok=True)
    history_file = os.path.join(reports_dir, "evaluation_history.json")

    history = []
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    history.append(new_entry)
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # 1. Generate Markdown history summary
    md_file = os.path.join(reports_dir, "evaluation_history.md")
    md = [
        "# История валидации модели Recall Student (QA Automated Log)",
        "",
        "Сравнительная таблица прогресса качества Студента по отношению к Учителю CLIP ViT-B/32:",
        "",
        "| Этап / Чекпоинт | Дата и время | Студент(EN) Косинус / Угол | Студент(RU) Косинус / Угол | Студент(BE) Косинус / Угол | Негативы (Угол) | Разница RU и BE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for item in history:
        diff_ru_be = abs(item["ru_mean_angle"] - item["be_mean_angle"])
        md.append(
            f"| **{item['tag']}** | {item['timestamp']} | "
            f"**{item['en_mean_cos']:.4f}** ({item['en_mean_angle']:.1f}°) | "
            f"**{item['ru_mean_cos']:.4f}** ({item['ru_mean_angle']:.1f}°) | "
            f"**{item['be_mean_cos']:.4f}** ({item['be_mean_angle']:.1f}°) | "
            f"{item['neg_mean_angle']:.1f}° | "
            f"{diff_ru_be:.2f}° |"
        )

    md.extend([
        "",
        "### Детальная разбивка по последнему замеру:",
        f"**Чекпоинт:** `{new_entry['checkpoint']}` (Метка: `{new_entry['tag']}`)",
        "",
        "| # | Английский (Teacher) | Русский (Student) | Беларуская (Student) | RU Косинус / Угол | BE Косинус / Угол |",
        "| :---: | :--- | :--- | :--- | :---: | :---: |",
    ])

    for idx, d in enumerate(new_entry["details"], 1):
        md.append(
            f"| {idx} | {d['en']} | {d['ru']} | {d['be']} | "
            f"{d['ru_cos']:.4f} ({d['ru_angle']:.1f}°) | "
            f"{d['be_cos']:.4f} ({d['be_angle']:.1f}°) |"
        )

    with open(md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # 2. Generate Progression Plot if 2 or more checkpoints exist
    if len(history) >= 1:
        plot_path = os.path.join(reports_dir, "multilingual_evolution.png")
        tags = [h["tag"] for h in history]
        en_angles = [h["en_mean_angle"] for h in history]
        ru_angles = [h["ru_mean_angle"] for h in history]
        be_angles = [h["be_mean_angle"] for h in history]
        neg_angles = [h["neg_mean_angle"] for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=250)
        
        # Plot 1: Angles (Degrees)
        x = range(len(tags))
        ax1.plot(x, en_angles, marker="o", linewidth=2.5, color="#1f77b4", label="English (Identity)")
        ax1.plot(x, ru_angles, marker="s", linewidth=2.5, color="#d62728", label="Russian (Cross-lingual)")
        ax1.plot(x, be_angles, marker="^", linewidth=2.5, color="#2ca02c", label="Belarusian (Zero-shot)")
        ax1.plot(x, neg_angles, marker="x", linewidth=2.0, linestyle="--", color="#7f7f7f", label="Негативы (Случайные)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(tags, fontweight="bold")
        ax1.set_ylabel("Угол между векторами (Градусы)", fontsize=11, fontweight="bold")
        ax1.set_title("Эволюция угла к вектору Учителя (Меньше = Лучше)", fontsize=12, pad=10)
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend(frameon=True)

        # Plot 2: Cosine Similarities
        en_cos = [h["en_mean_cos"] for h in history]
        ru_cos = [h["ru_mean_cos"] for h in history]
        be_cos = [h["be_mean_cos"] for h in history]
        neg_cos = [h["neg_mean_cos"] for h in history]

        ax2.plot(x, en_cos, marker="o", linewidth=2.5, color="#1f77b4", label="English (Identity)")
        ax2.plot(x, ru_cos, marker="s", linewidth=2.5, color="#d62728", label="Russian (Cross-lingual)")
        ax2.plot(x, be_cos, marker="^", linewidth=2.5, color="#2ca02c", label="Belarusian (Zero-shot)")
        ax2.plot(x, neg_cos, marker="x", linewidth=2.0, linestyle="--", color="#7f7f7f", label="Негативы")
        ax2.set_xticks(x)
        ax2.set_xticklabels(tags, fontweight="bold")
        ax2.set_ylabel("Косинусное сходство (Cosine Sim)", fontsize=11, fontweight="bold")
        ax2.set_title("Эволюция косинусного сходства (Больше = Лучше)", fontsize=12, pad=10)
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend(frameon=True)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=250)
        plt.close()


def run_benchmark(
    checkpoint_path: str = "models/student_best.pt",
    tag: str = "auto",
    device_name: str = "auto",
    reports_dir: str = "reports",
) -> Dict:
    device = torch.device(
        "mps" if torch.backends.mps.is_available() and device_name == "auto" else (device_name if device_name != "auto" else "cpu")
    )
    print(f"=== QA BENCHMARK STARTING [Device: {device}] ===")
    print(f"Loading checkpoint: {checkpoint_path}")

    # 1. Load Models
    student_tok = get_student_tokenizer()
    student = RecallStudent().to(device)
    student.load_state_dict(torch.load(checkpoint_path, map_location=device))
    student.eval()

    teacher_name = "openai/clip-vit-base-patch32"
    teacher_tok = CLIPTokenizer.from_pretrained(teacher_name)
    teacher = CLIPTextModelWithProjection.from_pretrained(teacher_name).to(device)
    teacher.eval()

    en_queries = [q["en"] for q in BENCHMARK_QUERIES]
    ru_queries = [q["ru"] for q in BENCHMARK_QUERIES]
    be_queries = [q["be"] for q in BENCHMARK_QUERIES]

    # 2. Extract Embeddings
    with torch.no_grad():
        t_tokens = teacher_tok(en_queries, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        t_embs = torch.nn.functional.normalize(teacher(**t_tokens).text_embeds, p=2, dim=-1).cpu()

    s_en_embs = student.encode_texts(en_queries, student_tok, device=device, batch_size=32).cpu()
    s_ru_embs = student.encode_texts(ru_queries, student_tok, device=device, batch_size=32).cpu()
    s_be_embs = student.encode_texts(be_queries, student_tok, device=device, batch_size=32).cpu()

    # 3. Calculate Metrics
    details = []
    en_cos_list, en_deg_list = [], []
    ru_cos_list, ru_deg_list = [], []
    be_cos_list, be_deg_list = [], []
    neg_cos_list, neg_deg_list = [], []

    for i in range(len(BENCHMARK_QUERIES)):
        t_vec = t_embs[i]
        s_en = s_en_embs[i]
        s_ru = s_ru_embs[i]
        s_be = s_be_embs[i]

        neg_idx = (i + 5) % len(BENCHMARK_QUERIES)
        t_neg = t_embs[neg_idx]

        # EN Identity
        c_en = float(torch.dot(s_en, t_vec).item())
        d_en = cos_to_angle(c_en)
        en_cos_list.append(c_en)
        en_deg_list.append(d_en)

        # RU Cross
        c_ru = float(torch.dot(s_ru, t_vec).item())
        d_ru = cos_to_angle(c_ru)
        ru_cos_list.append(c_ru)
        ru_deg_list.append(d_ru)

        # BE Cross
        c_be = float(torch.dot(s_be, t_vec).item())
        d_be = cos_to_angle(c_be)
        be_cos_list.append(c_be)
        be_deg_list.append(d_be)

        # Negative
        c_neg = float(torch.dot(s_en, t_neg).item())
        d_neg = cos_to_angle(c_neg)
        neg_cos_list.append(c_neg)
        neg_deg_list.append(d_neg)

        details.append({
            "en": en_queries[i],
            "ru": ru_queries[i],
            "be": be_queries[i],
            "en_cos": c_en,
            "en_angle": d_en,
            "ru_cos": c_ru,
            "ru_angle": d_ru,
            "be_cos": c_be,
            "be_angle": d_be,
            "neg_cos": c_neg,
            "neg_angle": d_neg,
        })

    if tag == "auto":
        tag = os.path.basename(checkpoint_path).replace(".pt", "")

    summary_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": checkpoint_path,
        "tag": tag,
        "en_mean_cos": float(np.mean(en_cos_list)),
        "en_mean_angle": float(np.mean(en_deg_list)),
        "ru_mean_cos": float(np.mean(ru_cos_list)),
        "ru_mean_angle": float(np.mean(ru_deg_list)),
        "be_mean_cos": float(np.mean(be_cos_list)),
        "be_mean_angle": float(np.mean(be_deg_list)),
        "neg_mean_cos": float(np.mean(neg_cos_list)),
        "neg_mean_angle": float(np.mean(neg_deg_list)),
        "details": details,
    }

    # Print Formatted Table
    print("\n" + "=" * 96)
    print(f"BENCHMARK RESULTS SUMMARY: {tag.upper()}")
    print("=" * 96)
    print(f"{'#':<3} | {'English (Teacher)':<22} | {'EN Identity':<16} | {'RU Cross-Lingual':<16} | {'BE Cross-Lingual':<16}")
    print("-" * 96)
    for idx, d in enumerate(details, 1):
        print(
            f"{idx:<3} | {d['en']:<22} | "
            f"{d['en_cos']:.4f} ({d['en_angle']:.1f}°) | "
            f"{d['ru_cos']:.4f} ({d['ru_angle']:.1f}°) | "
            f"{d['be_cos']:.4f} ({d['be_angle']:.1f}°)"
        )
    print("-" * 96)
    print(f"AVERAGE EN IDENTITY:  Cosine = {summary_entry['en_mean_cos']:.4f}, Angle = {summary_entry['en_mean_angle']:.1f}°")
    print(f"AVERAGE RU CROSS:     Cosine = {summary_entry['ru_mean_cos']:.4f}, Angle = {summary_entry['ru_mean_angle']:.1f}°")
    print(f"AVERAGE BE CROSS:     Cosine = {summary_entry['be_mean_cos']:.4f}, Angle = {summary_entry['be_mean_angle']:.1f}°")
    print(f"AVERAGE NEGATIVES:    Cosine = {summary_entry['neg_mean_cos']:.4f}, Angle = {summary_entry['neg_mean_angle']:.1f}°")
    print("=" * 96)

    # Persist History
    update_history_and_generate_artifacts(summary_entry, reports_dir=reports_dir)
    print(f"[OK] Historical log updated: {reports_dir}/evaluation_history.json")
    print(f"[OK] Markdown report generated: {reports_dir}/evaluation_history.md")
    print(f"[OK] Evolution chart updated: {reports_dir}/multilingual_evolution.png\n")

    return summary_entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Automated QA Benchmark")
    parser.add_argument("--checkpoint", type=str, default="models/student_best.pt", help="Path to student checkpoint")
    parser.add_argument("--tag", type=str, default="auto", help="Tag for this benchmark run (e.g. epoch_1, epoch_2)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    run_benchmark(
        checkpoint_path=args.checkpoint,
        tag=args.tag,
        device_name=args.device,
        reports_dir=args.reports_dir,
    )
