#!/usr/bin/env python3
"""Generate standalone GitHub Dark (#0d1117) visual PNG cards for README.md.

Produces three non-overlapping, zero-emoji, zero-scrollbar graphics:
  1. `reports/diagrams/readme_kpi_curves_dark.png` (Hero KPIs + COCO v2 curves + Synergy summary)
  2. `reports/diagrams/readme_xtd10_9langs_dark.png` (XTD-10 Recall@1 across 9 languages, FP32)
  3. `reports/diagrams/readme_pareto_android_dark.png` (Pareto frontier: Accuracy vs Size & Redmi Note 10S latency)
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = REPORTS_DIR / "data"
OUT_DIR = REPORTS_DIR / "diagrams"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

LANGUAGES = [
    ("en", "EN", "Английский"),
    ("ru", "RU", "Русский"),
    ("be", "BE", "Белорусский"),
    ("it", "IT", "Итальянский"),
    ("es", "ES", "Испанский"),
    ("pl", "PL", "Польский"),
    ("zh", "ZH", "Китайский"),
    ("tr", "TR", "Турецкий"),
    ("ko", "KO", "Корейский"),
]

XTD10_MODELS = [
    ("Teacher CLIP ViT-B/32 (151M)", "#6e7681", {"en": 53.9, "ru": 0.4, "be": 0.3, "it": 10.1, "es": 16.9, "pl": 2.2, "zh": 1.2, "tr": 1.1, "ko": 0.3}),
    ("v1 ruBERT-tiny2 (29M)", "#f85149", {"en": 2.4, "ru": 1.8, "be": 0.1, "it": 0.2, "es": 0.3, "pl": 0.1, "zh": 0.0, "tr": 0.2, "ko": 0.0}),
    ("v2 ruBERT-tiny2 (29.4M)", "#3fb950", {"en": 58.5, "ru": 48.9, "be": 6.5, "it": 3.2, "es": 1.5, "pl": 1.4, "zh": 0.1, "tr": 0.3, "ko": 0.2}),
    ("v2 MiniLM Bilingual (117.7M)", "#58a6ff", {"en": 60.1, "ru": 52.7, "be": 27.4, "it": 49.4, "es": 50.6, "pl": 51.7, "zh": 54.0, "tr": 47.2, "ko": 43.2}),
    ("v2 MiniLM Multi-EU (117.7M)", "#a371f7", {"en": 60.8, "ru": 54.1, "be": 28.5, "it": 56.8, "es": 51.9, "pl": 53.6, "zh": 56.0, "tr": 47.6, "ko": 45.3}),
    ("v2 XLM-RoBERTa-base (277.8M)", "#f778ba", {"en": 58.7, "ru": 50.6, "be": 36.6, "it": 41.2, "es": 41.6, "pl": 46.2, "zh": 42.3, "tr": 28.4, "ko": 29.8}),
]


def _load_curves() -> list[dict[str, Any]]:
    specs = [
        ("v2_rubert_tiny2", "ruBERT-tiny2 (20 эп.)", "#3fb950"),
        ("v2_minilm_multi_eu", "MiniLM Multi-EU (14 эп.)", "#a371f7"),
        ("v2_minilm_seq_forget", "MiniLM Seq-Forget (3 эп.)", "#d29922"),
        ("v2_xlmr_base", "XLM-RoBERTa-base (10 эп.)", "#f778ba"),
    ]
    out: list[dict[str, Any]] = []
    for subdir, label, color in specs:
        fp = DATA_DIR / "v2_checkpoints" / subdir / "training_history.json"
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        pts = [
            {"epoch": float(item.get("epoch", i)), "cos": float(item.get("val_cos_sim", 0.0)), "r1": float(item.get("val_r1", 0.0))}
            for i, item in enumerate(raw.get("history", []), start=1)
            if isinstance(item, dict)
        ]
        if pts:
            out.append({"label": label, "color": color, "points": pts})
    return out


def _render_html_png(html: str, out_path: Path, width: int, height: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(html)
        tmp_html = Path(tf.name)
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={out_path}",
            f"file://{tmp_html}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out_path.chmod(0o644)
    finally:
        tmp_html.unlink(missing_ok=True)


BASE_CSS = """
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #0d1117;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, Helvetica, Arial, sans-serif;
    overflow: hidden;
  }
  .frame {
    padding: 18px 20px;
    background: #0d1117;
  }
  .card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px 18px;
  }
  .title {
    margin: 0 0 4px 0;
    font-size: 17px;
    font-weight: 700;
    color: #f0f6fc;
    letter-spacing: -0.01em;
  }
  .sub {
    margin: 0 0 12px 0;
    font-size: 12.5px;
    color: #8b949e;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    margin-bottom: 10px;
    font-size: 12px;
    color: #c9d1d9;
  }
  .leg-item { display: flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
"""


def build_hero_kpi_curves() -> None:
    curves = _load_curves()
    w, h = 560, 260
    pad_l, pad_r, pad_t, pad_b = 46, 16, 14, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_ep = max(p["epoch"] for c in curves for p in c["points"])
    min_c, max_c = 0.64, 0.85

    svg_parts: list[str] = []
    for i in range(5):
        v = min_c + (max_c - min_c) * (i / 4)
        y = pad_t + ph - (i / 4) * ph
        svg_parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#21262d" stroke-dasharray="3,3" />')
        svg_parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{v:.2f}</text>')

    for ep in [1, 5, 10, 14, 20]:
        x = pad_l + ((ep - 1) / (max_ep - 1)) * pw
        svg_parts.append(f'<text x="{x:.1f}" y="{h - 22}" text-anchor="middle" fill="#8b949e" font-size="11">{ep}</text>')
    svg_parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="#6e7681" font-size="11">Эпоха обучения (1 – 20)</text>')

    for c in curves:
        pts_str = []
        for p in c["points"]:
            x = pad_l + ((p["epoch"] - 1) / max(1.0, max_ep - 1.0)) * pw
            y = pad_t + ph - ((p["cos"] - min_c) / (max_c - min_c)) * ph
            pts_str.append(f"{x:.1f},{y:.1f}")
            svg_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{c["color"]}" />')
        svg_parts.append(f'<polyline fill="none" stroke="{c["color"]}" stroke-width="2.4" points="{" ".join(pts_str)}" />')

    legend_html = "".join(
        f'<span class="leg-item"><span class="dot" style="background:{c["color"]}"></span>{c["label"]}</span>'
        for c in curves
    )

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head><meta charset="UTF-8" /><style>{BASE_CSS}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 14px;
  }}
  .kpi {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 13px 15px;
  }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #8b949e; }}
  .kpi-val {{ font-size: 26px; font-weight: 800; margin: 4px 0 3px 0; letter-spacing: -0.02em; }}
  .kpi-sub {{ font-size: 11.5px; color: #8b949e; line-height: 1.3; }}
  .two-col {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 8px 8px; border-bottom: 1px solid #21262d; text-align: left; }}
  th {{ color: #8b949e; font-size: 11px; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .green {{ color: #3fb950; font-weight: 700; }}
  .purple {{ color: #a371f7; }}
  .blue {{ color: #58a6ff; }}
  .amber {{ color: #d29922; }}
</style></head>
<body>
  <div class="frame">
    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-lbl">Русский поиск (XTD-10 R@1)</div>
        <div class="kpi-val green">54.1%</div>
        <div class="kpi-sub">x135 к Teacher CLIP (0.4%) и x30 к v1 (1.8%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Вес энкодера (INT8 ONNX)</div>
        <div class="kpi-val blue">28.1 / 112.9 МБ</div>
        <div class="kpi-sub">Сжатие 3.98x, экономия до 90% vs Legacy 282 МБ</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Redmi Note 10S (CPU)</div>
        <div class="kpi-val amber">2–8 мс</div>
        <div class="kpi-sub">Ускорение x330–x1350 vs ~2.7 с (ML Kit + CLIP)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Векторный поиск (Dot Product)</div>
        <div class="kpi-val purple">0.008 мс</div>
        <div class="kpi-sub">x10 к Cosine (0.079 мс); Modality Gap 74.85° закрыт</div>
      </div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2 class="title">Сходимость обучения (Visual COCO v2 Val, 2500 пар)</h2>
        <p class="sub">Траектория среднего косинусного сходства (Val Cosine) по эпохам</p>
        <div class="legend">{legend_html}</div>
        <svg viewBox="0 0 {w} {h}" width="100%" height="{h}">{"".join(svg_parts)}</svg>
      </div>

      <div class="card">
        <h2 class="title">Синергия языков и забывание (MiniLM-L12)</h2>
        <p class="sub">Совместное обучение Joint Multi-EU против последовательного</p>
        <table>
          <tr><th>Режим</th><th class="num">RU R@1</th><th class="num">IT R@1</th><th class="num">ZH ZS</th><th>Итог</th></tr>
          <tr><td>Билингвальный (8 эп.)</td><td class="num">52.7%</td><td class="num">49.4%</td><td class="num">54.0%</td><td>Базис</td></tr>
          <tr><td><strong>Joint Multi-EU (14 эп.)</strong></td><td class="num green">54.1%</td><td class="num green">56.8%</td><td class="num green">56.0%</td><td class="green">+7.4% IT, +1.4% RU</td></tr>
          <tr><td>Seq. Ablation (+IT/DE)</td><td class="num">51.9%</td><td class="num">54.2%</td><td class="num">54.4%</td><td style="color:#f85149">Забывание -10.1% cos RU</td></tr>
        </table>

        <h2 class="title" style="margin-top: 14px;">Концептуальная галерея (20 HD-фото, Top-1)</h2>
        <table>
          <tr><th>Модель</th><th class="num">RU</th><th class="num">EN</th><th class="num">Code-Switch</th><th class="num">BE</th></tr>
          <tr><td>Teacher CLIP</td><td class="num">5.0%</td><td class="num">90.0%</td><td class="num">80.0%</td><td class="num">10.0%</td></tr>
          <tr><td>v2 ruBERT-tiny2</td><td class="num">85.0%</td><td class="num">85.0%</td><td class="num">80.0%</td><td class="num">35.0%</td></tr>
          <tr><td><strong>v2 MiniLM Multi-EU</strong></td><td class="num green">90.0%</td><td class="num">85.0%</td><td class="num green">85.0%</td><td class="num">60.0%</td></tr>
          <tr><td><strong>v2 XLM-R-base</strong></td><td class="num green">90.0%</td><td class="num">90.0%</td><td class="num green">85.0%</td><td class="num green">80.0%</td></tr>
        </table>
      </div>
    </div>
  </div>
</body>
</html>"""
    _render_html_png(html, OUT_DIR / "readme_kpi_curves_dark.png", 1220, 588)


def build_xtd10_dark() -> None:
    w, h = 1180, 355
    pad_l, pad_r, pad_t, pad_b = 46, 16, 18, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_v = 70.0

    svg: list[str] = []
    for tick in range(0, 71, 10):
        y = pad_t + ph - (tick / max_v) * ph
        svg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#21262d" stroke-dasharray="3,3" />')
        svg.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{tick}%</text>')

    group_w = pw / len(LANGUAGES)
    n_m = len(XTD10_MODELS)
    bar_w = 17.0
    gap = 2.5

    for gi, (code, label, ru_name) in enumerate(LANGUAGES):
        gx = pad_l + gi * group_w + (group_w - (n_m * bar_w + (n_m - 1) * gap)) / 2
        for mi, (_, color, scores) in enumerate(XTD10_MODELS):
            val = scores[code]
            bh = (val / max_v) * ph
            bx = gx + mi * (bar_w + gap)
            by = pad_t + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{color}" />')
            if val >= 25.0:
                svg.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#c9d1d9" font-size="9.5" font-weight="600">{val:.0f}</text>')
        cx = pad_l + gi * group_w + group_w / 2
        svg.append(f'<text x="{cx:.1f}" y="{h - 26}" text-anchor="middle" fill="#f0f6fc" font-size="12.5" font-weight="700">{label}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{h - 10}" text-anchor="middle" fill="#8b949e" font-size="10.5">{ru_name}</text>')

    legend_html = "".join(
        f'<span class="leg-item"><span class="dot" style="background:{color}"></span>{name}</span>'
        for name, color, _ in XTD10_MODELS
    )

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head><meta charset="UTF-8" /><style>{BASE_CSS}</style></head>
<body>
  <div class="frame">
    <div class="card">
      <h2 class="title">Бенчмарк XTD-10 по 9 языкам (Recall@1, %, 1000 тестовых пар, FP32)</h2>
      <p class="sub">Сравнение замороженного Учителя CLIP ViT-B/32, провального бейзлайна v1 (Tatoeba + MLP) и моделей Visual TriKD v2</p>
      <div class="legend">{legend_html}</div>
      <svg viewBox="0 0 {w} {h}" width="100%" height="{h}">{"".join(svg)}</svg>
    </div>
  </div>
</body>
</html>"""
    _render_html_png(html, OUT_DIR / "readme_xtd10_9langs_dark.png", 1220, 488)


def build_pareto_dark() -> None:
    w, h = 1140, 380
    pad_l, pad_r, pad_t, pad_b = 58, 36, 26, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    min_x, max_x = math.log10(20.0), math.log10(340.0)
    min_y, max_y = -6.0, 66.0

    def tx(mb: float) -> float:
        return pad_l + ((math.log10(mb) - min_x) / (max_x - min_x)) * pw

    def ty(r1: float) -> float:
        return pad_t + ph - ((r1 - min_y) / (max_y - min_y)) * ph

    svg: list[str] = []
    # Play budgets background bands
    x_30 = tx(30.0)
    x_150 = tx(150.0)
    svg.append(f'<rect x="{pad_l}" y="{pad_t}" width="{x_30 - pad_l:.1f}" height="{ph}" fill="#3fb950" fill-opacity="0.06" />')
    svg.append(f'<rect x="{x_30:.1f}" y="{pad_t}" width="{x_150 - x_30:.1f}" height="{ph}" fill="#58a6ff" fill-opacity="0.05" />')
    svg.append(f'<rect x="{x_150:.1f}" y="{pad_t}" width="{w - pad_r - x_150:.1f}" height="{ph}" fill="#f85149" fill-opacity="0.06" />')

    for x_b, lbl, col in [(30.0, "до 30 МБ (Instant APK)", "#3fb950"), (150.0, "до 150 МБ (Google Play AAB)", "#58a6ff")]:
        xb = tx(x_b)
        svg.append(f'<line x1="{xb:.1f}" y1="{pad_t}" x2="{xb:.1f}" y2="{pad_t + ph}" stroke="{col}" stroke-dasharray="5,4" stroke-opacity="0.6" />')
        svg.append(f'<text x="{xb - 8:.1f}" y="{pad_t + 18}" text-anchor="end" fill="{col}" font-size="11" font-weight="600">{lbl}</text>')

    for yv in [0, 10, 20, 30, 40, 50, 60]:
        yy = ty(yv)
        svg.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3" />')
        svg.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#8b949e" font-size="11">{yv}%</text>')

    for xv in [25, 30, 50, 100, 150, 250, 300]:
        xx = tx(xv)
        svg.append(f'<text x="{xx:.1f}" y="{h - 22}" text-anchor="middle" fill="#8b949e" font-size="11">{xv} МБ</text>')
    svg.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="#6e7681" font-size="11.5">Размер весов на диске (МБ, логарифмическая шкала)</text>')

    # Pareto curve connecting Tier 1 -> Tier 2 Multi-EU
    p1 = (tx(28.1), ty(48.8))
    p3 = (tx(112.9), ty(53.0))
    svg.append(f'<polyline fill="none" stroke="#a371f7" stroke-width="2.2" stroke-dasharray="6,4" points="{p1[0]:.1f},{p1[1]:.1f} {p3[0]:.1f},{p3[1]:.1f}" />')

    points = [
        (28.1, 48.8, "#3fb950", 11, "v2 ruBERT-tiny2 (INT8)", "28.1 МБ · 48.8% RU · 2–4 мс (Redmi Note 10S)", 16, 26, "start"),
        (112.9, 53.0, "#a371f7", 13, "v2 MiniLM Multi-EU (INT8 SOTA)", "112.9 МБ · 53.0% RU · 4–8 мс (Парето-оптимум)", -16, -24, "end"),
        (112.9, 52.6, "#58a6ff", 9, "v2 MiniLM Bilingual (INT8)", "112.9 МБ · 52.6% RU · 4–8 мс", 16, 24, "start"),
        (265.8, 49.4, "#f778ba", 12, "v2 XLM-RoBERTa-base (INT8)", "265.8 МБ · 49.4% RU · 8–15 мс", -16, -22, "end"),
        (282.0, 0.4, "#f85149", 12, "Legacy (ML Kit + CLIP TFLite)", "282.0 МБ · 0.4% RU · ~2.7 с", -18, -10, "end"),
    ]
    for mb, r1, col, rad, title, desc, dx, dy, anchor in points:
        cx, cy = tx(mb), ty(r1)
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" fill-opacity="0.88" stroke="#f0f6fc" stroke-width="1.5" />')
        svg.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" fill="#f0f6fc" font-size="12" font-weight="700">{title}</text>')
        svg.append(f'<text x="{cx + dx:.1f}" y="{cy + dy + 15:.1f}" text-anchor="{anchor}" fill="#8b949e" font-size="11">{desc}</text>')

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head><meta charset="UTF-8" /><style>{BASE_CSS}</style></head>
<body>
  <div class="frame">
    <div class="card">
      <h2 class="title">Парето-оптимум для Android: точность (RU Recall@1) vs размер INT8 и задержка на Redmi Note 10S</h2>
      <p class="sub">Сопоставление квантованных моделей ONNX INT8 и старого пайплайна Google ML Kit + CLIP TFLite</p>
      <svg viewBox="0 0 {w} {h}" width="100%" height="{h}">{"".join(svg)}</svg>
    </div>
  </div>
</body>
</html>"""
    _render_html_png(html, OUT_DIR / "readme_pareto_android_dark.png", 1220, 486)


def main() -> int:
    build_hero_kpi_curves()
    build_xtd10_dark()
    build_pareto_dark()
    for name in ["readme_kpi_curves_dark.png", "readme_xtd10_9langs_dark.png", "readme_pareto_android_dark.png"]:
        p = OUT_DIR / name
        print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
