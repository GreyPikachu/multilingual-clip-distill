#!/usr/bin/env python3
"""Generate an offline-first, zero-emoji interactive HTML dashboard for Visual TriKD v2.

Outputs:
  - `reports/recall_interactive_dashboard.html`
  - `01_Материалы_для_сдачи/Интерактивный_дашборд_результатов.html`
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = REPORTS_DIR / "data"
OUTPUT_HTML = REPORTS_DIR / "recall_interactive_dashboard.html"
SUBMISSION_HTML = PROJECT_ROOT / "01_Материалы_для_сдачи" / "Интерактивный_дашборд_результатов.html"

LANGUAGES = [
    {"code": "en", "name": "Английский"},
    {"code": "ru", "name": "Русский"},
    {"code": "be", "name": "Белорусский"},
    {"code": "it", "name": "Итальянский"},
    {"code": "es", "name": "Испанский"},
    {"code": "pl", "name": "Польский"},
    {"code": "zh", "name": "Китайский"},
    {"code": "tr", "name": "Турецкий"},
    {"code": "ko", "name": "Корейский"},
]

XTD10_MODELS = [
    {
        "id": "teacher_clip",
        "name": "Teacher CLIP ViT-B/32",
        "params": "151M",
        "color": "#64748b",
        "fp32": {"en": 53.9, "ru": 0.4, "be": 0.3, "it": 10.1, "es": 16.9, "pl": 2.2, "zh": 1.2, "tr": 1.1, "ko": 0.3},
        "int8": None,
    },
    {
        "id": "v1_rubert",
        "name": "v1 ruBERT-tiny2 (Tatoeba)",
        "params": "29M",
        "color": "#f43f5e",
        "fp32": {"en": 2.4, "ru": 1.8, "be": 0.1, "it": 0.2, "es": 0.3, "pl": 0.1, "zh": 0.0, "tr": 0.2, "ko": 0.0},
        "int8": None,
    },
    {
        "id": "v2_rubert",
        "name": "v2 ruBERT-tiny2",
        "params": "29.4M",
        "color": "#10b981",
        "fp32": {"en": 58.5, "ru": 48.9, "be": 6.5, "it": 3.2, "es": 1.5, "pl": 1.4, "zh": 0.1, "tr": 0.3, "ko": 0.2},
        "int8": {"en": 58.6, "ru": 48.8, "be": 6.6, "it": 3.1, "es": 1.5, "pl": 1.4, "zh": 0.1, "tr": 0.3, "ko": 0.2},
    },
    {
        "id": "v2_minilm_bil",
        "name": "v2 MiniLM-L12 Bilingual",
        "params": "117.7M",
        "color": "#0284c7",
        "fp32": {"en": 60.1, "ru": 52.7, "be": 27.4, "it": 49.4, "es": 50.6, "pl": 51.7, "zh": 54.0, "tr": 47.2, "ko": 43.2},
        "int8": {"en": 59.3, "ru": 52.6, "be": 26.3, "it": 48.8, "es": 49.5, "pl": 50.7, "zh": 52.9, "tr": 46.1, "ko": 42.1},
    },
    {
        "id": "v2_minilm_multi",
        "name": "v2 MiniLM-L12 Multi-EU (SOTA)",
        "params": "117.7M",
        "color": "#6366f1",
        "fp32": {"en": 60.8, "ru": 54.1, "be": 28.5, "it": 56.8, "es": 51.9, "pl": 53.6, "zh": 56.0, "tr": 47.6, "ko": 45.3},
        "int8": {"en": 59.8, "ru": 53.0, "be": 27.7, "it": 55.6, "es": 50.9, "pl": 52.4, "zh": 55.0, "tr": 46.5, "ko": 44.3},
    },
    {
        "id": "v2_xlmr_base",
        "name": "v2 XLM-RoBERTa-base",
        "params": "277.8M",
        "color": "#ec4899",
        "fp32": {"en": 58.7, "ru": 50.6, "be": 36.6, "it": 41.2, "es": 41.6, "pl": 46.2, "zh": 42.3, "tr": 28.4, "ko": 29.8},
        "int8": {"en": 57.1, "ru": 49.4, "be": 33.0, "it": 39.2, "es": 40.1, "pl": 44.4, "zh": 35.1, "tr": 27.1, "ko": 28.2},
    },
]

ANDROID_BENCH = [
    {
        "tier": "Legacy (ML Kit + CLIP Text TFLite)",
        "params": "151M + MLKit",
        "fp32_mb": "—",
        "int8_mb": "282.0 МБ",
        "compression": "1.00x",
        "server_cpu": "—",
        "phone_ms": "~2700 мс (~2.7 с)",
        "ru_r1": "0.4% (без пер.)",
        "status": "Превышает бюджет",
    },
    {
        "tier": "Tier 1: v2 ruBERT-tiny2 (INT8)",
        "params": "29.4M",
        "fp32_mb": "111.7 МБ",
        "int8_mb": "28.1 МБ",
        "compression": "3.98x",
        "server_cpu": "0.36 мс",
        "phone_ms": "2–4 мс",
        "ru_r1": "48.8%",
        "status": "Instant APK (< 30 МБ)",
    },
    {
        "tier": "Tier 2: v2 MiniLM Bilingual (INT8)",
        "params": "117.7M",
        "fp32_mb": "449.3 МБ",
        "int8_mb": "112.9 МБ",
        "compression": "3.98x",
        "server_cpu": "1.91 мс",
        "phone_ms": "4–8 мс",
        "ru_r1": "52.6%",
        "status": "Play Feature Delivery",
    },
    {
        "tier": "Tier 2: v2 MiniLM Multi-EU (INT8)",
        "params": "117.7M",
        "fp32_mb": "449.3 МБ",
        "int8_mb": "112.9 МБ",
        "compression": "3.98x",
        "server_cpu": "2.19 мс",
        "phone_ms": "4–8 мс",
        "ru_r1": "53.0%",
        "status": "Парето-оптимум",
    },
    {
        "tier": "Tier 3: v2 XLM-RoBERTa-base (INT8)",
        "params": "277.8M",
        "fp32_mb": "1060.2 МБ",
        "int8_mb": "265.8 МБ",
        "compression": "3.99x",
        "server_cpu": "3.73 мс",
        "phone_ms": "8–15 мс",
        "ru_r1": "49.4%",
        "status": "Уступает Парето-фронту",
    },
]

SYNERGY_DATA = [
    {"mode": "Режим 1: Билингвальный (EN + RU, 8 эп.)", "ru": "52.7%", "it": "49.4%", "zh": "54.0%", "cos_ru": "0.7545", "cos_be": "0.6890", "note": "Исходный базис"},
    {"mode": "Режим 2: Joint Multi-EU (EN + RU + IT + DE, 14 эп.)", "ru": "54.1%", "it": "56.8%", "zh": "56.0%", "cos_ru": "0.7576", "cos_be": "0.6844", "note": "Синергия (+7.4% IT, +1.4% RU)"},
    {"mode": "Режим 3: Sequential Ablation (+IT/+DE, 3 эп.)", "ru": "51.9%", "it": "54.2%", "zh": "54.4%", "cos_ru": "0.6783", "cos_be": "0.5848", "note": "Забывание (-10.1% cos RU, -15.1% BE)"},
]

GALLERY_DATA = [
    {"model": "Teacher CLIP (Baseline)", "ru": "5.0% (1/20)", "en": "90.0% (18/20)", "mix": "80.0% (16/20)", "be": "10.0% (2/20)"},
    {"model": "v2 ruBERT-tiny2 (29M)", "ru": "85.0% (17/20)", "en": "85.0% (17/20)", "mix": "80.0% (16/20)", "be": "35.0% (7/20)"},
    {"model": "v2 MiniLM Bilingual (118M)", "ru": "90.0% (18/20)", "en": "90.0% (18/20)", "mix": "85.0% (17/20)", "be": "60.0% (12/20)"},
    {"model": "v2 MiniLM Multi-EU (118M)", "ru": "90.0% (18/20)", "en": "85.0% (17/20)", "mix": "85.0% (17/20)", "be": "60.0% (12/20)"},
    {"model": "v2 XLM-RoBERTa-base (278M)", "ru": "90.0% (18/20)", "en": "90.0% (18/20)", "mix": "85.0% (17/20)", "be": "80.0% (16/20)"},
]


def _load_training_curves() -> dict[str, list[dict[str, float]]]:
    """Load real epoch-by-epoch Val Cos and Loss trajectories from `v2_checkpoints`."""
    curves: dict[str, list[dict[str, float]]] = {}
    ckpt_map = {
        "v2_rubert": ("v2_rubert_tiny2", "ruBERT-tiny2 (20 эп.)", "#10b981"),
        "v2_minilm_multi": ("v2_minilm_multi_eu", "MiniLM Multi-EU (14 эп.)", "#6366f1"),
        "v2_minilm_seq": ("v2_minilm_seq_forget", "MiniLM Seq-Forget (3 эп.)", "#f59e0b"),
        "v2_xlmr_base": ("v2_xlmr_base", "XLM-RoBERTa-base (10 эп.)", "#ec4899"),
    }
    ckpt_root = DATA_DIR / "v2_checkpoints"
    for key, (subdir, label, color) in ckpt_map.items():
        hist_file = ckpt_root / subdir / "training_history.json"
        if not hist_file.exists():
            continue
        raw = json.loads(hist_file.read_text(encoding="utf-8"))
        entries = raw.get("history") or raw.get("epoch_summaries") or raw.get("epochs") or (raw if isinstance(raw, list) else [])
        pts: list[dict[str, float]] = []
        for idx, item in enumerate(entries, start=1):
            if not isinstance(item, dict):
                continue
            pts.append(
                {
                    "epoch": float(item.get("epoch", idx)),
                    "loss": float(item.get("val_loss", item.get("train_loss", item.get("loss", 0.0)))),
                    "cos": float(item.get("val_cos_sim", item.get("val_cos", item.get("mean_cos", item.get("val_mean_cos", 0.0))))),
                    "r1": float(item.get("val_r1", item.get("val_recall_at_1", item.get("r1", 0.0)))),
                }
            )
        if pts:
            curves[key] = {"label": label, "color": color, "points": pts}  # type: ignore[assignment]
    return curves


def build_html() -> str:
    """Assemble standalone offline HTML dashboard without emojis or external CDNs."""
    curves = _load_training_curves()
    payload_json = json.dumps(
        {
            "languages": LANGUAGES,
            "xtd10_models": XTD10_MODELS,
            "android": ANDROID_BENCH,
            "synergy": SYNERGY_DATA,
            "gallery": GALLERY_DATA,
            "curves": curves,
        },
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Visual TriKD v2 — Интерактивный дашборд экспериментов</title>
  <style>
    :root {{
      --bg: #0b1020;
      --surface: #121a2e;
      --surface-2: #18233d;
      --border: #253354;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --sky: #38bdf8;
      --indigo: #6366f1;
      --emerald: #34d399;
      --amber: #f59e0b;
      --rose: #f43f5e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }}
    .container {{ max-width: 1360px; margin: 0 auto; }}
    .topbar {{
      background: linear-gradient(180deg, rgba(24,35,61,0.9), rgba(18,26,46,0.95));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 26px;
      margin-bottom: 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    .topbar h1 {{
      margin: 0 0 4px 0;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }}
    .topbar p {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .badge {{
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
    }}
    .badge.sky {{ border-color: rgba(56,189,248,0.4); color: var(--sky); }}
    .badge.emerald {{ border-color: rgba(52,211,153,0.4); color: var(--emerald); }}
    .badge.amber {{ border-color: rgba(245,158,11,0.4); color: var(--amber); }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 26px; font-weight: 700; margin: 6px 0 4px 0; color: var(--sky); }}
    .kpi-card.emerald .kpi-value {{ color: var(--emerald); }}
    .kpi-card.amber .kpi-value {{ color: var(--amber); }}
    .kpi-card.indigo .kpi-value {{ color: #a5b4fc; }}
    .kpi-sub {{ font-size: 12.5px; color: var(--muted); }}

    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 24px;
      margin-bottom: 20px;
    }}
    .panel-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }}
    .panel-head h2 {{ margin: 0; font-size: 17px; font-weight: 700; }}
    .panel-head .sub {{ font-size: 12.5px; color: var(--muted); }}

    .controls {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .btn {{
      background: var(--surface-2);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      transition: all 0.15s ease;
    }}
    .btn:hover {{ color: var(--text); border-color: var(--sky); }}
    .btn.active {{
      background: rgba(56,189,248,0.16);
      color: var(--sky);
      border-color: var(--sky);
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-bottom: 14px;
      font-size: 12.5px;
    }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; color: var(--text); }}
    .swatch {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}

    .chart-wrap {{
      width: 100%;
      overflow-x: auto;
      padding-bottom: 6px;
    }}
    svg {{ display: block; max-width: 100%; height: auto; }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 9px 11px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
      background: rgba(24,35,61,0.5);
    }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    td.best {{ color: var(--emerald); font-weight: 700; }}
    tr:hover td {{ background: rgba(56,189,248,0.04); }}

    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 20px;
    }}
    .note-box {{
      background: rgba(56,189,248,0.08);
      border-left: 3px solid var(--sky);
      padding: 10px 14px;
      border-radius: 0 8px 8px 0;
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 12px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div>
        <h1>Visual TriKD v2 — Интерактивный дашборд экспериментов</h1>
        <p>Кросс-языковая дистилляция OpenAI CLIP ViT-B/32 для автономного поиска изображений на Android</p>
      </div>
      <div class="badges">
        <span class="badge sky">XTD-10: 9 языков (1000 фото)</span>
        <span class="badge emerald">INT8 ONNX: 28.1 / 112.9 МБ</span>
        <span class="badge amber">Redmi Note 10S: 2–8 мс</span>
        <span class="badge">Modality Gap: 74.85°</span>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card emerald">
        <div class="kpi-label">Русский поиск (XTD-10 R@1)</div>
        <div class="kpi-value">54.1%</div>
        <div class="kpi-sub">рост x135 к Teacher CLIP (0.4%) и x30 к v1 (1.8%)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Размер модели (Android INT8)</div>
        <div class="kpi-value">28.1 / 112.9 МБ</div>
        <div class="kpi-sub">экономия 60%–90% против Legacy 282.0 МБ</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">Задержка на Redmi Note 10S</div>
        <div class="kpi-value">2–8 мс</div>
        <div class="kpi-sub">против ~2.7 с (ML Kit + CLIP TFLite), полностью офлайн</div>
      </div>
      <div class="kpi-card indigo">
        <div class="kpi-label">Ускорение векторного поиска</div>
        <div class="kpi-value">0.008 мс</div>
        <div class="kpi-sub">Dot Product (x10 быстрее Cosine 0.079 мс на 1000 фото)</div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div>
          <h2>Бенчмарк XTD-10 по 9 языкам (Recall@1, 1000 тестовых пар)</h2>
          <div class="sub">Интерактивное переключение точности (FP32 / INT8) и сортировки по выбранному языку</div>
        </div>
        <div class="controls" id="precision-controls">
          <button class="btn active" data-prec="fp32">FP32 (PyTorch)</button>
          <button class="btn" data-prec="int8">INT8 (ONNX Mobile)</button>
        </div>
      </div>
      <div class="legend" id="xtd10-legend"></div>
      <div class="chart-wrap">
        <svg id="xtd10-svg" viewBox="0 0 1180 340"></svg>
      </div>
      <div style="overflow-x:auto; margin-top: 14px;">
        <table id="xtd10-table"></table>
      </div>
      <div class="note-box">
        По 8 языкам лидирует sentence-ориентированная модель MiniLM-L12 Multi-EU (54.1% RU, 56.0% ZH Zero-Shot), тогда как на языках с редкой субсловной сегментацией (в частности BE) наибольшее покрытие даёт 250k-словарь XLM-RoBERTa-base (36.6% Recall@1, 80.3% Recall@10).
      </div>
    </section>

    <div class="two-col">
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2>Динамика обучения (Visual COCO v2 Val, 2500 пар)</h2>
            <div class="sub">Сходимость среднего косинуса, функции потерь и Recall@1 по эпохам</div>
          </div>
          <div class="controls" id="curve-controls">
            <button class="btn active" data-metric="cos">Val Cosine</button>
            <button class="btn" data-metric="r1">Val R@1 (%)</button>
            <button class="btn" data-metric="loss">Loss</button>
          </div>
        </div>
        <div class="legend" id="curve-legend"></div>
        <div class="chart-wrap">
          <svg id="curve-svg" viewBox="0 0 560 260"></svg>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <div>
            <h2>Синергия языков против забывания (MiniLM-L12)</h2>
            <div class="sub">Совместное обучение Joint Multi-EU vs последовательное дообучение</div>
          </div>
        </div>
        <table id="synergy-table"></table>
        <h2 style="font-size: 16px; margin: 20px 0 10px 0;">Концептуальная галерея (20 HD-фото, Top-1)</h2>
        <table id="gallery-table"></table>
      </section>
    </div>

    <section class="panel">
      <div class="panel-head">
        <div>
          <h2>Квантование INT8 ONNX и натурный замер на Xiaomi Redmi Note 10S</h2>
          <div class="sub">Сопоставление серверной задержки (1 поток CPU), размера на устройстве и реального отклика смартфона</div>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table id="android-table"></table>
      </div>
    </section>
  </div>

  <script>
    const DATA = {payload_json};
    let currentPrec = 'fp32';
    let currentCurveMetric = 'cos';

    function renderXTD10() {{
      const svg = document.getElementById('xtd10-svg');
      const legend = document.getElementById('xtd10-legend');
      const table = document.getElementById('xtd10-table');

      const models = DATA.xtd10_models.filter(m => currentPrec === 'fp32' || m.int8 !== null);
      legend.innerHTML = models.map(m =>
        `<span class="legend-item"><span class="swatch" style="background:${{m.color}}"></span>${{m.name}} (${{m.params}})</span>`
      ).join('');

      const W = 1180, H = 340, padL = 46, padR = 16, padT = 20, padB = 54;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const maxVal = 70.0;
      let parts = [];

      for (let tick = 0; tick <= 70; tick += 10) {{
        const y = padT + plotH - (tick / maxVal) * plotH;
        parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#253354" stroke-dasharray="3,3" />`);
        parts.push(`<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" fill="#94a3b8" font-size="11">${{tick}}%</text>`);
      }}

      const groupW = plotW / DATA.languages.length;
      const barW = Math.min(18, (groupW - 18) / models.length);

      DATA.languages.forEach((lang, gi) => {{
        const gx = padL + gi * groupW + (groupW - models.length * (barW + 2)) / 2;
        models.forEach((m, mi) => {{
          const src = currentPrec === 'fp32' ? m.fp32 : m.int8;
          const val = src[lang.code] || 0;
          const bh = (val / maxVal) * plotH;
          const bx = gx + mi * (barW + 2);
          const by = padT + plotH - bh;
          parts.push(`<rect x="${{bx.toFixed(1)}}" y="${{by.toFixed(1)}}" width="${{barW}}" height="${{bh.toFixed(1)}}" rx="2" fill="${{m.color}}" opacity="0.92"><title>${{m.name}} — ${{lang.code.toUpperCase()}}: ${{val.toFixed(1)}}%</title></rect>`);
          if (val >= 25) {{
            parts.push(`<text x="${{(bx + barW/2).toFixed(1)}}" y="${{(by - 4).toFixed(1)}}" text-anchor="middle" fill="#cbd5e1" font-size="8.5">${{val.toFixed(0)}}</text>`);
          }}
        }});
        const cx = padL + gi * groupW + groupW / 2;
        parts.push(`<text x="${{cx}}" y="${{H - 28}}" text-anchor="middle" fill="#f1f5f9" font-size="12" font-weight="700">${{lang.code.toUpperCase()}}</text>`);
        parts.push(`<text x="${{cx}}" y="${{H - 12}}" text-anchor="middle" fill="#94a3b8" font-size="10.5">${{lang.name}}</text>`);
      }});
      svg.innerHTML = parts.join('');

      let head = '<tr><th>Язык</th>' + models.map(m => `<th class="num">${{m.name}}</th>`).join('') + '</tr>';
      let rows = DATA.languages.map(lang => {{
        const vals = models.map(m => (currentPrec === 'fp32' ? m.fp32 : m.int8)[lang.code]);
        const bestVal = Math.max(...vals);
        const cells = vals.map(v => `<td class="num ${{v === bestVal ? 'best' : ''}}">${{v.toFixed(1)}}%</td>`).join('');
        return `<tr><td><strong>${{lang.code.toUpperCase()}}</strong> (${{lang.name}})</td>${{cells}}</tr>`;
      }}).join('');
      table.innerHTML = head + rows;
    }}

    function renderCurves() {{
      const svg = document.getElementById('curve-svg');
      const legend = document.getElementById('curve-legend');
      const entries = Object.values(DATA.curves);
      if (!entries.length) {{
        svg.innerHTML = `<text x="280" y="130" text-anchor="middle" fill="#94a3b8" font-size="13">Данные истории обучения доступны в reports/data/v2_checkpoints/</text>`;
        return;
      }}
      legend.innerHTML = entries.map(e =>
        `<span class="legend-item"><span class="swatch" style="background:${{e.color}}"></span>${{e.label}}</span>`
      ).join('');

      const W = 560, H = 260, padL = 46, padR = 16, padT = 16, padB = 34;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const maxEpoch = Math.max(...entries.flatMap(e => e.points.map(p => p.epoch)));
      const allVals = entries.flatMap(e => e.points.map(p => p[currentCurveMetric]));
      const minV = currentCurveMetric === 'cos' ? Math.max(0.5, Math.min(...allVals) - 0.02) : 0;
      const maxV = currentCurveMetric === 'cos'
        ? Math.min(0.9, Math.max(...allVals) + 0.02)
        : (currentCurveMetric === 'r1' ? Math.ceil(Math.max(...allVals) / 5) * 5 + 5 : Math.ceil(Math.max(...allVals)) + 1);
      let parts = [];

      for (let i = 0; i <= 4; i++) {{
        const v = minV + (maxV - minV) * (i / 4);
        const y = padT + plotH - (i / 4) * plotH;
        parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#253354" stroke-dasharray="3,3" />`);
        parts.push(`<text x="${{padL-6}}" y="${{y+4}}" text-anchor="end" fill="#94a3b8" font-size="10.5">${{currentCurveMetric === 'r1' ? v.toFixed(0) + '%' : v.toFixed(currentCurveMetric === 'cos' ? 2 : 1)}}</text>`);
      }}

      entries.forEach(e => {{
        const coords = e.points.map(p => {{
          const x = padL + ((p.epoch - 1) / Math.max(1, maxEpoch - 1)) * plotW;
          const y = padT + plotH - ((p[currentCurveMetric] - minV) / Math.max(1e-6, maxV - minV)) * plotH;
          return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
        }});
        parts.push(`<polyline fill="none" stroke="${{e.color}}" stroke-width="2.4" points="${{coords.join(' ')}}" />`);
        e.points.forEach(p => {{
          const x = padL + ((p.epoch - 1) / Math.max(1, maxEpoch - 1)) * plotW;
          const y = padT + plotH - ((p[currentCurveMetric] - minV) / Math.max(1e-6, maxV - minV)) * plotH;
          parts.push(`<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="3" fill="${{e.color}}" />`);
        }});
      }});
      parts.push(`<text x="${{W/2}}" y="${{H-8}}" text-anchor="middle" fill="#94a3b8" font-size="11">Эпоха обучения (1 – ${{maxEpoch}})</text>`);
      svg.innerHTML = parts.join('');
    }}

    function renderStaticTables() {{
      const syn = document.getElementById('synergy-table');
      syn.innerHTML = '<tr><th>Режим</th><th class="num">RU R@1</th><th class="num">IT R@1</th><th class="num">ZH ZS</th><th class="num">BE Cos</th><th>Итог</th></tr>' +
        DATA.synergy.map(r => `<tr><td>${{r.mode}}</td><td class="num">${{r.ru}}</td><td class="num">${{r.it}}</td><td class="num">${{r.zh}}</td><td class="num">${{r.cos_be}}</td><td>${{r.note}}</td></tr>`).join('');

      const gal = document.getElementById('gallery-table');
      gal.innerHTML = '<tr><th>Модель</th><th class="num">RU</th><th class="num">EN</th><th class="num">Code-Switch</th><th class="num">BE</th></tr>' +
        DATA.gallery.map(r => `<tr><td>${{r.model}}</td><td class="num">${{r.ru}}</td><td class="num">${{r.en}}</td><td class="num">${{r.mix}}</td><td class="num">${{r.be}}</td></tr>`).join('');

      const andr = document.getElementById('android-table');
      andr.innerHTML = '<tr><th>Модель</th><th class="num">Параметры</th><th class="num">FP32</th><th class="num">INT8</th><th class="num">Сжатие</th><th class="num">Сервер CPU</th><th class="num">Redmi Note 10S</th><th class="num">RU R@1 (INT8)</th><th>Статус</th></tr>' +
        DATA.android.map(r => `<tr><td><strong>${{r.tier}}</strong></td><td class="num">${{r.params}}</td><td class="num">${{r.fp32_mb}}</td><td class="num">${{r.int8_mb}}</td><td class="num">${{r.compression}}</td><td class="num">${{r.server_cpu}}</td><td class="num best">${{r.phone_ms}}</td><td class="num">${{r.ru_r1}}</td><td>${{r.status}}</td></tr>`).join('');
    }}

    document.getElementById('precision-controls').addEventListener('click', e => {{
      const btn = e.target.closest('button[data-prec]');
      if (!btn) return;
      currentPrec = btn.dataset.prec;
      document.querySelectorAll('#precision-controls .btn').forEach(b => b.classList.toggle('active', b === btn));
      renderXTD10();
    }});

    document.getElementById('curve-controls').addEventListener('click', e => {{
      const btn = e.target.closest('button[data-metric]');
      if (!btn) return;
      currentCurveMetric = btn.dataset.metric;
      document.querySelectorAll('#curve-controls .btn').forEach(b => b.classList.toggle('active', b === btn));
      renderCurves();
    }});

    renderXTD10();
    renderCurves();
    renderStaticTables();
  </script>
</body>
</html>
"""


def main() -> int:
    """Generate and sync Visual TriKD v2 interactive HTML dashboard."""
    html = build_html()
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    shutil.copy2(OUTPUT_HTML, SUBMISSION_HTML)
    print(f"[OK] Saved {OUTPUT_HTML} ({len(html)/1024:.1f} KB)")
    print(f"[OK] Synced {SUBMISSION_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
