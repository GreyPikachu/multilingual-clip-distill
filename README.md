<div align="center">

<h1>multilingual-clip-distill</h1>

<p><strong>Мультиязычная дистилляция компактных текстовых энкодеров CLIP для автономного поиска изображений</strong></p>

<p><em>Cross-lingual Visual TriKD v2 distillation of compact INT8 text encoders aligned to the OpenAI CLIP ViT-B/32 embedding space</em></p>

<p>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-INT8-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX INT8" />
  <a href="https://huggingface.co/GrayPikachu/multilingual-clip-distill"><img src="https://img.shields.io/badge/Hugging_Face-Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  <img src="https://img.shields.io/badge/XTD--10-9_Languages-10B981?style=flat-square" alt="XTD-10 9 Languages" />
  <img src="https://img.shields.io/badge/Xiaomi_Redmi_Note_10S-2--8_ms-F59E0B?style=flat-square&logo=android&logoColor=white" alt="Android Latency" />
  <img src="https://img.shields.io/badge/Zero_Cloud-Offline-1E293B?style=flat-square" alt="Offline" />
</p>

<p>
  <a href="https://huggingface.co/GrayPikachu/multilingual-clip-distill">Веса моделей (Hugging Face)</a> ·
  <a href="reports/academic_final_report.pdf">Отчёт (PDF, 19 стр.)</a> ·
  <a href="reports/recall_interactive_dashboard.html">Интерактивный дашборд</a> ·
  <a href="#архитектура-обучения-visual-trikd-v2">Архитектура</a> ·
  <a href="#бенчмарк-xtd-10-по-9-языкам">Бенчмарк XTD-10</a> ·
  <a href="#производительность-на-android">Скорость на Android</a> ·
  <a href="#воспроизведение">Воспроизведение</a>
</p>

<br />

<img src="reports/diagrams/readme_kpi_curves_dark.png" width="100%" alt="Visual TriKD v2 KPI Summary and Convergence Curves" />

</div>

---

## О проекте и материалах

Проект выполнен в рамках дисциплины «Основы машинного обучения» (БГУИР, 5 семестр) для задачи офлайн-поиска фотографий в мобильном приложении **Recall**. Метод **Visual TriKD v2** заменяет тяжёлую связку Google ML Kit + CLIP TFLite (`282 МБ`, `~2.7 с`) на компактные мультиязычные INT8-энкодеры размером от `28.1 МБ`, выполняющие поиск по галерее за `2–8 мс` полностью на устройстве.

| Материал | Назначение | Ссылка |
| :--- | :--- | :--- |
| **Веса моделей (Hugging Face)** | Готовые веса `ONNX INT8`, `ONNX FP32`, `PyTorch .pt` и токенизаторы для 3 моделей | [GrayPikachu/multilingual-clip-distill](https://huggingface.co/GrayPikachu/multilingual-clip-distill) |
| **Финальный академический отчёт** | Подробный разбор ошибок v1, вывода Modality Gap, абляций и выводов (19 стр.) | [academic_final_report.pdf](reports/academic_final_report.pdf) · [Markdown](reports/academic_final_report.md) |
| **Интерактивный дашборд** | Офлайн HTML-отчёт с переключением FP32/INT8 и кривыми обучения | [recall_interactive_dashboard.html](reports/recall_interactive_dashboard.html) |
| **Исходный код пайплайна** | Модели `RecallStudent`, лосс `UnifiedTriKDLoss`, обучение, eval XTD-10, ONNX | [src/](src/) |
| **Скрипты абляций и графиков** | Сравнение архитектур, абляция 4 функций потерь, генерация графиков | [scripts/](scripts/) · [reports/scripts/](reports/scripts/) |
| **Тест-сет XTD-10 и галерея** | Параллельный корпус `EN / RU / BE` на 1000 сцен и 20 эталонных HD-фото | [xtd10_en_ru_be_1000.tsv](data/xtd10/xtd10_en_ru_be_1000.tsv) · [benchmark_gallery/](data/benchmark_gallery/) |
| **Автотесты пайплайна** | Проверка архитектуры, аугментаций, квантования ONNX и метрик | [tests/](tests/) |

---

## Архитектура обучения Visual TriKD v2

Ранний подход на случайном текстовом корпусе Tatoeba с нелинейной головой MLP (`1.8%` Recall@1 на русском языке) проваливался из-за **Modality Gap (`74.85°`)** между текстовым и визуальным конусами CLIP. В версии **Visual TriKD v2** данные переводятся в визуально заземлённый корпус **MS COCO**, MLP заменяется на одиночную **линейную проекцию** с сохранением геометрии предобученного трансформера, а обучение опирается на 4 согласованных слагаемых потерь (InfoNCE против очереди `FIFO K = 4096` изображений, выравнивание матриц сходства батча `CRD`, прямую дистилляцию `FD` и кросс-языковую консистентность `TTC`).

```mermaid
flowchart LR
    Batch["Батч MS COCO (B = 64)<br/>Фото I + Подписи EN / RU / IT / DE / MIX"] --> TV["Учитель CLIP ViT-B/32 Vision<br/>(Заморожен, FP16 -> v)"]
    Batch --> TT["Учитель CLIP ViT-B/32 Text<br/>(Заморожен, FP16 -> t_EN)"]
    Batch --> ST["Студент RecallStudent<br/>Backbone + MeanPool + Linear(512) -> z_S"]

    TV --> FIFO["FIFO-очереди признаков<br/>(K = 4096 векторов)"]
    TT --> FIFO

    FIFO --> L1["L_ICL: симметричный InfoNCE<br/>(Студент <-> Фото)"]
    FIFO --> L2["L_CRD: KL-выравнивание отношений<br/>(структура матрицы батча)"]
    TT --> L3["L_FD: геометрическая дистилляция<br/>(Cosine + L2 к Учителю)"]
    ST --> L1
    ST --> L2
    ST --> L3
    ST --> L4["L_TTC: кросс-языковой контраст<br/>(EN / RU / IT / DE / MIX)"]
```

Итоговая целевая функция объединяет четыре силы с весами `w_ICL = 1.0`, `w_CRD = 1.0`, `w_FD = 0.25` и `w_TTC = 0.5`:

$$
\mathcal{L}_{\text{TriKD}} = w_{\text{ICL}} \cdot \mathcal{L}_{\text{ICL}} + w_{\text{CRD}} \cdot \mathcal{L}_{\text{CRD}} + w_{\text{FD}} \cdot \mathcal{L}_{\text{FD}} + w_{\text{TTC}} \cdot \mathcal{L}_{\text{TTC}}
$$

---

## Бенчмарк XTD-10 по 9 языкам

Оценка выполнена на расширенном мультиязычном бенчмарке **XTD-10** (`1000` пар изображение–подпись на 9 языках: 8 базовых языков бенчмарка и дополнительно добавленный **BE**).

<div align="center">
  <img src="reports/diagrams/readme_xtd10_9langs_dark.png" width="100%" alt="XTD-10 9 Languages Recall@1 Dark Chart" />
</div>

<br />

| Модель | Параметры | EN | RU | BE | ZH (Zero-Shot) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Teacher CLIP ViT-B/32 | 151M | 53.9% | 0.4% | 0.3% | 1.2% |
| v1 ruBERT-tiny2 (Tatoeba + MLP) | 29M | 2.4% | 1.8% | 0.1% | 0.0% |
| **v2 ruBERT-tiny2** | **29.4M** | 58.5% | 48.9% | 6.5% | 0.1% |
| **v2 MiniLM-L12 Bilingual** | 117.7M | 60.1% | 52.7% | 27.4% | 54.0% |
| **v2 MiniLM-L12 Multi-EU** | **117.7M** | **60.8%** | **54.1%** | 28.5% | **56.0%** |
| **v2 XLM-RoBERTa-base** | 277.8M | 58.7% | 50.6% | **36.6%** | 42.3% |

Полные значения по всем 9 языкам (включая `IT`, `ES`, `PL`, `TR`, `KO`) показаны на графике выше и в [интерактивном дашборде](reports/recall_interactive_dashboard.html). После динамического квантования **INT8 ONNX** веса сжимаются в **3.98x**, а просадка на XTD-10 составляет от `0.1` до `1.1` п.п.: `v2 ruBERT-tiny2 INT8` сохраняет `48.8%` на RU, а `v2 MiniLM Multi-EU INT8` — `53.0%` на RU и `55.0%` на ZH.

---

## Производительность на Android

Натурные замеры выполнены на смартфоне **Xiaomi Redmi Note 10S** (MediaTek Helio G95) и однопоточном серверном CPU в сравнении со старым пайплайном приложения Recall (`Google ML Kit Translate + CLIP Text TFLite`).

| Конфигурация | Размер INT8 | Сжатие | Задержка CPU (1 поток) | Отклик на Redmi Note 10S | RU Recall@1 (INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Legacy (ML Kit + CLIP TFLite) | 282.0 МБ | 1.00x | — | ~2.7 с | 0.4% |
| **Tier 1: v2 ruBERT-tiny2 (INT8)** | **28.1 МБ** | **3.98x** | **0.36 мс** | **2–4 мс** | 48.8% |
| Tier 2: v2 MiniLM Bilingual (INT8) | 112.9 МБ | 3.98x | 1.91 мс | 4–8 мс | 52.6% |
| **Tier 2: v2 MiniLM Multi-EU (INT8)** | **112.9 МБ** | **3.98x** | **2.19 мс** | **4–8 мс** | **53.0%** |
| Tier 3: v2 XLM-RoBERTa-base (INT8) | 265.8 МБ | 3.99x | 3.73 мс | 8–15 мс | 49.4% |

<br />

<div align="center">
  <img src="reports/diagrams/readme_pareto_android_dark.png" width="100%" alt="Android Pareto Frontier Accuracy vs Memory Dark Chart" />
</div>

---

## Воспроизведение

```bash
# 1. Установка зависимостей
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Подготовка визуально-ориентированного датасета (MS COCO)
python3 src/prepare_visual_coco.py

# 3. Запуск дистилляции Visual TriKD v2 (на примере MiniLM-L12)
python3 src/train_distillation.py \
  --backbone sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --head-type linear --epochs 14

# 4. Мультиязычная оценка XTD-10 по 9 языкам (FP32 / INT8 ONNX)
python3 src/eval_xtd10.py --checkpoint checkpoints/best.pt --include-be

# 5. Экспорт в ONNX FP32 и динамическое квантование INT8 + замер задержки
python3 src/export_onnx.py --model-path checkpoints/best.pt --head-type linear

# 6. Запуск автотестов
pytest tests/
```

---

## Структура репозитория

```text
multilingual-clip-distill/
├── README.md                                  # Обзор и ключевые результаты проекта
├── requirements.txt                           # Зависимости Python
├── src/
│   ├── student_model.py                       # RecallStudent (Linear/MLP), UnifiedTriKDLoss
│   ├── prepare_visual_coco.py                 # Визуальный корпус и аугментации Code-Switching
│   ├── train_distillation.py                  # Цикл дистилляции Visual TriKD v2
│   ├── epoch_evaluator.py                     # Анизотропия, стресс-тест, HD-галерея
│   ├── eval_xtd10.py                          # Оценка XTD-10 (9 языков, FP32 / INT8)
│   ├── export_onnx.py                         # Экспорт ONNX и квантование INT8
│   ├── benchmark_metrics.py                   # Сравнение Cosine, Dot, L2, L1
│   ├── extract_teacher_embeddings.py          # Предрасчет эмбеддингов CLIP ViT-B/32
│   ├── prepare_dataset.py                     # Базовый генератор пар Tatoeba v1
│   └── healthcheck.py                         # Проверка готовности окружения
├── scripts/
│   ├── run_arch_comparison.py                 # Сравнительные прогоны архитектур v1/v2
│   └── run_loss_ablation.py                   # Абляция 4 функций потерь
├── data/
│   ├── xtd10/                                 # Параллельные подписи EN/RU/BE для 1000 сцен
│   └── benchmark_gallery/                     # 20 эталонных HD-фотографий галереи
├── reports/
│   ├── academic_final_report.pdf              # Финальный академический отчёт (19 стр.)
│   ├── academic_final_report.md               # Исходник отчёта в Markdown
│   ├── recall_interactive_dashboard.html      # Интерактивный офлайн HTML-дашборд
│   ├── diagrams/                              # Тёмные визуалы README и векторные схемы
│   ├── plots/                                 # Графики обучения, XTD-10, Парето, Modality Gap
│   ├── data/                                  # JSON/MD-логи экспериментов и эпох v2
│   └── scripts/                               # Генераторы графиков, README-визуалов и дашборда
├── experiments/                               # Логи ранних прогонов v1 (архитектуры и лоссы)
└── tests/                                     # Набор автотестов ML-пайплайна (pytest)
```
