# Causal Graph ODE RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 65 passed](https://img.shields.io/badge/tests-65%20passed-brightgreen.svg)]()
[![English README](https://img.shields.io/badge/docs-English-blue.svg)](README.md)

[Read documentation in English](README.md)

**Causal Graph ODE RAG** — исследовательский Python-фреймворк для поиска первопричин и фильтрации контекста в системах Retrieval-Augmented Generation (RAG). Вместо ранжирования фрагментов только по косинусному сходству или разбиения графа на ненаправленные сообщества поиск моделируется как непрерывная обратная диффузия на ориентированном каузальном графе знаний.

![Динамика обратной причинной диффузии и закон сохранения](figures/ru/fig1_diffusion_dynamics.png)

---

## 1. Краткое описание метода

Классический векторный RAG ранжирует текстовые чанки по косинусному сходству с запросом. На вопросах о причинах сбоев или архитектурных преимуществ это часто приводит к захвату поверхностных описаний симптомов и терминологического шума, тогда как первопричина сформулирована другими словами. Методы ненаправленного GraphRAG (локальный 2-hop поиск или кластеризация Лувена) теряют направление причинных стрелок, из-за чего релевантность симметрично растекается в побочные следствия и соседние узлы.

В проекте поиск формулируется как непрерывная динамическая система, распространяющаяся строго против ориентированных рёбер причинности (`причина -> следствие`):

### 1.1. Ориентированный граф и матрица смежности

На взвешенном графе $`G = (V, E)`$ матрица $`A`$ хранит веса направленных связей $`v_i \to v_j`$:

$$
A_{ij} = \begin{cases} w_{ij}, & \text{если } (v_i \to v_j) \in E \\ 0, & \text{иначе} \end{cases}
$$

### 1.2. Ориентированный лапласиан и задача Коши

Через диагональную матрицу входящих степеней $D$ (суммы по столбцам $A$) обратный оператор диффузии $L = D - A$ переносит начальный импульс из узла-симптома в сторону его первопричин:

$$
\begin{cases} \frac{d\mathbf{x}(t)}{dt} = -\kappa \mathbf{L} \mathbf{x}(t) \\ \mathbf{x}(0) = \mathbf{x}_0 \end{cases}
$$

Здесь $`\kappa > 0`$ — коэффициент проводимости, а суммарный начальный импульс равен `1.0`. Поскольку сумма элементов каждого столбца $`L`$ равна нулю ($`\mathbf{1}^T \mathbf{L} = \mathbf{0}^T`$), полная масса активации строго сохраняется ($`\sum_i x_i(t) = 1`$), а по теореме о кругах Гершгорина все собственные значения лежат в полуплоскости $`\mathrm{Re}(\lambda) \ge 0`$, гарантируя устойчивость по Ляпунову. Семантические дистракторы без ориентированного пути к симптому остаются на нулевой активации ($`x(t) \equiv 0`$).

### 1.3. Подпространства Крылова и интегральная энергия

Для масштабируемости решение вычисляется без явного обращения матриц через разреженную проекцию Крылова (`scipy.sparse.linalg.expm_multiply`), а узлы ранжируются по накопленной энергии:

$$
E_i = \int_0^{T} x_i(t) \, dt
$$

### 1.4. Нейросетевое расширение (Neural Graph ODE)

Для маршрутизации по многошаговым цепочкам с сохранением энергии модуль [`causal_rag/neural_ode.py`](causal_rag/neural_ode.py) заменяет неконтролируемый аддитивный дрейф на **консервативный лапласиан с гейтированием рёбер** $`\mathbf{L}_\theta(\mathbf{X}, \mathbf{q})`$ ($`\mathbf{1}^T \mathbf{L}_\theta = \mathbf{0}^T`$), временную модуляцию проводимости $`\kappa_\theta(\tau)`$ и якорный источник в духе GRAND++:

$$
\frac{d\mathbf{H}(\tau)}{d\tau} = -\kappa_\theta(\tau) \mathbf{L}_\theta(\mathbf{X}, \mathbf{q}) \mathbf{H}(\tau) + \alpha_{\text{source}} (\mathbf{S}_q - \mathbf{M}_{\text{seed}} \mathbf{H}(\tau))
$$

---

## 2. Установка

Клонируйте репозиторий и установите пакет в режиме разработки:

```bash
git clone https://github.com/egor-korsakov/causal-graph-rag.git
cd causal-graph-rag
pip install -e ".[dev]"
```

Доступные наборы опциональных зависимостей в [`pyproject.toml`](pyproject.toml):
- `.[web]` — FastAPI и Uvicorn для веб-визуализатора.
- `.[viz]` — графики на Matplotlib.
- `.[embeddings]` — энкодер `sentence-transformers` (при отсутствии автоматически используется облегчённый хеш-фоллбэк).
- `.[dev]` — полный набор для тестов, веб-сервера и графиков.

Для работы с LLM-экстрактором и моделью-судьёй настройте переменные окружения:

```bash
cp .env.example .env
```

---

## 3. Быстрый старт

### Поиск по предвычисленному графу знаний

Запуск обратной диффузии на графе статьи *Attention Is All You Need* (209 сущностей, 196 причинно-следственных связей):

```python
from causal_rag import CausalGraphRAG

rag = CausalGraphRAG.from_cache("causal_rag_transformer_cache.pkl")
query_emb = rag.node_embeddings[rag.node_to_id["Transformer base model"]]
solution = rag.query(query_emb)
print(rag.build_context(solution, top_k=5))
```

Либо готовый скрипт:

```bash
python examples/quickstart_demo.py
```

### Построение графа из произвольного PDF

```python
from causal_rag import CausalGraphRAG

rag = CausalGraphRAG.from_pdf("data/papers/attention_is_all_you_need.pdf", engine="auto")
```

### Интерактивный веб-визуализатор (FastAPI + Cytoscape.js)

Позволяет наглядно прокручивать непрерывное время диффузии $t \in [0, 4.0]$ с на 16 эталонных вопросах и сравнивать выдачу с Cosine RAG и GraphRAG:

```bash
python run_visualizer.py
```

После запуска интерфейс доступен по адресу `http://127.0.0.1:8000`.

---

## 4. Эксперименты и результаты

### Бенчмарк на реальном тексте (*Attention Is All You Need*, 16 запросов, Top-6)

Результаты прогона `DatasetEvaluator.from_cache("causal_rag_transformer_cache.pkl")` с `include_neural=True` и `device="cuda"` на 16 аннотированных многошаговых каузальных вопросах:

| Метод | Recall@6 (%) | Precision@6 (%) | MRR | Hit@6 (%) | Среднее время (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 13.0 ± 20.2 | 5.2 ± 7.7 | 0.127 ± 0.252 | 31.2% | 0.03 ± 0.02 |
| **Local GraphRAG (2-hop)** | 21.9 ± 25.5 | 8.3 ± 10.2 | 0.297 ± 0.387 | 43.8% | 2.97 ± 1.05 |
| **Louvain GraphRAG** | 24.9 ± 23.7 | 11.5 ± 11.4 | 0.349 ± 0.373 | 56.2% | 19.88 ± 2.98 |
| **Linear Causal ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | 0.690 ± 0.379 | **87.5%** | 48.78 ± 11.48 |
| **Neural Graph ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | **0.716 ± 0.388** | **87.5%** | 289.85 ± 170.28 |

### Реальный бенчмарк по расследованиям авиационных аварий (`NTSB`, 2008–2020, `N = 300`)

![Реальные бенчмарки: расследования NTSB, многошаговые цепочки MuSiQue/HotpotQA и E2E ответы LLM](figures/ru/fig5_real_world_benchmarks.png)

Проверка поиска «симптом/исход → цепочка событий → первопричина» на `FuzzyLabs/ntsb-accident-extraction` со строгим временным разбиением (`2008–2015`, 4,862 инцидента для построения графа `Cause -> Event -> Outcome` из `652` узлов и `2,849` рёбер; `2016`, 120 аварий для обучения `NeuralCausalODE`; `2017–2020`, `300` новых аварий для теста). Требуется определить истинную первопричину среди **505 возможных авиационных причин** только по исходу, фазе полёта и начальным наблюдениям (`python examples/run_ntsb_accident_benchmark.py --train-samples 120 --test-samples 300 --epochs 6`):

| Метод | Recall@5 (%) | Hit@5 (%) | MRR | Задержка (мс) |
| :--- | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 5.2 ± 16.3 | 11.3% | 0.045 ± 0.142 | 0.10 |
| **Louvain GraphRAG** | 1.8 ± 8.8 | 4.3% | 0.028 ± 0.145 | 108.75 |
| **Local GraphRAG (2-hop)** | 36.3 ± 32.2 | 67.3% | 0.434 ± 0.400 | 22.07 |
| **Linear Causal ODE (Softmax)** | 43.0 ± 34.7 | 72.7% | 0.598 ± 0.437 | 36.48 |
| **Neural Graph ODE (Untrained)** | 42.9 ± 34.4 | 73.0% | 0.600 ± 0.436 | 124.90 |
| **Neural Graph ODE (Trained GPU)** | **48.0 ± 36.1** | **76.3%** | **0.602 ± 0.427** | 127.17 |

При одинаковых стартовых узлах обученный консервативный `Neural Graph ODE` прибавляет **+5.0 п.п.** к `Recall@5` относительно `Linear Causal ODE` (тест Уилкоксона против Cosine: $p = 1.12 \times 10^{-33}$ по Recall, $p = 8.19 \times 10^{-39}$ по MRR).

### Открытые многошаговые бенчмарки, Ablation и End-to-End QA (`MuSiQue`, `HotpotQA`, RTX 3070)

Независимая проверка без утечки разметки проведена с эмбеддингами `all-MiniLM-L6-v2` на `cuda` (`NVIDIA GeForce RTX 3070 Laptop GPU`, `torch==2.11.0+cu128`), включая равноусловное сравнение `Linear Causal ODE (Softmax)` и сквозную генерацию ответов локальной моделью `Qwen/Qwen2.5-1.5B-Instruct` (`python examples/run_multihop_benchmarks.py --musique-train 120 --epochs 8 --musique-val 240 --hotpot-val 240 --pooled-questions 100 --e2e-llm-samples 60`):

**1. MuSiQue Validation (`N = 240` вопросов: 120 `2-hop`, 80 `3-hop`, 40 `4-hop`; по 20 абзацев, Top-5):**

| Метод | Recall@5 (%) | Precision@5 (%) | Full-Support@5 (%) | MRR | Задержка (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 61.2 ± 28.5 | 31.5 ± 14.8 | 26.2% | **0.828** | 0.02 |
| **Local GraphRAG (2-hop)** | 59.7 ± 32.5 | 30.8 ± 17.3 | 30.8% | 0.724 | 0.49 |
| **Louvain GraphRAG** | 65.1 ± 33.1 | 33.3 ± 17.4 | 39.2% | 0.815 | 2.15 |
| **Linear Causal ODE (Prop)** | 68.7 ± 31.7 | 35.9 ± 17.9 | **42.1%** | 0.743 | 31.82 |
| **Linear Causal ODE (Softmax)** | **68.9 ± 31.3** | **36.0 ± 17.8** | 41.7% | 0.787 | 32.40 |
| **Neural Graph ODE (Untrained)** | **68.9 ± 31.1** | 35.9 ± 17.7 | 41.2% | 0.797 | 87.24 |
| **Neural Graph ODE (Trained GPU)** | 67.7 ± 30.3 | 35.1 ± 16.5 | 38.3% | 0.816 | 86.34 |

И `Linear Causal ODE (Softmax)` ($p = 7.97 \times 10^{-5}$), и `Neural Graph ODE (Untrained)` ($p = 1.01 \times 10^{-4}$) статистически значимо превосходят `Cosine RAG` по `Recall@5`. На 3-шаговых цепочках (`3-hop`, `n = 80`) полное восстановление цепи вырастает с **11.2%** (`Cosine RAG`) до **35.0%** (`Linear Causal ODE (Softmax)`), а на `4-hop` (`n = 40`) — Recall@5 растёт с **46.2%** до **60.6%**.

**2. HotpotQA Distractor Validation (`N = 240` вопросов: 160 `bridge`, 80 `comparison`; по 10 абзацев, Top-4):**

| Метод | Recall@4 (%) | Precision@4 (%) | Full-Support@4 (%) | MRR | Bridge Recall@4 / Full@4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 79.8 ± 27.0 | 39.9 ± 13.5 | 62.1% | **0.877** | 75.6% / 55.0% |
| **Local GraphRAG (2-hop)** | 78.5 ± 28.3 | 39.3 ± 14.1 | 60.8% | 0.835 | 79.1% / 63.1% |
| **Louvain GraphRAG** | 79.4 ± 29.6 | 39.7 ± 14.8 | 64.2% | 0.864 | — |
| **Linear Causal ODE (Prop)** | **85.4 ± 26.1** | **42.7 ± 13.1** | **74.2%** | 0.805 | — |
| **Linear Causal ODE (Softmax)** | 84.8 ± 26.4 | 42.4 ± 13.2 | 72.9% | 0.845 | **87.5% / 79.4%** |
| **Neural Graph ODE (Untrained)** | 85.2 ± 25.8 | 42.6 ± 12.9 | 73.3% | 0.850 | — |
| **Neural Graph ODE (Trained GPU)** | 80.2 ± 28.4 | 40.1 ± 14.2 | 64.6% | 0.853 | 81.9% / 69.4% |

**3. Объединённый крупный граф и Ablation (`N = 1,892` узла, `E = 7,594` рёбер по 100 документам MuSiQue, `Q = 100`, Top-8):**

| Метод и устройство | Recall@8 (%) | Full-Support@8 (%) | MRR | Средняя задержка (мс) | Примечание |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cosine RAG** | 68.5 ± 28.9 | 42.0% | **0.794** | 0.22 | Только скалярное произведение |
| **Local GraphRAG (2-hop)** | 69.0 ± 29.8 | 44.0% | 0.723 | 51.90 | Развёртывание окрестности |
| **Linear Causal ODE (Prop)** | 69.5 ± 32.3 | 48.0% | 0.580 | 40.38 | Пропорциональный импульс |
| **Linear Causal ODE (Softmax)** | 70.5 ± 32.5 | 50.0% | 0.721 | 38.24 | Softmax-импульс на старте |
| **Neural Graph ODE (Untrained GPU)** | 70.5 ± 32.5 | 50.0% | 0.736 | 261.26 | + якорь GRAND++ |
| **Neural Graph ODE (Trained RTX 3070)** | **72.5 ± 32.7** | **54.0%** | 0.766 | **228.38** | **Ускорение 12.9× относительно CPU RK4 (`2,938` мс, n=25)** |

**4. Сквозная оценка ответов LLM (`Qwen/Qwen2.5-1.5B-Instruct` на `60` вопросах MuSiQue, Top-5 контекста):**

| Метод поиска контекста | Exact Match (%) | Token F1 (%) | Contains Answer (%) |
| :--- | :---: | :---: | :---: |
| **Cosine RAG** | 16.7% | 26.8% | 21.7% |
| **Local GraphRAG (2-hop)** | 25.0% | 34.1% | 26.7% |
| **Linear Causal ODE (Softmax)** | **28.3%** | **35.1%** | **30.0%** |
| **Neural Graph ODE (Trained GPU)** | 25.0% | 33.0% | 26.7% |

### Стресс-тест на шум и оценка качества генерации (RAGAS)

![Парето-фронтир и устойчивость к семантическим дистракторам](figures/ru/fig2_retrieval_benchmarks.png)

Дополнительные эксперименты в [`examples/`](examples):
- `python examples/run_ntsb_accident_benchmark.py` — реальный Root Cause Analysis авиационных аварий (`Cause -> Event -> Outcome`) на датасете `FuzzyLabs/ntsb-accident-extraction`.
- `python examples/run_multihop_benchmarks.py` — многошаговые бенчмарки, равноусловный ablation, масштабирование на GPU и E2E Qwen QA на `bdsaglam/musique` и `hotpotqa/hotpot_qa`.
- `python examples/run_benchmark.py` — синтетический граф на 1000 узлов с семантическими дистракторами (сравнение Naive Cosine RAG, Local GraphRAG, Louvain GraphRAG, Linear Causal ODE и Neural Graph ODE).
- `python examples/run_ragas_evaluation.py` — автоматическая оценка ответов по метрикам RAGAS и каузальной полноте с помощью LLM-судьи (`oss-120b` или другой OpenAI-совместимой модели).
- `python examples/generate_publication_figures.py` — перегенерация графиков в [`figures/`](figures).

---

## 5. Структура репозитория

```text
causal-graph-rag/
├── causal_rag/
│   ├── __init__.py            # Фасад CausalGraphRAG и ленивый экспорт графиков
│   ├── parser.py              # Парсинг PDF (MinerU 4.0 / PyMuPDF) и контекстное чанкование
│   ├── extractor.py           # Извлечение каузальных триплетов через LLM и слияние синонимов
│   ├── laplacian.py           # Построение лапласиана L = D - A, спектр и закон сохранения
│   ├── ode_solver.py          # Крыловский решатель задачи Коши и интегральная энергия
│   ├── neural_ode.py          # Neural Graph ODE с якорным источником GRAND++
│   ├── dataset.py             # 16 двуязычных каузальных запросов по статье Transformer
│   ├── dataset_evaluator.py   # Сравнительный оценщик всех парадигм поиска
│   ├── benchmarks.py          # Генератор синтетических графов и бенчмарк-методы
│   ├── evaluator.py           # Оценка RAGAS и LLM-as-a-Judge
│   ├── context_logger.py      # Экспорт трассировок контекста и HTML/Markdown-отчётов
│   ├── localization.py        # Загрузчик EN/RU-локализации (.resx)
│   └── visualizer.py          # Генератор графиков (PDF/PNG)
├── web/                       # Веб-приложение FastAPI + Cytoscape.js
├── localization/              # Файлы локализации EN/RU
├── data/papers/               # Исходные PDF-документы
├── examples/                  # Демонстрационные и исследовательские скрипты
├── tests/                     # Модульные и интеграционные тесты (65 тестов)
└── run_visualizer.py          # Запуск веб-визуализатора
```

---

## 6. Тестирование

```bash
pytest -v
```

Все **65 тестов** (12 модулей) проверяют:
- Алгебраические свойства ориентированного лапласиана ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), сохранение потока и массы активации на траектории.
- Согласованность крыловской проекции (`expm_multiply`) с плотной матричной экспонентой.
- Траектории и обратное распространение градиентов для Neural Graph ODE (`rk4`, `dopri5`), устойчивость при наличии якоря GRAND++.
- Парсинг PDF (`mineru` и `pymupdf`), контекстное чанкование с хлебными крошками, извлечение JSON и слияние сущностей.
- Сравнительные бенчмарки, парсер метрик RAGAS, локализацию, API веб-интерфейса, фасад `CausalGraphRAG` и генерацию графиков.

---

## 7. Лицензия

Проект распространяется под лицензией [MIT](https://opensource.org/licenses/MIT).
