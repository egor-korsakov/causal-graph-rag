# Causal Graph ODE RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 62 passed](https://img.shields.io/badge/tests-62%20passed-brightgreen.svg)]()
[![English README](https://img.shields.io/badge/docs-English-blue.svg)](README.md)

[Read documentation in English](README.md)

**Causal Graph ODE RAG** — исследовательский Python-фреймворк для поиска первопричин и фильтрации контекста в системах Retrieval-Augmented Generation (RAG). Вместо ранжирования фрагментов только по косинусному сходству или разбиения графа на ненаправленные сообщества поиск моделируется как непрерывная обратная диффузия на ориентированном каузальном графе знаний.

![Динамика обратной причинной диффузии и закон сохранения](figures/ru/fig1_diffusion_dynamics.png)

---

## 1. Краткое описание метода

Классический векторный RAG ранжирует текстовые чанки по косинусному сходству с запросом. На вопросах о причинах сбоев или архитектурных преимуществ это часто приводит к захвату поверхностных описаний симптомов и терминологического шума, тогда как первопричина сформулирована другими словами. Методы ненаправленного GraphRAG (локальный 2-hop поиск или кластеризация Лувена) теряют направление причинных стрелок, из-за чего релевантность симметрично растекается в побочные следствия и соседние узлы.

В проекте поиск формулируется как непрерывная динамическая система, распространяющаяся строго против ориентированных рёбер причинности (`причина -> следствие`):

### 1.1. Ориентированный граф и матрица смежности

На взвешенном графе $G = (V, E)$ матрица $A$ хранит веса направленных связей $v_i \to v_j$:

$$
A_{ij} = \begin{cases} w_{ij}, & \text{если } (v_i \to v_j) \in E \\ 0, & \text{иначе} \end{cases}
$$

### 1.2. Ориентированный лапласиан и задача Коши

Через диагональную матрицу входящих степеней $D$ (суммы по столбцам $A$) обратный оператор диффузии $L = D - A$ переносит начальный импульс из узла-симптома в сторону его первопричин:

$$
\begin{cases} \frac{d\mathbf{x}(t)}{dt} = -\kappa \mathbf{L} \mathbf{x}(t) \\ \mathbf{x}(0) = \mathbf{x}_0 \end{cases}
$$

Здесь $\kappa > 0$ — коэффициент проводимости, а суммарный начальный импульс равен `1.0`. Поскольку сумма элементов каждого столбца $L$ равна нулю ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), полная масса активации строго сохраняется ($\sum_i x_i(t) = 1$), а по теореме о кругах Гершгорина все собственные значения лежат в полуплоскости $\operatorname{Re}(\lambda) \ge 0$, гарантируя устойчивость по Ляпунову. Семантические дистракторы без ориентированного пути к симптому остаются на нулевой активации ($x(t) \equiv 0$).

### 1.3. Подпространства Крылова и интегральная энергия

Для масштабируемости решение вычисляется без явного обращения матриц через разреженную проекцию Крылова (`scipy.sparse.linalg.expm_multiply`), а узлы ранжируются по накопленной энергии:

$$
E_i = \int_0^{T} x_i(t) \, dt
$$

### 1.4. Нейросетевое расширение (Neural Graph ODE)

Для учёта нелинейных взаимодействий признаков модуль [`causal_rag/neural_ode.py`](causal_rag/neural_ode.py) дополняет линейную диффузию обучаемым полем дрейфа и якорным источником в духе GRAND++ с интегрированием через `torchdiffeq`:

$$
\frac{d\mathbf{H}(\tau)}{d\tau} = -\kappa \mathbf{L}_c \mathbf{H}(\tau) + F_\theta(\mathbf{H}(\tau), \mathbf{A}_c, \mathbf{q}, \tau) + \mathbf{S}_q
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

Результаты прогона `DatasetEvaluator.from_cache("causal_rag_transformer_cache.pkl")` с `include_neural=True` на 16 аннотированных многошаговых каузальных вопросах (`python examples/log_retrieval_context_traces.py`):

| Метод | Recall@6 (%) | Precision@6 (%) | MRR | Hit@6 (%) | Среднее время (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 13.0 ± 20.2 | 5.2 ± 7.7 | 0.127 ± 0.252 | 31.2% | 0.03 ± 0.01 |
| **Local GraphRAG (2-hop)** | 21.9 ± 25.5 | 8.3 ± 10.2 | 0.297 ± 0.387 | 43.8% | 2.58 ± 1.26 |
| **Louvain GraphRAG** | 24.9 ± 23.7 | 11.5 ± 11.4 | 0.349 ± 0.373 | 56.2% | 14.20 ± 2.97 |
| **Linear Causal ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | 0.690 ± 0.379 | **87.5%** | 33.60 ± 7.12 |
| **Neural Graph ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | **0.716 ± 0.388** | **87.5%** | 141.79 ± 27.70 |

### Стресс-тест на шум и оценка качества генерации (RAGAS)

![Парето-фронтир и устойчивость к семантическим дистракторам](figures/ru/fig2_retrieval_benchmarks.png)

Дополнительные эксперименты в [`examples/`](examples):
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
├── tests/                     # Модульные и интеграционные тесты (62 теста)
└── run_visualizer.py          # Запуск веб-визуализатора
```

---

## 6. Тестирование

```bash
pytest -v
```

Все **62 теста** (12 модулей) проверяют:
- Алгебраические свойства ориентированного лапласиана ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), сохранение потока и массы активации на траектории.
- Согласованность крыловской проекции (`expm_multiply`) с плотной матричной экспонентой.
- Траектории и обратное распространение градиентов для Neural Graph ODE (`rk4`, `dopri5`), устойчивость при наличии якоря GRAND++.
- Парсинг PDF (`mineru` и `pymupdf`), контекстное чанкование с хлебными крошками, извлечение JSON и слияние сущностей.
- Сравнительные бенчмарки, парсер метрик RAGAS, локализацию, API веб-интерфейса, фасад `CausalGraphRAG` и генерацию графиков.

---

## 7. Лицензия

Проект распространяется под лицензией [MIT](https://opensource.org/licenses/MIT).
