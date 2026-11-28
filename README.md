# Causal Graph ODE RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 62 passed](https://img.shields.io/badge/tests-62%20passed-brightgreen.svg)]()
[![Russian README](https://img.shields.io/badge/docs-Русский-orange.svg)](README_RU.md)

[Читать документацию на русском языке](README_RU.md)

**Causal Graph ODE RAG** is a Python research framework for root-cause retrieval and context filtering in Retrieval-Augmented Generation (RAG). Instead of ranking chunks purely by vector similarity or partitioning graphs into undirected communities, it models retrieval as continuous backward heat diffusion over a directed causal knowledge graph.

![Backward causal diffusion dynamics and mass conservation](figures/fig1_diffusion_dynamics.png)

---

## 1. Method Overview

Standard vector RAG ranks chunks by cosine similarity with the query, which frequently retrieves surface symptoms or terminology distractors while missing root causes expressed in different wording. Undirected GraphRAG methods (local multi-hop neighborhoods or Louvain community clustering) erase causal directionality, allowing relevance to spill symmetrically into downstream effects and unrelated neighbors.

This framework formulates retrieval as a continuous-time dynamical system driven backwards against directed causal edges (`cause -> effect`):

### 1.1. Directed Causal Graph & Adjacency

Given a weighted causal graph $G = (V, E)$, matrix $A$ stores causal link strengths where entry $(i, j)$ encodes edge weight $w$ for $v_i \to v_j$:

$$
A_{ij} = \begin{cases} w_{ij}, & \text{if } (v_i \to v_j) \in E \\ 0, & \text{otherwise} \end{cases}
$$

### 1.2. Reverse Causal Laplacian & Cauchy Problem

Using the diagonal in-degree matrix $D$ (column sums of $A$), the reverse diffusion operator $L = D - A$ propagates initial query impulse backwards from symptoms to causes:

$$
\begin{cases} \frac{d\mathbf{x}(t)}{dt} = -\kappa \mathbf{L} \mathbf{x}(t) \\ \mathbf{x}(0) = \mathbf{x}_0 \end{cases}
$$

Here $\kappa > 0$ controls diffusion speed, and the initial impulse sums to `1.0` over seed symptom entities. Because every column sum of $L$ is zero ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), total activation mass is conserved identically ($\sum_i x_i(t) = 1$) across all time, while Gershgorin's disc theorem guarantees dissipative Lyapunov stability ($\operatorname{Re}(\lambda) \ge 0$). Isolated distractor nodes without a directed path into the symptom strictly remain at zero activation ($x(t) \equiv 0$).

### 1.3. Krylov Subspace Integration & Causal Energy

Rather than forming dense $N \times N$ matrix exponentials, the solver evaluates continuous states via sparse Krylov projection (`scipy.sparse.linalg.expm_multiply`) and ranks entities by accumulated causal energy:

$$
E_i = \int_0^{T} x_i(t) \, dt
$$

### 1.4. Neural Graph ODE Extension

For non-linear latent interactions, [`causal_rag/neural_ode.py`](causal_rag/neural_ode.py) extends linear diffusion with a trainable neural drift field and a GRAND++-inspired query source anchor integrated via `torchdiffeq`:

$$
\frac{d\mathbf{H}(\tau)}{d\tau} = -\kappa \mathbf{L}_c \mathbf{H}(\tau) + F_\theta(\mathbf{H}(\tau), \mathbf{A}_c, \mathbf{q}, \tau) + \mathbf{S}_q
$$

---

## 2. Installation

Clone the repository and install dependencies in editable mode:

```bash
git clone https://github.com/egor-korsakov/causal-graph-rag.git
cd causal-graph-rag
pip install -e ".[dev]"
```

Optional extras in [`pyproject.toml`](pyproject.toml):
- `.[web]` — FastAPI + Uvicorn backend for the interactive visualizer.
- `.[viz]` — Matplotlib plotting support.
- `.[embeddings]` — `sentence-transformers` encoder (the library falls back to lightweight n-gram hashing if omitted).
- `.[dev]` — full test, web, and visualization stack.

To use live LLM extraction or LLM-as-a-Judge evaluation, configure API credentials in `.env`:

```bash
cp .env.example .env
```

---

## 3. Quickstart

### Querying a Precomputed Knowledge Graph

Run continuous backward diffusion on the cached *Attention Is All You Need* causal graph (209 entities, 196 causal relations):

```python
from causal_rag import CausalGraphRAG

rag = CausalGraphRAG.from_cache("causal_rag_transformer_cache.pkl")
query_emb = rag.node_embeddings[rag.node_to_id["Transformer base model"]]
solution = rag.query(query_emb)
print(rag.build_context(solution, top_k=5))
```

Or run the demo script:

```bash
python examples/quickstart_demo.py
```

### Building from an Arbitrary PDF

```python
from causal_rag import CausalGraphRAG

rag = CausalGraphRAG.from_pdf("data/papers/attention_is_all_you_need.pdf", engine="auto")
```

### Interactive Web Visualizer (FastAPI + Cytoscape.js)

Launch the interactive dashboard to scrub continuous diffusion time $t \in [0, 4.0]$ s across all 16 benchmark queries and compare Causal ODE against Cosine RAG and GraphRAG:

```bash
python run_visualizer.py
```

Open `http://127.0.0.1:8000` in your browser.

---

## 4. Experiments & Results

### Multi-Query Causal Benchmark (*Attention Is All You Need*, 16 Queries, Top-6)

Evaluated via `DatasetEvaluator.from_cache("causal_rag_transformer_cache.pkl")` with `include_neural=True` across 16 annotated multi-hop causal questions (`python examples/log_retrieval_context_traces.py`):

| Method | Recall@6 (%) | Precision@6 (%) | MRR | Hit@6 (%) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 13.0 ± 20.2 | 5.2 ± 7.7 | 0.127 ± 0.252 | 31.2% | 0.03 ± 0.01 |
| **Local GraphRAG (2-hop)** | 21.9 ± 25.5 | 8.3 ± 10.2 | 0.297 ± 0.387 | 43.8% | 2.58 ± 1.26 |
| **Louvain GraphRAG** | 24.9 ± 23.7 | 11.5 ± 11.4 | 0.349 ± 0.373 | 56.2% | 14.20 ± 2.97 |
| **Linear Causal ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | 0.690 ± 0.379 | **87.5%** | 33.60 ± 7.12 |
| **Neural Graph ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | **0.716 ± 0.388** | **87.5%** | 141.79 ± 27.70 |

### Synthetic Stress-Test & RAGAS Evaluation

![Pareto frontier and distractor resilience](figures/fig2_retrieval_benchmarks.png)

Additional evaluation scripts in [`examples/`](examples):
- `python examples/run_benchmark.py` — synthetic 1000-node random graph cascade with semantic distractors comparing Naive Cosine RAG, Local GraphRAG, Louvain GraphRAG, Linear Causal ODE, and Neural Graph ODE.
- `python examples/run_ragas_evaluation.py` — answer quality scoring with RAGAS metrics and an external LLM judge (`oss-120b` or any OpenAI-compatible model).
- `python examples/generate_publication_figures.py` — regenerates English and Russian plots in [`figures/`](figures).

---

## 5. Repository Structure

```text
causal-graph-rag/
├── causal_rag/
│   ├── __init__.py            # CausalGraphRAG facade and lazy visualization exports
│   ├── parser.py              # PDF parsing (MinerU 4.0 / PyMuPDF) & contextual chunking
│   ├── extractor.py           # LLM causal triple extraction & entity resolution
│   ├── laplacian.py           # Directed Laplacian L = D - A & spectral/conservation checks
│   ├── ode_solver.py          # Krylov Cauchy solver & causal energy integration
│   ├── neural_ode.py          # Continuous Neural Graph ODE with GRAND++ source anchor
│   ├── dataset.py             # 16 annotated bilingual causal queries (Transformer paper)
│   ├── dataset_evaluator.py   # Comparative retrieval evaluator across paradigms
│   ├── benchmarks.py          # Synthetic graph generator & baseline retrieval runners
│   ├── evaluator.py           # RAGAS & LLM-as-a-Judge evaluator
│   ├── context_logger.py      # Retrieval trace & audit report exporter
│   ├── localization.py        # Bilingual EN/RU resource loader (.resx)
│   └── visualizer.py          # Publication figure generator (PDF/PNG)
├── web/                       # FastAPI + Cytoscape interactive wave visualizer
├── localization/              # EN/RU UI string bundles
├── data/papers/               # Source PDF documents for extraction
├── examples/                  # Executable demos and evaluation scripts
├── tests/                     # Unit and integration tests (62 tests)
└── run_visualizer.py          # Entrypoint for the web visualizer
```

---

## 6. Running Tests

```bash
pytest -v
```

All **62 tests** across 12 modules verify:
- Algebraic identities of the directed Laplacian ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), instantaneous flux conservation, and trajectory mass preservation.
- Agreement between Krylov projection (`expm_multiply`) and dense matrix exponential integration.
- Neural Graph ODE forward integration (`rk4`, `dopri5`), GRAND++ source anchor behavior, and gradient flow.
- PDF parsing (`mineru` and `pymupdf`), hierarchical breadcrumb chunking, JSON extraction, and entity resolution.
- Benchmark runners, RAGAS judge parsing, localization bundles, FastAPI endpoints, `CausalGraphRAG` facade workflows, and figure generation.

---

## 7. License

Distributed under the [MIT License](https://opensource.org/licenses/MIT).
