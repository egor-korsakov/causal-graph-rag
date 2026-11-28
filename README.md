# Causal Graph ODE RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 65 passed](https://img.shields.io/badge/tests-65%20passed-brightgreen.svg)]()
[![Russian README](https://img.shields.io/badge/docs-Русский-orange.svg)](README_RU.md)

[Читать документацию на русском языке](README_RU.md)

**Causal Graph ODE RAG** is a Python research framework for root-cause retrieval and context filtering in Retrieval-Augmented Generation (RAG). Instead of ranking chunks purely by vector similarity or partitioning graphs into undirected communities, it models retrieval as continuous backward heat diffusion over a directed causal knowledge graph.

![Backward causal diffusion dynamics and mass conservation](figures/fig1_diffusion_dynamics.png)

---

## 1. Method Overview

Standard vector RAG ranks chunks by cosine similarity with the query, which frequently retrieves surface symptoms or terminology distractors while missing root causes expressed in different wording. Undirected GraphRAG methods (local multi-hop neighborhoods or Louvain community clustering) erase causal directionality, allowing relevance to spill symmetrically into downstream effects and unrelated neighbors.

This framework formulates retrieval as a continuous-time dynamical system driven backwards against directed causal edges (`cause -> effect`):

### 1.1. Directed Causal Graph & Adjacency

Given a weighted causal graph $`G = (V, E)`$, matrix $`A`$ stores causal link strengths where entry $`(i, j)`$ encodes edge weight $`w`$ for $`v_i \to v_j`$:

$$
A_{ij} = \begin{cases} w_{ij}, & \text{if } (v_i \to v_j) \in E \\ 0, & \text{otherwise} \end{cases}
$$

### 1.2. Reverse Causal Laplacian & Cauchy Problem

Using the diagonal in-degree matrix $D$ (column sums of $A$), the reverse diffusion operator $L = D - A$ propagates initial query impulse backwards from symptoms to causes:

$$
\begin{cases} \frac{d\mathbf{x}(t)}{dt} = -\kappa \mathbf{L} \mathbf{x}(t) \\ \mathbf{x}(0) = \mathbf{x}_0 \end{cases}
$$

Here $`\kappa > 0`$ controls diffusion speed, and the initial impulse sums to `1.0` over seed symptom entities. Because every column sum of $`L`$ is zero ($`\mathbf{1}^T \mathbf{L} = \mathbf{0}^T`$), total activation mass is conserved identically ($`\sum_i x_i(t) = 1`$) across all time, while Gershgorin's disc theorem guarantees dissipative Lyapunov stability ($`\mathrm{Re}(\lambda) \ge 0`$). Isolated distractor nodes without a directed path into the symptom strictly remain at zero activation ($`x(t) \equiv 0`$).

### 1.3. Krylov Subspace Integration & Causal Energy

Rather than forming dense $N \times N$ matrix exponentials, the solver evaluates continuous states via sparse Krylov projection (`scipy.sparse.linalg.expm_multiply`) and ranks entities by accumulated causal energy:

$$
E_i = \int_0^{T} x_i(t) \, dt
$$

### 1.4. Neural Graph ODE Extension

For query-conditioned multi-hop routing without breaking energy conservation, [`causal_rag/neural_ode.py`](causal_rag/neural_ode.py) replaces unconstrained additive drift with a **conservative edge-gated Laplacian** $`\mathbf{L}_\theta(\mathbf{X}, \mathbf{q})`$ ($`\mathbf{1}^T \mathbf{L}_\theta = \mathbf{0}^T`$), temporal conductivity modulation $`\kappa_\theta(\tau)`$, and a GRAND++-inspired source anchor integrated via `torchdiffeq`:

$$
\frac{d\mathbf{H}(\tau)}{d\tau} = -\kappa_\theta(\tau) \mathbf{L}_\theta(\mathbf{X}, \mathbf{q}) \mathbf{H}(\tau) + \alpha_{\text{source}} (\mathbf{S}_q - \mathbf{M}_{\text{seed}} \mathbf{H}(\tau))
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

Evaluated via `DatasetEvaluator.from_cache("causal_rag_transformer_cache.pkl")` with `include_neural=True` on `device="cuda"` across 16 annotated multi-hop causal questions:

| Method | Recall@6 (%) | Precision@6 (%) | MRR | Hit@6 (%) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 13.0 ± 20.2 | 5.2 ± 7.7 | 0.127 ± 0.252 | 31.2% | 0.03 ± 0.02 |
| **Local GraphRAG (2-hop)** | 21.9 ± 25.5 | 8.3 ± 10.2 | 0.297 ± 0.387 | 43.8% | 2.97 ± 1.05 |
| **Louvain GraphRAG** | 24.9 ± 23.7 | 11.5 ± 11.4 | 0.349 ± 0.373 | 56.2% | 19.88 ± 2.98 |
| **Linear Causal ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | 0.690 ± 0.379 | **87.5%** | 48.78 ± 11.48 |
| **Neural Graph ODE** | **47.4 ± 27.8** | **22.9 ± 14.3** | **0.716 ± 0.388** | **87.5%** | 289.85 ± 170.28 |

### Real-World Accident Root Cause Analysis (`NTSB Aviation`, 2008–2020, `N = 300` Accidents)

![Real-world NTSB RCA, Multi-Hop Ablation, and End-to-End LLM QA](figures/fig5_real_world_benchmarks.png)

Evaluated zero-leakage on `FuzzyLabs/ntsb-accident-extraction` using a strict chronological split (`2008–2015`, 4,862 accidents to build the directed graph `Cause -> Event -> Outcome` of `652` nodes and `2,849` edges; `2016`, 120 accidents for training `NeuralCausalODE`; `2017–2020`, `300` held-out multi-step accidents). Models must retrieve the true root `Cause` out of **505 candidate aviation causes** solely from observed outcome, phase, and opening report snippet (`python examples/run_ntsb_accident_benchmark.py --train-samples 120 --test-samples 300 --epochs 6`):

| Method | Recall@5 (%) | Hit@5 (%) | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 5.2 ± 16.3 | 11.3% | 0.045 ± 0.142 | 0.10 |
| **Louvain GraphRAG** | 1.8 ± 8.8 | 4.3% | 0.028 ± 0.145 | 108.75 |
| **Local GraphRAG (2-hop)** | 36.3 ± 32.2 | 67.3% | 0.434 ± 0.400 | 22.07 |
| **Linear Causal ODE (Softmax)** | 43.0 ± 34.7 | 72.7% | 0.598 ± 0.437 | 36.48 |
| **Neural Graph ODE (Untrained)** | 42.9 ± 34.4 | 73.0% | 0.600 ± 0.436 | 124.90 |
| **Neural Graph ODE (Trained GPU)** | **48.0 ± 36.1** | **76.3%** | **0.602 ± 0.427** | 127.17 |

With identical matched symptom seeds, trained conservative `Neural Graph ODE` improves `Recall@5` by **+5.0 percentage points** over `Linear Causal ODE` (Wilcoxon vs Cosine: $p = 1.12 \times 10^{-33}$ for Recall, $p = 8.19 \times 10^{-39}$ for MRR).

### Public Multi-Hop Benchmarks, Ceteris Paribus Ablation & End-to-End QA (`MuSiQue`, `HotpotQA`, RTX 3070)

Evaluated zero-leakage with `all-MiniLM-L6-v2` on `cuda` (`NVIDIA GeForce RTX 3070 Laptop GPU`, `torch==2.11.0+cu128`), including a ceteris paribus `Linear Causal ODE (Softmax)` ablation and local `Qwen/Qwen2.5-1.5B-Instruct` answer generation (`python examples/run_multihop_benchmarks.py --musique-train 120 --epochs 8 --musique-val 240 --hotpot-val 240 --pooled-questions 100 --e2e-llm-samples 60`):

**1. MuSiQue Validation (`N = 240` questions: 120 `2-hop`, 80 `3-hop`, 40 `4-hop`; 20 paragraphs/question, Top-5):**

| Method | Recall@5 (%) | Precision@5 (%) | Full-Support@5 (%) | MRR | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 61.2 ± 28.5 | 31.5 ± 14.8 | 26.2% | **0.828** | 0.02 |
| **Local GraphRAG (2-hop)** | 59.7 ± 32.5 | 30.8 ± 17.3 | 30.8% | 0.724 | 0.49 |
| **Louvain GraphRAG** | 65.1 ± 33.1 | 33.3 ± 17.4 | 39.2% | 0.815 | 2.15 |
| **Linear Causal ODE (Prop)** | 68.7 ± 31.7 | 35.9 ± 17.9 | **42.1%** | 0.743 | 31.82 |
| **Linear Causal ODE (Softmax)** | **68.9 ± 31.3** | **36.0 ± 17.8** | 41.7% | 0.787 | 32.40 |
| **Neural Graph ODE (Untrained)** | **68.9 ± 31.1** | 35.9 ± 17.7 | 41.2% | 0.797 | 87.24 |
| **Neural Graph ODE (Trained GPU)** | 67.7 ± 30.3 | 35.1 ± 16.5 | 38.3% | 0.816 | 86.34 |

Both `Linear Causal ODE (Softmax)` ($p = 7.97 \times 10^{-5}$) and `Neural Graph ODE (Untrained)` ($p = 1.01 \times 10^{-4}$) significantly outperform `Cosine RAG` on `Recall@5`. On `3-hop` chains (`n = 80`), full-chain recovery rises from **11.2%** (`Cosine RAG`) to **35.0%** (`Linear Causal ODE (Softmax)`); on `4-hop` (`n = 40`), `Recall@5` improves from **46.2%** to **60.6%**.

**2. HotpotQA Distractor Validation (`N = 240` questions: 160 `bridge`, 80 `comparison`; 10 paragraphs/question, Top-4):**

| Method | Recall@4 (%) | Precision@4 (%) | Full-Support@4 (%) | MRR | Bridge Recall@4 / Full@4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cosine RAG** | 79.8 ± 27.0 | 39.9 ± 13.5 | 62.1% | **0.877** | 75.6% / 55.0% |
| **Local GraphRAG (2-hop)** | 78.5 ± 28.3 | 39.3 ± 14.1 | 60.8% | 0.835 | 79.1% / 63.1% |
| **Louvain GraphRAG** | 79.4 ± 29.6 | 39.7 ± 14.8 | 64.2% | 0.864 | — |
| **Linear Causal ODE (Prop)** | **85.4 ± 26.1** | **42.7 ± 13.1** | **74.2%** | 0.805 | — |
| **Linear Causal ODE (Softmax)** | 84.8 ± 26.4 | 42.4 ± 13.2 | 72.9% | 0.845 | **87.5% / 79.4%** |
| **Neural Graph ODE (Untrained)** | 85.2 ± 25.8 | 42.6 ± 12.9 | 73.3% | 0.850 | — |
| **Neural Graph ODE (Trained GPU)** | 80.2 ± 28.4 | 40.1 ± 14.2 | 64.6% | 0.853 | 81.9% / 69.4% |

**3. Pooled Large-Scale Graph Scaling & Ablation (`N = 1,892` nodes, `E = 7,594` edges across 100 MuSiQue docs, `Q = 100`, Top-8):**

| Method & Device | Recall@8 (%) | Full-Support@8 (%) | MRR | Mean Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cosine RAG** | 68.5 ± 28.9 | 42.0% | **0.794** | 0.22 | Dense dot-product only |
| **Local GraphRAG (2-hop)** | 69.0 ± 29.8 | 44.0% | 0.723 | 51.90 | Hop expansion |
| **Linear Causal ODE (Prop)** | 69.5 ± 32.3 | 48.0% | 0.580 | 40.38 | Proportional seed impulse |
| **Linear Causal ODE (Softmax)** | 70.5 ± 32.5 | 50.0% | 0.721 | 38.24 | Softmax seed impulse |
| **Neural Graph ODE (Untrained GPU)** | 70.5 ± 32.5 | 50.0% | 0.736 | 261.26 | + GRAND++ source anchor |
| **Neural Graph ODE (Trained RTX 3070)** | **72.5 ± 32.7** | **54.0%** | 0.766 | **228.38** | **12.9× speedup vs CPU RK4 (`2,938` ms, n=25)** |

**4. End-to-End LLM Answer Quality (`Qwen/Qwen2.5-1.5B-Instruct` on `60` MuSiQue Validation Questions, Top-5 Context):**

| Retrieval Method | Exact Match (%) | Token F1 (%) | Contains Answer (%) |
| :--- | :---: | :---: | :---: |
| **Cosine RAG** | 16.7% | 26.8% | 21.7% |
| **Local GraphRAG (2-hop)** | 25.0% | 34.1% | 26.7% |
| **Linear Causal ODE (Softmax)** | **28.3%** | **35.1%** | **30.0%** |
| **Neural Graph ODE (Trained GPU)** | 25.0% | 33.0% | 26.7% |

### Synthetic Stress-Test & RAGAS Evaluation

![Pareto frontier and distractor resilience](figures/fig2_retrieval_benchmarks.png)

Additional evaluation scripts in [`examples/`](examples):
- `python examples/run_ntsb_accident_benchmark.py` — real aviation accident Root Cause Analysis (`Cause -> Event -> Outcome`) on `FuzzyLabs/ntsb-accident-extraction`.
- `python examples/run_multihop_benchmarks.py` — multi-hop retrieval ablation, pooled corpus GPU scaling, and local E2E Qwen QA on `bdsaglam/musique` and `hotpotqa/hotpot_qa`.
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
├── tests/                     # Unit and integration tests (65 tests)
└── run_visualizer.py          # Entrypoint for the web visualizer
```

---

## 6. Running Tests

```bash
pytest -v
```

All **65 tests** across 12 modules verify:
- Algebraic identities of the directed Laplacian ($\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$), instantaneous flux conservation, and trajectory mass preservation.
- Agreement between Krylov projection (`expm_multiply`) and dense matrix exponential integration.
- Neural Graph ODE forward integration (`rk4`, `dopri5`), GRAND++ source anchor behavior, and gradient flow.
- PDF parsing (`mineru` and `pymupdf`), hierarchical breadcrumb chunking, JSON extraction, and entity resolution.
- Benchmark runners, RAGAS judge parsing, localization bundles, FastAPI endpoints, `CausalGraphRAG` facade workflows, and figure generation.

---

## 7. License

Distributed under the [MIT License](https://opensource.org/licenses/MIT).
