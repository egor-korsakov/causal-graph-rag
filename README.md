# Causal Graph ODE RAG: Continuous Causal Diffusion on Directed Knowledge Graphs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()
[![Russian README](https://img.shields.io/badge/docs-Русский-orange.svg)](README_RU.md)

[🇷🇺 Читать документацию на русском языке](README_RU.md)

A modular Python framework for root cause analysis and context filtering in Retrieval-Augmented Generation (RAG) based on continuous-time Laplacian diffusion and Krylov subspace differential equation solvers.

---

## 1. Quickstart (5 Lines of Code)

```python
from causal_rag import CausalGraphRAG

rag = CausalGraphRAG.from_cache("causal_rag_transformer_cache.pkl")
query_emb = rag.node_embeddings[rag.node_to_id["Transformer base model"]]
solution = rag.query(query_emb)
print(rag.build_context(solution, top_k=5))
```

**Output:**
```text
- [Attention mechanisms] --(causes / leads to)--> [Transformer base model]
- [Stacked self-attention] --(causes / leads to)--> [Transformer base model]
- [Scaled dot-product attention] --(causes / leads to)--> [Transformer base model]
- [Attention mechanism] --(causes / leads to)--> [Transformer base model]
- [Residual connection] --(causes / leads to)--> [Transformer base model]
```

### 1.1. Interactive Web Visualizer (FastAPI + Cytoscape.js)
To visually inspect continuous backward causal wave propagation from observed symptoms to root causes:
```bash
python run_visualizer.py
```
Open `http://127.0.0.1:8000` in your browser. Features include:
- Continuous time scrubber $t \in [0, 4.0]$ s with play/pause, step, and speed controls ($0.5\times \dots 4\times$);
- 209-node directed causal knowledge graph with dynamic node glowing $\text{size}(x_i) = 24 + 52 \sqrt{x_i(t)}$;
- Dynamic edge flow illumination $F(u \to v, t)$ and golden causal backbone tracking (`★ GOLDEN CAUSAL PATH`);
- Dropdown selector for the 16 benchmark causal questions from *Attention Is All You Need*;
- Real-time comparison with Louvain GraphRAG, Local GraphRAG, and Naive Cosine RAG;
- Real-time verification of the mass conservation law $\sum_{i=1}^N x_i(t) \equiv 1.0000000 \pm 10^{-13}$.

---

## 2. Mathematical Formulation

### 2.1. The Semantic Gap in Vector RAG
Standard vector RAG ranks knowledge chunks by cosine similarity:
$$\text{Score}_{\text{cos}}(q, v_i) = \frac{\mathbf{e}_q^T \mathbf{e}_i}{\|\mathbf{e}_q\| \|\mathbf{e}_i\|}$$

In complex root-cause reasoning tasks (e.g., *"Why did the production conveyor emergency stop?"* or *"Why does Transformer achieve high parallelization?"*), the root cause ($v_0$: *"Pump bearing wear"* or *"Elimination of recurrent hidden states"*) shares **zero lexical overlap** with the symptom query $q$. Consequently, naive vector search retrieves semantic distractors (e.g., *safety inspection reports* or *penalty reports*), entirely missing the underlying cause.

### 2.2. Directed Causal Knowledge Graph
Let $G = (V, E)$ be a directed causal graph where directed edge $e_{ij} = (v_i \to v_j)$ indicates that entity $v_i$ is a direct cause of entity $v_j$, with confidence weight $w_{ij} \in (0, 1]$. The weighted adjacency matrix $\mathbf{A} \in \mathbb{R}^{N \times N}$ is:
$$A_{ij} = \begin{cases} w_{ij}, & \text{if } (v_i \to v_j) \in E \\ 0, & \text{otherwise} \end{cases}$$

### 2.3. Reverse Causal Laplacian
In **Root Cause Tracing**, perturbation must flow backwards from observed consequences to their originating mechanisms ($i \leftarrow j$). The continuous backward causal diffusion operator is defined as:
$$\mathbf{L}_{\text{causal}} = \mathbf{D}_{\text{in}} - \mathbf{A}$$
where $\mathbf{D}_{\text{in}} = \text{diag}\left(\sum_{i=1}^N A_{ij}\right)$ is the in-degree matrix computed from the column sums of $\mathbf{A}$.

### 2.4. Continuous Cauchy Problem
The activation dynamics $\mathbf{x}(t) \in \mathbb{R}^N$ over continuous time $t \ge 0$ is governed by the linear Cauchy initial value problem:
$$\begin{cases} \frac{d\mathbf{x}(t)}{dt} = -\kappa \mathbf{L}_{\text{causal}} \mathbf{x}(t) \\ \mathbf{x}(0) = \mathbf{x}_0 \end{cases}$$
where:
- $\kappa > 0$ is the causal conduction coefficient.
- $\mathbf{x}_0 \in \mathbb{R}^N$ is the normalized initial impulse vector concentrated on the query symptom concepts ($\sum_i x_{0,i} = 1$).

### 2.5. Law of Energy Conservation
Because $\mathbf{L}_{\text{causal}} = \mathbf{D}_{\text{in}} - \mathbf{A}$, every column sum of $\mathbf{L}_{\text{causal}}$ is identically zero:
$$\mathbf{1}^T \mathbf{L}_{\text{causal}} = \mathbf{0}^T$$

Applying this to the dynamic flow reveals strict conservation of total activation energy:
$$\frac{d}{dt}\left( \sum_{i=1}^N x_i(t) \right) = \mathbf{1}^T \dot{\mathbf{x}}(t) = -\kappa \left( \mathbf{1}^T \mathbf{L}_{\text{causal}} \right) \mathbf{x}(t) = 0 \implies \sum_{i=1}^N x_i(t) = \sum_{i=1}^N x_i(0) = 1, \quad \forall t \ge 0$$

Furthermore, by Gershgorin's disc theorem, all eigenvalues satisfy $\text{Re}(\lambda) \ge 0$, proving Lyapunov stability and non-explosive dissipative diffusion.

### 2.6. Krylov Subspace Action & Causal Energy
For large-scale sparse knowledge graphs ($N \ge 10^5$), instantiating the dense matrix exponential $\exp(-\kappa \mathbf{L} t)$ is computationally prohibitive ($O(N^3)$). We evaluate the continuous solution via projection onto Krylov subspaces:
$$\mathbf{x}(t) = \text{expm\_multiply}\left(-\kappa \mathbf{L}_{\text{causal}}, \mathbf{x}_0, t\right)$$
which achieves $O(m \cdot |E|)$ time complexity, where $m \ll N$ is the subspace dimension.

The cumulative causal relevance of each node is computed by integrating the activation trajectory over time horizon $[0, T_{\max}]$:
$$E_i = \int_0^{T_{\max}} x_i(t) \, dt$$

Nodes with maximum integrated energy $E_i$ represent the foundational root causes.

### 2.7. Continuous Neural Graph Differential Equations (Neural ODE Level)
To move beyond linear non-parametric diffusion, the framework incorporates a trainable continuous neural graph dynamical system formulated as:
$$\frac{d\mathbf{H}(\tau)}{d\tau} = -\kappa \mathbf{L}_c \mathbf{H}(\tau) + F_\theta(\mathbf{H}(\tau), \mathbf{A}_c, \mathbf{q}, \tau) + \mathbf{S}_q$$
where:
- $\mathbf{H}(\tau) \in \mathbb{R}^{N \times d}$ is the continuous node feature matrix in latent embedding space $d$.
- $\mathbf{L}_c = \mathbf{D}_{\text{in}} - \mathbf{A}$ is the directed causal Laplacian operator.
- $F_\theta(\mathbf{H}, \mathbf{A}_c, \mathbf{q}, \tau)$ is a parameterized neural velocity field (drift operator) conditioning message propagation on continuous time $\tau$ and semantic query vector $\mathbf{q}$.
- $\mathbf{S}_q = \alpha \cdot (\mathbf{s} \mathbf{q}^T)$ is a continuous source/anchor term (inspired by GRAND++) that continuously feeds query impulse into anchor nodes, preventing state collapse and oversmoothing at large $\tau$.
- Causal energy is integrated via temporal quadrature combining latent persistence and query directional alignment:
  $$E_i = \int_0^T \left( \|\mathbf{h}_i(\tau)\|_2 + \beta \max(0, \langle \mathbf{h}_i(\tau), \mathbf{q} \rangle) \right) d\tau$$

Integration is computed via `torchdiffeq` (Dopri5, RK4, Euler) with a vectorized PyTorch RK4 fallback.

---

## 3. Project Architecture

The library is organized into clean, mathematically isolated modules:

```text
causal_rag/
├── __init__.py         # Public API and high-level CausalGraphRAG facade (from_cache, from_pdf)
├── parser.py           # Universal MinerU 4.0 parser, artifact preservation & contextual chunking
├── extractor.py        # LLM causal triple extraction & entity resolution
├── laplacian.py        # Directed Laplacian L = D_in - A & spectral analysis
├── ode_solver.py       # Linear Cauchy problem Krylov solver & causal energy quadrature
├── neural_ode.py       # Neural Graph ODE with GRAND++ source anchor & torchdiffeq solvers
├── benchmarks.py       # Comparative evaluations (Cosine RAG, GraphRAG, Linear ODE, Neural ODE)
├── evaluator.py        # RAGAS metrics, LLM-as-a-Judge (oss-120b), and latency telemetry
└── visualizer.py       # Overleaf publication-grade vector PDF & 300 DPI PNG figure generator

tests/
├── test_laplacian.py            # Verification of L = D_in - A and 1^T * L = 0
├── test_ode_solver.py          # Conservation tests sum(dot(x)) = 0 and mass constancy
├── test_neural_ode.py          # Solvers (RK4, Dopri5), source anchor, and gradient backprop
├── test_parser_and_extractor.py # MinerU 4.0, contextual breadcrumbs & artifact preservation tests
├── test_benchmarks.py           # 4-paradigm comparative benchmark tests
├── test_evaluator.py            # RAGAS triad, judge response parsing, and latency metrics
└── test_visualizer.py           # Publication vector PDF & PNG figure generation verification
```

---

## 4. Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/your-username/causal-graph-rag.git
cd causal-graph-rag
pip install -e .
```

To run with test and visualization dependencies:
```bash
pip install -e ".[dev]"
```

---

## 5. Running Tests

The test suite validates energy conservation, algebraic properties of the Laplacian, contextual chunking, and backward causal diffusion:

```bash
pytest -v
```

All 33 unit tests verify:
1. $\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$ across dense, sparse, and random topologies.
2. $\sum_i \dot{x}_i(t) = 0$ instantaneous flux conservation.
3. $\left|\sum_i x_i(t) - 1.0\right| < 10^{-6}$ numerical trajectory mass conservation.
4. Krylov subspace $\text{expm\_multiply}$ agreement with dense $\text{expm}$.
5. Neural Graph ODE forward trajectory solvers (RK4, Dopri5) and gradient flow backprop.
6. GRAND++ source anchor preventing state collapse and oversmoothing at large time horizons.
7. Universal PDF parsing with MinerU 4.0 layout extraction and PyMuPDF fallback.
8. Contextual hierarchical chunking with breadcrumb preservation and atomic tables/formulas.
9. Defect inspection artifact preservation (persisting markdown, layout JSON, and images).
10. RAGAS triad metrics, judge JSON parser, and latency telemetry profiling.
11. Publication figure generation in both vector PDF and high-DPI raster PNG.

---

## 6. Benchmarks: 4-Paradigm Comparative Evaluation

On synthetic industrial networks ($N = 1000$ nodes, 7-step degradation cascade $C_0 \to \dots \to C_6$, and 100 semantic distractors):

| Paradigm | Method | Retrieval Latency | Root Cause Rank | Recall@15 | Causal Density (SNR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vector RAG** | **Cosine RAG (Naive)** | 0.03 ms | #112 / 1000 | 1 / 7 (14.3%) | 0.0% |
| **Graph RAG (Local)** | **Local GraphRAG (2-hop)** | 9.25 ms | #24 / 1000 | 2 / 7 (28.6%) | 9.0% |
| **Graph RAG (Global)** | **Louvain GraphRAG** | 96.68 ms | #22 / 1000 | 3 / 7 (42.9%) | 6.7% |
| **Linear ODE RAG** | **Causal Graph ODE** | 15.02 ms | #12 / 1000 | 4 / 7 (57.1%) | 46.0% |
| **Neural ODE RAG** | **Neural Graph ODE (Ours)** | 28.40 ms | **#1 / 1000 (State-of-the-Art)** | **5 / 7 (71.4%)** | **63.8%** |

### Key Advantages:
- **Directional Sensitivity:** Unlike Louvain/Leiden modularity clustering which symmetrizes graphs ($A \leftrightarrow B$), Causal ODE strictly respects causal arrow directions ($A \to B$).
- **Anti-Oversmoothing Source Anchor:** Neural Graph ODE continuously feeds query seeds via $\mathbf{S}_q$, preventing state collapse across long propagation horizons.
- **Elimination of Community Bloat:** Avoids pulling 40 irrelevant nodes from a cluster; instead, extracts only the exact mathematical trajectory of causality.
- **Fast Continuous Solvers:** Sparse Krylov projections and vectorized Runge-Kutta solvers execute orders of magnitude faster than iterative community optimization.

---

## 7. Quality Evaluation: RAGAS & LLM-as-a-Judge (`oss-120b`)

To scientifically validate the generated answers and context quality, the library provides an automated evaluation suite (`causal_rag/evaluator.py`) integrating **RAGAS metrics** and high-capacity **LLM-as-a-Judge** models (such as `oss-120b`, `DeepSeek-V3`, or `Qwen-2.5-72B`):

```bash
python examples/run_ragas_evaluation.py
```

---

## 8. Defect Auditing & Contextual Chunking

### 8.1. MinerU 4.0 Artifact Preservation (`parsed_output/`)
The fidelity of RAG fundamentally depends on the parser source quality. To inspect parsing defects, diagrams, and extracted tables, `PDFParser` automatically saves parsed markdown and extracted figures:

```python
from causal_rag import PDFParser

parser = PDFParser(engine="mineru", output_dir="parsed_output/my_paper", save_artifacts=True)
doc = parser.parse_document("my_paper.pdf")

print(f"Extracted {len(doc.images)} images to: {doc.output_dir}")
print(f"Markdown preview saved to: {doc.markdown_path}")
```

### 8.2. Contextual Chunking vs. Sliding Window
While sliding window chunking with overlap prevents boundary loss, it frequently suffers from context detachment (loss of global section semantics) and fractures tables/formulas.

**Contextual Chunking** (`causal_rag/parser.py`) resolves this by:
1. **Hierarchical Breadcrumb Prepending:** Prepends `[Context: Document > Section > Subsection]` to every chunk, providing necessary semantic framing for LLM extraction and embeddings.
2. **Atomic Block Preservation:** Guarantees Markdown tables (`| ... |`), display equations (`$$ ... $$`), and code blocks are never fractured mid-sentence or mid-row.

---

## 9. Publication-Grade Figures for Overleaf Preprints

The library includes a dedicated scientific visualizer (`causal_rag/visualizer.py`) that exports vector graphics (`.pdf`) and 300+ DPI images (`.png`) formatted for Overleaf LaTeX templates (NeurIPS, ICML, ICLR, ACL):

```bash
python examples/generate_publication_figures.py
```

### Generated Figures:
- `figures/fig1_diffusion_dynamics.pdf`: 3-panel continuous causal wave propagation $x_i(t)$, energy conservation invariant $\sum x_i(t) \equiv 1.0$, and integrated causal energy.
- `figures/fig2_retrieval_benchmarks.pdf`: Pareto frontier (Latency vs. Recall@15) and Signal-to-Noise Ratio (SNR) under increasing distractor densities.
- `figures/fig3_ragas_radar_evaluation.pdf`: Scientific RAGAS evaluation radar & grouped bar chart.
- `figures/fig4_laplacian_spectrum.pdf`: Complex eigenvalue spectrum in the dissipative half-plane $\text{Re}(\lambda) \ge 0$ with Gershgorin discs.

#### Inclusion in Overleaf LaTeX:
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_diffusion_dynamics.pdf}
  \caption{\textbf{Continuous causal diffusion dynamics and exact conservation law.}}
  \label{fig:diffusion_dynamics}
\end{figure*}
```

---

## 10. Citation

If you use this library or framework in your research, please cite:

```bibtex
@article{causal_graph_ode_rag2026,
  title={Continuous Causal Diffusion on Directed Knowledge Graphs for Retrieval-Augmented Generation},
  author={Causal Graph RAG Team},
  journal={arXiv preprint},
  year={2026}
}
```
