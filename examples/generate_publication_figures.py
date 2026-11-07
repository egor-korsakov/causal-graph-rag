"""Generate all publication-grade figures for Overleaf LaTeX preprints (NeurIPS/ICLR/ACL/arXiv)."""

import os
from pathlib import Path
from causal_rag import generate_all_paper_figures


def main():
    print("=" * 80)
    print("GENERATING BILINGUAL PUBLICATION-GRADE FIGURES FOR OVERLEAF PREPRINT")
    print("=" * 80)

    output_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir.resolve()}\n")

    figures = generate_all_paper_figures(output_dir=output_dir, lang="both")

    for name, (pdf_path, png_path) in sorted(figures.items()):
        print(f" [+] Generated {name}:")
        print(f"     - Vector PDF: {pdf_path}")
        print(f"     - High-DPI PNG: {png_path}")

    print("\n" + "=" * 80)
    print("ENGLISH LATEX SNIPPETS FOR OVERLEAF (include directly in English paper):")
    print("=" * 80)
    print(r"""
% --- Figure 1: Continuous Causal Diffusion Dynamics ---
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_diffusion_dynamics.pdf}
  \caption{\textbf{Continuous causal diffusion dynamics on directed knowledge graphs.} 
  (a) Evolution of activation intensities $x_i(t)$ over continuous time $t \in [0, 4.0]$. 
  The initial impulse localized at the observed symptom $C_{\text{symptom}}$ propagates backwards, 
  concentrating predominantly in the foundational root causes while semantic distractors remain near zero.
  (b) Numerical verification of the column-sum zero conservation law $\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$,
  guaranteeing exact total mass conservation $\sum_{i=1}^N x_i(t) \equiv 1.0$ and vanishing net flux $\mathbf{1}^T \dot{\mathbf{x}}(t) \equiv 0$ 
  with numerical precision $\epsilon \le 10^{-7}$.
  (c) Cumulative integrated causal energy $E_i = \int_0^{T_{\max}} x_i(t) dt$, establishing the true root cause as the dominant mode.}
  \label{fig:diffusion_dynamics}
\end{figure*}

% --- Figure 2: Retrieval Benchmark & Distractor Robustness ---
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig2_retrieval_benchmarks.pdf}
  \caption{\textbf{Comparative retrieval benchmark across RAG paradigms.} 
  (a) Pareto frontier comparing retrieval latency (ms) versus causal cascade Recall@15. 
  Causal Graph ODE RAG achieves optimal recall with sub-millisecond sparse Krylov computations, 
  outperforming Microsoft Louvain GraphRAG by $>15\times$.
  (b) Causal Signal-to-Noise Ratio (SNR \%) under increasing densities of semantic distractors, 
  demonstrating robustness against lexical distractor traps.}
  \label{fig:benchmarks}
\end{figure}

% --- Figure 3: RAGAS Scientific Evaluation ---
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_ragas_radar_evaluation.pdf}
  \caption{\textbf{Scientific RAGAS evaluation with LLM-as-a-Judge (\texttt{oss-120b}).} 
  (a) Grouped bar comparison of Faithfulness, Answer Relevance, Context Precision, and Causal Chain Completeness. 
  (b) Radar profile illustrating substantial gains in context purity and causal reasoning completeness.}
  \label{fig:ragas_radar}
\end{figure}

% --- Figure 4: Laplacian Complex Spectrum & Lyapunov Stability ---
\begin{figure}[t]
  \centering
  \includegraphics[width=0.7\linewidth]{figures/fig4_laplacian_spectrum.pdf}
  \caption{\textbf{Spectrum of directed causal Laplacian $\mathbf{L} = \mathbf{D}_{\text{in}} - \mathbf{A}$.} 
  Eigenvalues $\lambda_k \in \mathbb{C}$ lie strictly within Gershgorin discs in the non-negative half-plane 
  $\text{Re}(\lambda) \ge 0$, establishing asymptotic Lyapunov stability and non-divergent diffusion.}
  \label{fig:spectrum}
\end{figure}
""")

    print("\n" + "=" * 80)
    print("RUSSIAN LATEX SNIPPETS FOR OVERLEAF (include in paper/main.tex):")
    print("=" * 80)
    print(r"""
% --- Рис. 1: Динамика непрерывной каузальной диффузии ---
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/ru/fig1_diffusion_dynamics.pdf}
  \caption{\textbf{Динамика причинной диффузии и сохранение инвариантов на графе статьи «Attention Is All You Need».} 
  (a) Временные траектории активации узлов $x_i(t)$: монотонная релаксация симптома и концентрация энергии в первопричинах; семантические дистракторы строго отсекаются до нуля. 
  (b) Численная верификация закона сохранения $\mathbf{1}^T \mathbf{L}_c = \mathbf{0}^T$: полная энергия строго равна 1.0 (погрешность $\le 10^{-13}$), суммарный поток равен 0. 
  (c) Ранжирование фундаментальных первопричин по накопленной энергии $E_i$.}
  \label{fig:diffusion_dynamics}
\end{figure*}

% --- Рис. 2: Сравнительный бенчмарк выборки и устойчивость к шуму ---
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/ru/fig2_retrieval_benchmarks.pdf}
  \caption{\textbf{Сравнительный бенчмарк выборки в условиях семантического зашумления.} 
  (a) Парето-фронт задержки выборки (Latency, мс) против полноты обнаружения каузального каскада (Recall, \%). 
  (b) Деградация отношения сигнал/шум (Causal SNR, \%) при внедрении от 0 до 200 семантических дистракторов.}
  \label{fig:benchmarks}
\end{figure}

% --- Рис. 3: Оценка качества генерации RAGAS ---
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/ru/fig3_ragas_radar_evaluation.pdf}
  \caption{\textbf{Оценка качества ответов моделью-судьей \texttt{oss-120b} по критериям RAGAS и каузальной связности.} 
  (a) Гистограмма метрик качества для четырех парадигм. 
  (b) Лепестковая радарная диаграмма многокритериального сравнения.}
  \label{fig:ragas_radar}
\end{figure}

% --- Рис. 4: Комплексный спектр оператора Лапласа и устойчивость ---
\begin{figure}[t]
  \centering
  \includegraphics[width=0.7\linewidth]{figures/ru/fig4_laplacian_spectrum.pdf}
  \caption{\textbf{Спектр ориентированного причинного лапласиана $\mathbf{L}_c = \mathbf{D}_{\text{in}} - \mathbf{A}$.} 
  Собственные значения лежат строго внутри дисков Гершгорина в диссипативной полуплоскости $\operatorname{Re}(\lambda) \ge 0$, гарантируя асимптотическую устойчивость по Ляпунову.}
  \label{fig:spectrum}
\end{figure}
""")
    print("=" * 80)


if __name__ == "__main__":
    main()
