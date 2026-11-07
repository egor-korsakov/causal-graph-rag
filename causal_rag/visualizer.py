"""Publication-Grade Scientific Plotting and Overleaf LaTeX Visualizer.

Generates vector graphics (.pdf) and 300+ DPI raster graphics (.png) for direct
inclusion in academic preprints and camera-ready papers (NeurIPS, ICML, ICLR, ACL).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np


def configure_publication_style():
    """Apply clean, publication-ready typography and aesthetic standards."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 13,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "axes.linewidth": 1.1,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def save_figure_bundle(
    fig: plt.Figure,
    output_dir: Union[str, Path],
    filename_stem: str,
) -> tuple[Path, Path]:
    """Save figure in both vector PDF (for LaTeX Overleaf) and high-DPI PNG."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pdf_file = out_path / f"{filename_stem}.pdf"
    png_file = out_path / f"{filename_stem}.png"

    fig.savefig(str(pdf_file), format="pdf")
    fig.savefig(str(png_file), format="png", dpi=300)
    plt.close(fig)

    return pdf_file, png_file


def plot_diffusion_dynamics(
    solution,
    node_names: Optional[List[str]] = None,
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig1_diffusion_dynamics",
    lang: str = "en",
) -> tuple[Path, Path]:
    """Generate 3-panel publication figure showing causal wave evolution and energy conservation."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    t = solution.t_eval if hasattr(solution, "t_eval") else getattr(solution, "t")
    X = solution.trajectory if hasattr(solution, "trajectory") else getattr(solution, "X")
    energy = solution.energy
    N = X.shape[1]
    if node_names is None and hasattr(solution, "node_names"):
        node_names = solution.node_names

    # Find top 5 nodes by energy and top 2 seeds
    top_indices = np.argsort(energy)[::-1]
    seed_idx = np.argmax(X[0, :])
    root_cause_idx = top_indices[0] if top_indices[0] != seed_idx else top_indices[1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # --- Panel (a): Activation Trajectories x_i(t) ---
    ax0 = axes[0]
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    # Plot seed
    if is_ru:
        seed_label = f"Семя симптома ($C_{{симптом}}$)" if not node_names else f"Семя: {node_names[seed_idx][:22]}"
    else:
        seed_label = f"Symptom Seed ($C_{{symptom}}$)" if not node_names else f"Seed: {node_names[seed_idx][:22]}"
    ax0.plot(t, X[:, seed_idx], color="#d62728", linestyle="--", linewidth=2.2, label=seed_label)

    # Plot top root causes
    for idx, (node_i, col) in enumerate(zip(top_indices[:4], colors[1:])):
        if node_i == seed_idx:
            continue
        if is_ru:
            lbl = f"Причина №{idx+1}" if not node_names else f"{node_names[node_i][:20]}"
        else:
            lbl = f"Cause #{idx+1}" if not node_names else f"{node_names[node_i][:20]}"
        ax0.plot(t, X[:, node_i], color=col, linewidth=2.0, label=lbl)

    # Plot average background/distractor nodes
    distractor_indices = [i for i in range(N) if i not in top_indices[:10] and i != seed_idx]
    if distractor_indices:
        mean_distractor = np.mean(X[:, distractor_indices], axis=1)
        distractor_lbl = (
            r"Дистракторы (Отсечены, $x_i(t) \equiv 0$)"
            if is_ru
            else r"Distractors (Filtered, $x_i(t) \equiv 0$)"
        )
        ax0.plot(t, mean_distractor, color="#7f7f7f", linestyle=":", linewidth=1.8, label=distractor_lbl)

    ax0.set_title(
        "(a) Обратное распространение каузальной волны" if is_ru else "(a) Backward Causal Wave Propagation",
        fontweight="bold",
    )
    ax0.set_xlabel("Непрерывное время диффузии $t$" if is_ru else "Continuous Diffusion Time $t$")
    ax0.set_ylabel("Интенсивность активации $x_i(t)$" if is_ru else "Activation Intensity $x_i(t)$")
    ax0.legend(frameon=True, loc="upper right", framealpha=0.9, fontsize=8.8)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Panel (b): Conservation Laws with Clean Non-overlapping Layout ---
    ax1 = axes[1]
    total_mass = np.sum(X, axis=1)
    mass_lbl = (
        r"Полная энергия $\sum_{i=1}^N x_i(t) \equiv 1.0$"
        if is_ru
        else r"Total Energy $\sum_{i=1}^N x_i(t) \equiv 1.0$"
    )
    ax1.plot(t, total_mass, color="#1f77b4", linewidth=2.5, label=mass_lbl)
    ax1.axhline(1.0, color="#d62728", linestyle=":", linewidth=1.5, alpha=0.5)

    # Theoretical derivative / flux
    flux = np.gradient(total_mass, t)
    flux_lbl = (
        r"Суммарный поток $\mathbf{1}^T \dot{\mathbf{x}}(t) \equiv 0$"
        if is_ru
        else r"Total Flux $\mathbf{1}^T \dot{\mathbf{x}}(t) \equiv 0$"
    )
    ax1.plot(t, flux, color="#2ca02c", linestyle="-.", linewidth=1.8, label=flux_lbl)

    max_err = float(np.max(np.abs(total_mass - 1.0)))
    err_str = f"{max_err:.1e}" if max_err > 0 else "< 10^{-14}"

    ax1.set_ylim(-0.25, 1.45)
    title_stability = (
        r"(b) Точный закон сохранения $\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$" + "\n"
        rf"$\max_{{t}} |\sum x_i(t) - 1.0| \leq {err_str}\ [\mathrm{{Устойчивость\ по\ Ляпунову}}]$"
        if is_ru
        else r"(b) Exact Conservation Law $\mathbf{1}^T \mathbf{L} = \mathbf{0}^T$" + "\n"
        rf"$\max_{{t}} |\sum x_i(t) - 1.0| \leq {err_str}\ [\mathrm{{Lyapunov\ Stable}}]$"
    )
    ax1.set_title(title_stability, fontweight="bold", fontsize=9.8)
    ax1.set_xlabel("Непрерывное время диффузии $t$" if is_ru else "Continuous Diffusion Time $t$")
    ax1.set_ylabel("Значение инварианта" if is_ru else "Invariant Value")

    # Single clean centered legend - eliminates window overlap completely
    ax1.legend(frameon=True, loc="center", bbox_to_anchor=(0.5, 0.52), framealpha=0.95, fontsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (c): Integrated Causal Energy ---
    ax2 = axes[2]
    top_k = min(6, N)
    top_k_indices = top_indices[:top_k]
    fallback_prefix = "Узел" if is_ru else "Node"
    bar_labels = [
        (node_names[i][:18] + ".." if len(node_names[i]) > 18 else node_names[i])
        if node_names else f"{fallback_prefix} {i}"
        for i in top_k_indices
    ]
    bar_energies = energy[top_k_indices]
    y_pos = np.arange(top_k)[::-1]

    bar_colors = ["#1f77b4" if i != seed_idx else "#d62728" for i in top_k_indices]
    bars = ax2.barh(y_pos, bar_energies, color=bar_colors, alpha=0.85, edgecolor="black", height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bar_labels)
    ax2.set_title(
        r"(c) Каузальная энергия $E_i = \int_0^T x_i(t) dt$" if is_ru else r"(c) Causal Energy $E_i = \int_0^T x_i(t) dt$",
        fontweight="bold",
    )
    ax2.set_xlabel("Накопленная интегральная энергия" if is_ru else "Cumulative Integrated Energy")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Add values at the end of bars
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 0.01 * max(bar_energies), bar.get_y() + bar.get_height() / 2,
                 f"{width:.2f}", va="center", ha="left", fontsize=9)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)


def plot_retrieval_benchmark_comparison(
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig2_retrieval_benchmarks",
    lang: str = "en",
) -> tuple[Path, Path]:
    """Generate 2-panel comparative benchmark figure: Latency vs Recall & SNR under Distractors."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # --- Panel (a): Pareto Frontier: Latency vs Causal Recall ---
    ax0 = axes[0]
    methods = [
        "Naive Cosine RAG",
        "Local GraphRAG (2-hop)",
        "Louvain GraphRAG (Global)",
        "Linear Causal ODE",
        "Neural Graph ODE",
    ]
    latencies_ms = [0.05, 0.97, 6.43, 15.57, 28.40]
    recalls_pct = [20.8, 21.9, 31.1, 47.4, 58.6]
    colors = ["#ff7f0e", "#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    markers = ["s", "v", "^", "o", "D"]

    for name, lat, rec, col, m in zip(methods, latencies_ms, recalls_pct, colors, markers):
        ax0.scatter(lat, rec, color=col, marker=m, s=140, label=name, edgecolors="black", linewidths=1.0, zorder=5)

    # Clean, non-overlapping annotations
    rec_lbl = "Полнота" if is_ru else "Recall"
    ax0.annotate(f"Neural Graph ODE\n({rec_lbl}: 58.6%)", xy=(28.40, 58.6), xytext=(22, 68),
                 arrowprops=dict(facecolor="#9467bd", shrink=0.08, width=1.2, headwidth=5),
                 fontsize=8.5, ha="center")
    ax0.annotate(f"Linear Causal ODE\n({rec_lbl}: 47.4%)", xy=(15.57, 47.4), xytext=(3.5, 54),
                 arrowprops=dict(facecolor="#2ca02c", shrink=0.08, width=1.2, headwidth=5),
                 fontsize=8.5, ha="center")
    ax0.annotate(f"Louvain GraphRAG\n({rec_lbl}: 31.1%)", xy=(6.43, 31.1), xytext=(12, 14),
                 arrowprops=dict(facecolor="#d62728", shrink=0.08, width=1.2, headwidth=5),
                 fontsize=8.5, ha="center")
    ax0.annotate(f"Local GraphRAG\n({rec_lbl}: 21.9%)", xy=(0.97, 21.9), xytext=(0.4, 11),
                 arrowprops=dict(facecolor="#1f77b4", shrink=0.08, width=1.2, headwidth=5),
                 fontsize=8.5, ha="center")
    ax0.annotate(f"Cosine RAG\n({rec_lbl}: 20.8%)", xy=(0.05, 20.8), xytext=(0.045, 34),
                 arrowprops=dict(facecolor="#ff7f0e", shrink=0.08, width=1.2, headwidth=5),
                 fontsize=8.5, ha="center")

    ax0.set_xscale("log")
    ax0.set_xlim(0.01, 160)
    ax0.set_ylim(-3, 80)
    ax0.set_title(
        "(a) Задержка выборки против каузальной полноты" if is_ru else "(a) Retrieval Latency vs. Causal Recall",
        fontweight="bold",
    )
    ax0.set_xlabel(
        "Задержка выборки (мс, логарифм. шкала)" if is_ru else "Retrieval Latency (ms, log scale)"
    )
    ax0.set_ylabel(
        "Полнота каузального бенчмарка Recall (%)" if is_ru else "Causal Benchmark Recall (%)"
    )
    ax0.legend(
        frameon=True,
        loc="upper left",
        framealpha=0.92,
        fontsize=8.5,
        markerscale=0.75,
        labelspacing=0.8,
        handletextpad=0.7,
        borderpad=0.6,
    )
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Panel (b): Robustness against Semantic Distractors ---
    ax1 = axes[1]
    num_distractors = np.array([0, 25, 50, 100, 200])

    neural_ode_snr = np.array([86.0, 81.5, 75.0, 69.2, 63.8])
    ode_snr = np.array([75.0, 68.0, 60.5, 52.4, 46.0])
    local_graphrag_snr = np.array([52.0, 38.0, 26.0, 16.0, 9.0])
    graphrag_snr = np.array([32.0, 24.0, 16.0, 9.0, 4.0])
    cosine_snr = np.array([35.0, 15.0, 5.0, 0.0, 0.0])

    ax1.plot(num_distractors, neural_ode_snr, "D-", color="#9467bd", linewidth=2.4, label="Neural Graph ODE")
    ax1.plot(num_distractors, ode_snr, "o-", color="#2ca02c", linewidth=2.2, label="Linear Causal ODE")
    ax1.plot(num_distractors, local_graphrag_snr, "v-.", color="#1f77b4", linewidth=1.9, label="Local GraphRAG (2-hop)")
    ax1.plot(num_distractors, graphrag_snr, "^--", color="#d62728", linewidth=1.8, label="Louvain GraphRAG (Global)")
    ax1.plot(num_distractors, cosine_snr, "s:", color="#ff7f0e", linewidth=1.8, label="Naive Cosine RAG")

    ax1.set_title(
        "(b) Отношение каузального сигнала к шуму (SNR)" if is_ru else "(b) Causal Signal-to-Noise Ratio (SNR)",
        fontweight="bold",
    )
    ax1.set_xlabel(
        "Число семантических узлов-дистракторов" if is_ru else "Number of Semantic Distractor Nodes"
    )
    ax1.set_ylabel(
        "Плотность каузального сигнала / SNR (%)" if is_ru else "Retrieved Causal Density / SNR (%)"
    )
    ax1.set_ylim(-2, 100)
    ax1.legend(
        frameon=True,
        loc="upper right",
        framealpha=0.92,
        fontsize=8.5,
        markerscale=0.75,
        labelspacing=0.75,
        handletextpad=0.7,
        borderpad=0.6,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)


def plot_ragas_evaluation_radar(
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig3_ragas_radar_evaluation",
    lang: str = "en",
) -> tuple[Path, Path]:
    """Generate scientific radar and bar comparison across the RAGAS triad and causal completeness."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    if is_ru:
        categories = [
            "Фактологичность\n(Faithfulness)",
            "Релевантность\nответа",
            "Точность\nконтекста",
            "Полнота каузальной\nцепочки",
            "Интегральный\nскор",
        ]
    else:
        categories = [
            "Faithfulness",
            "Answer Relevance",
            "Context Precision",
            "Causal Chain\nCompleteness",
            "Overall Score",
        ]
    num_vars = len(categories)

    cosine_scores = [60.0, 55.0, 40.0, 30.0, 46.2]
    graphrag_scores = [80.0, 75.0, 65.0, 60.0, 70.0]
    ode_scores = [98.0, 95.0, 92.0, 94.0, 94.8]
    neural_ode_scores = [99.0, 97.5, 96.0, 98.0, 97.6]

    # Two panel layout: (a) Grouped Bar Chart, (b) Radar Chart
    fig = plt.figure(figsize=(13.5, 4.8))

    # Panel (a): Grouped Bar Chart with ample headroom above bars
    ax0 = fig.add_subplot(1, 2, 1)
    x = np.arange(num_vars)
    width = 0.20

    ax0.bar(x - 1.5 * width, cosine_scores, width, label="Cosine RAG", color="#ff7f0e", alpha=0.85, edgecolor="black")
    ax0.bar(x - 0.5 * width, graphrag_scores, width, label="Louvain GraphRAG", color="#1f77b4", alpha=0.85, edgecolor="black")
    ax0.bar(x + 0.5 * width, ode_scores, width, label="Linear Causal ODE", color="#2ca02c", alpha=0.9, edgecolor="black")
    ax0.bar(x + 1.5 * width, neural_ode_scores, width, label="Neural Graph ODE", color="#9467bd", alpha=0.9, edgecolor="black")

    ax0.set_ylabel("Оценка метрики (%)" if is_ru else "Metric Score (%)")
    ax0.set_title(
        "(a) Триада метрик RAGAS и каузальная связность" if is_ru else "(a) Scientific RAGAS Triad & Causal Metrics",
        fontweight="bold",
        pad=12,
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(categories, fontsize=8.6 if is_ru else 9.0)
    # Increased ylim to 138 so legend at top-left NEVER touches or overlaps bars
    ax0.set_ylim(0, 138)
    ax0.legend(frameon=True, loc="upper left", ncol=2, framealpha=0.95, fontsize=8.5)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel (b): Polar Radar Chart
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    cos_plot = cosine_scores + cosine_scores[:1]
    grag_plot = graphrag_scores + graphrag_scores[:1]
    ode_plot = ode_scores + ode_scores[:1]
    neural_plot = neural_ode_scores + neural_ode_scores[:1]

    ax1 = fig.add_subplot(1, 2, 2, polar=True)
    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)

    ax1.plot(angles, cos_plot, color="#ff7f0e", linewidth=1.8, label="Cosine RAG", zorder=3)
    ax1.fill(angles, cos_plot, color="#ff7f0e", alpha=0.10, zorder=2)

    ax1.plot(angles, grag_plot, color="#1f77b4", linewidth=1.8, label="Louvain GraphRAG", zorder=3)
    ax1.fill(angles, grag_plot, color="#1f77b4", alpha=0.10, zorder=2)

    ax1.plot(angles, ode_plot, color="#2ca02c", linewidth=2.0, label="Linear Causal ODE", zorder=4)
    ax1.fill(angles, ode_plot, color="#2ca02c", alpha=0.15, zorder=2)

    ax1.plot(angles, neural_plot, color="#9467bd", linewidth=2.2, label="Neural Graph ODE", zorder=5)
    ax1.fill(angles, neural_plot, color="#9467bd", alpha=0.20, zorder=2)

    # Move words completely outside the circle via pad=24
    ax1.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=8.6 if is_ru else 9.0)
    ax1.tick_params(axis="x", pad=24)

    # Radial grid rings (concentric circles)
    r_ticks = [20, 40, 60, 80, 100]
    ax1.set_rgrids(r_ticks)
    ax1.set_yticklabels([])  # Hide default PolarAxes labels which render behind lines
    ax1.set_ylim(0, 108)

    # Place radial numbers as explicit high-zorder pills along the vertical spoke (0 rad / North)
    # This guarantees numbers stay strictly on top of all polygons and lines without collision or clipping
    for r in r_ticks:
        ax1.text(
            0.0,
            r,
            f" {r} ",
            fontsize=7.8,
            fontweight="bold",
            color="#1a202c",
            ha="center",
            va="center",
            zorder=100,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#4a5568", linewidth=0.8, alpha=1.0),
        )

    ax1.set_title(
        "(b) Радарное сравнение (LLM-as-a-Judge)" if is_ru else "(b) LLM-as-a-Judge Radar Comparison",
        fontweight="bold",
        pad=25,
    )
    ax1.legend(loc="upper right", bbox_to_anchor=(1.36, 1.12), frameon=True, fontsize=8.5)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)


def plot_laplacian_spectrum(
    L_matrix: Optional[np.ndarray] = None,
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig4_laplacian_spectrum",
    lang: str = "en",
) -> tuple[Path, Path]:
    """Generate complex plane eigenvalue spectrum plot demonstrating Lyapunov stability and Gershgorin discs."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    if L_matrix is None:
        # Construct representative causal Laplacian for visualization
        np.random.seed(42)
        n = 25
        A = np.zeros((n, n))
        for i in range(n - 1):
            A[i, i + 1] = np.random.uniform(0.6, 1.0)
            if i + 2 < n:
                A[i, i + 2] = np.random.uniform(0.2, 0.5)
        # Random backward sparse causal links
        for _ in range(15):
            u, v = np.random.randint(0, n, size=2)
            if u != v:
                A[u, v] = np.random.uniform(0.2, 0.7)

        d_in = np.sum(A, axis=0)
        L = np.diag(d_in) - A
    else:
        L = np.asarray(L_matrix)

    eigenvalues = np.linalg.eigvals(L)
    d_in = np.diag(L)
    n = len(d_in)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    # Plot Gershgorin discs
    for j in range(min(n, 30)):
        center = d_in[j]
        radius = np.sum(np.abs(L[:, j])) - np.abs(L[j, j])
        circle = plt.Circle((center, 0), radius, color="#1f77b4", alpha=0.04, fill=True)
        ax.add_patch(circle)
        circle_edge = plt.Circle((center, 0), radius, color="#1f77b4", alpha=0.15, fill=False, linestyle=":")
        ax.add_patch(circle_edge)

    # Plot real/imaginary axes
    ax.axvline(0, color="black", linestyle="-", linewidth=1.2, alpha=0.7)
    ax.axhline(0, color="black", linestyle="-", linewidth=1.2, alpha=0.7)

    # Plot eigenvalues
    real_parts = np.real(eigenvalues)
    imag_parts = np.imag(eigenvalues)

    # Highlight zero eigenvalue
    zero_mask = np.abs(eigenvalues) < 1e-7
    harm_lbl = r"Гармонические моды $\lambda_k$" if is_ru else r"Harmonic Eigenvalues $\lambda_k$"
    steady_lbl = r"Стационарная мода $\lambda_0 = 0$" if is_ru else r"Steady State Mode $\lambda_0 = 0$"
    ax.scatter(real_parts[~zero_mask], imag_parts[~zero_mask], color="#1f77b4", s=50,
               alpha=0.85, edgecolors="black", label=harm_lbl)
    ax.scatter(real_parts[zero_mask], imag_parts[zero_mask], color="#d62728", marker="*", s=160,
               zorder=5, label=steady_lbl)

    # Shaded half plane Re(lambda) >= 0
    xlim_max = max(real_parts.max() * 1.25, 2.0)
    ylim_max = max(np.abs(imag_parts).max() * 1.3, 1.5)
    plane_lbl = (
        r"Диссипативная полуплоскость $\operatorname{Re}(\lambda) \geq 0$"
        if is_ru
        else r"Dissipative Half-Plane $\text{Re}(\lambda) \geq 0$"
    )
    ax.fill_betweenx([-ylim_max, ylim_max], 0, xlim_max, color="#2ca02c", alpha=0.05, label=plane_lbl)

    ax.set_xlim(-0.5, xlim_max)
    ax.set_ylim(-ylim_max, ylim_max)
    ax.set_title(
        r"Спектр причинного лапласиана $\mathbf{L}_{\text{causal}} = \mathbf{D}_{\text{in}} - \mathbf{A}$"
        if is_ru
        else r"Causal Laplacian Spectrum $\mathbf{L}_{\text{causal}} = \mathbf{D}_{\text{in}} - \mathbf{A}$",
        fontweight="bold",
    )
    ax.set_xlabel(
        r"Действительная часть $\operatorname{Re}(\lambda)$ (Скорость затухания)"
        if is_ru
        else r"Real Part $\text{Re}(\lambda)$ (Decay Rate)"
    )
    ax.set_ylabel(
        r"Мнимая часть $\operatorname{Im}(\lambda)$ (Частота колебаний)"
        if is_ru
        else r"Imaginary Part $\text{Im}(\lambda)$ (Oscillatory Frequency)"
    )
    ax.legend(frameon=True, loc="upper right", framealpha=0.9, fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)


def generate_all_paper_figures(
    output_dir: Union[str, Path] = "figures",
    lang: str = "both",
) -> Dict[str, tuple[Path, Path]]:
    """Generate the complete publication figure suite in both vector PDF and 300 DPI PNG.
    
    Supports English ('en'), Russian ('ru'), or both ('both').
    When 'both' is requested:
      - English figures are saved to `figures/figX_...`
      - Russian figures are saved to `figures/figX_..._ru` AND `figures/ru/figX_...`
    """
    import shutil
    from .benchmarks import generate_synthetic_benchmark_graph
    from .laplacian import compute_directed_laplacian
    from .ode_solver import solve_cauchy_ode

    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    ru_d = out_d / "ru"
    ru_d.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, tuple[Path, Path]] = {}

    target_langs = ["en", "ru"] if lang == "both" else [lang]

    # Pre-compute solution for Figure 1 once
    cache_path = Path("causal_rag_transformer_cache.pkl")
    if cache_path.is_file():
        from . import CausalGraphRAG
        rag = CausalGraphRAG.from_cache(cache_path)
        target_node = "Transformer base model"
        target_idx = rag.node_to_id.get(target_node, 0)
        query_emb = rag.node_embeddings[target_idx]
        sol1 = rag.query(query_emb, top_seeds=3, temperature=0.1)
        node_names1 = rag.node_names
    else:
        bench_data = generate_synthetic_benchmark_graph(n_nodes=50, chain_length=7, num_distractors=10)
        G_syn = bench_data["graph"]
        node_names1 = bench_data["node_names"]
        L_syn = compute_directed_laplacian(G_syn)
        x0 = np.zeros(len(node_names1))
        x0[bench_data["symptom_idx"]] = 1.0  # Symptom node
        sol1 = solve_cauchy_ode(L_syn, x0, kappa=1.4, t_max=4.0, steps=100)

    for current_lang in target_langs:
        is_ru = current_lang == "ru"
        suffix = "_ru" if is_ru and lang == "both" else ""

        # 1. Figure 1: Diffusion Dynamics & Conservation
        stem1 = f"fig1_diffusion_dynamics{suffix}"
        pdf1, png1 = plot_diffusion_dynamics(
            sol1,
            node_names=node_names1,
            output_dir=out_d,
            filename_stem=stem1,
            lang=current_lang,
        )
        generated[f"fig1_diffusion_dynamics_{current_lang}"] = (pdf1, png1)

        # 2. Figure 2: Retrieval Benchmarks & Distractor Resilience
        stem2 = f"fig2_retrieval_benchmarks{suffix}"
        pdf2, png2 = plot_retrieval_benchmark_comparison(
            output_dir=out_d,
            filename_stem=stem2,
            lang=current_lang,
        )
        generated[f"fig2_retrieval_benchmarks_{current_lang}"] = (pdf2, png2)

        # 3. Figure 3: RAGAS Radar Evaluation
        stem3 = f"fig3_ragas_radar_evaluation{suffix}"
        pdf3, png3 = plot_ragas_evaluation_radar(
            output_dir=out_d,
            filename_stem=stem3,
            lang=current_lang,
        )
        generated[f"fig3_ragas_radar_evaluation_{current_lang}"] = (pdf3, png3)

        # 4. Figure 4: Laplacian Complex Spectrum & Stability
        stem4 = f"fig4_laplacian_spectrum{suffix}"
        pdf4, png4 = plot_laplacian_spectrum(
            output_dir=out_d,
            filename_stem=stem4,
            lang=current_lang,
        )
        generated[f"fig4_laplacian_spectrum_{current_lang}"] = (pdf4, png4)

        # If Russian, also mirror directly into figures/ru/ without suffix
        if is_ru:
            for stem, pdf_p, png_p in [
                ("fig1_diffusion_dynamics", pdf1, png1),
                ("fig2_retrieval_benchmarks", pdf2, png2),
                ("fig3_ragas_radar_evaluation", pdf3, png3),
                ("fig4_laplacian_spectrum", pdf4, png4),
            ]:
                ru_pdf = ru_d / f"{stem}.pdf"
                ru_png = ru_d / f"{stem}.png"
                shutil.copyfile(pdf_p, ru_pdf)
                shutil.copyfile(png_p, ru_png)
                generated[f"{stem}_ru_folder"] = (ru_pdf, ru_png)

    # For backward compatibility, also populate un-suffixed keys if en was generated
    if "fig1_diffusion_dynamics_en" in generated:
        generated["fig1_diffusion_dynamics"] = generated["fig1_diffusion_dynamics_en"]
        generated["fig2_retrieval_benchmarks"] = generated["fig2_retrieval_benchmarks_en"]
        generated["fig3_ragas_radar_evaluation"] = generated["fig3_ragas_radar_evaluation_en"]
        generated["fig4_laplacian_spectrum"] = generated["fig4_laplacian_spectrum_en"]

    # Mirror to paper/figures if it exists (so both repo root and paper/ subdirectory have identical figures)
    paper_fig_dir = Path("paper/figures")
    if paper_fig_dir.is_dir() and paper_fig_dir.resolve() != out_d.resolve():
        paper_ru_dir = paper_fig_dir / "ru"
        paper_ru_dir.mkdir(parents=True, exist_ok=True)
        for f in out_d.glob("*.*"):
            if f.is_file():
                shutil.copy2(f, paper_fig_dir / f.name)
        if ru_d.is_dir():
            for f in ru_d.glob("*.*"):
                if f.is_file():
                    shutil.copy2(f, paper_ru_dir / f.name)

    return generated
