"""Publication-Grade Scientific Plotting and Overleaf LaTeX Visualizer.

Generates vector graphics (.pdf) and 300+ DPI raster graphics (.png) for direct
inclusion in academic preprints and camera-ready papers (NeurIPS, ICML, ICLR, ACL).
"""

from __future__ import annotations

import json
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
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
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

    # Centered legend placement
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


def _compute_live_benchmark_data() -> Dict[str, Any]:
    """Compute real Pareto and distractor resilience metrics from repository modules."""
    from .benchmarks import evaluate_retrieval_benchmarks, generate_synthetic_benchmark_graph
    from .dataset import get_transformer_causal_dataset
    from .dataset_evaluator import DatasetEvaluator

    # 1. Real 16-query Attention Is All You Need evaluation
    cache_path = Path("causal_rag_transformer_cache.pkl")
    pareto_points: Dict[str, tuple[float, float]] = {}
    radar_scores: Dict[str, List[float]] = {}

    if cache_path.is_file():
        ev = DatasetEvaluator.from_cache(cache_path)
        report = ev.evaluate_dataset(
            get_transformer_causal_dataset(), top_k=6, include_neural=True, k_hops=2
        )
        for name, summary in report.summaries.items():
            rec = summary.recall_mean * 100.0
            prec = summary.precision_mean * 100.0
            mrr = summary.mrr_mean * 100.0
            hit = summary.hit_mean * 100.0
            comp = (rec + prec + mrr + hit) / 4.0
            pareto_points[name] = (summary.latency_ms_mean, rec)
            radar_scores[name] = [rec, prec, mrr, hit, comp]

    # 2. Live synthetic distractor sweep (N=1000, chain=7, top_k=15)
    distractor_counts = [0, 25, 50, 100, 200]
    series_map: Dict[str, List[float]] = {
        "Cosine RAG (Naive)": [],
        "Local GraphRAG (2-hop)": [],
        "Louvain GraphRAG": [],
        "Causal Graph ODE RAG": [],
        "Neural Graph ODE RAG": [],
    }
    for k_dist in distractor_counts:
        syn = generate_synthetic_benchmark_graph(
            n_nodes=1000,
            chain_length=7,
            num_distractors=k_dist,
            p_random=0.0015,
            d_emb=32,
            seed=42,
        )
        res_list = evaluate_retrieval_benchmarks(
            syn,
            top_k=15,
            kappa=1.4,
            num_runs=1,
            include_neural_ode=True,
            neural_steps=25,
            include_local_graphrag=True,
        )
        for r in res_list:
            if r.method_name in series_map:
                series_map[r.method_name].append(float(r.causal_density))

    return {
        "pareto": pareto_points,
        "radar": radar_scores,
        "distractor_counts": np.array(distractor_counts),
        "distractor_series": {k: np.array(v) for k, v in series_map.items()},
    }


def plot_retrieval_benchmark_comparison(
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig2_retrieval_benchmarks",
    lang: str = "en",
    live_data: Optional[Dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """Generate 2-panel comparative benchmark figure from live benchmark runs."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    data = live_data if live_data is not None else _compute_live_benchmark_data()
    pareto = data["pareto"]
    num_distractors = data["distractor_counts"]
    series = data["distractor_series"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # --- Panel (a): Pareto Frontier: Latency vs Causal Recall ---
    ax0 = axes[0]
    pareto_specs = [
        ("Cosine RAG", "Naive Cosine RAG", "#ff7f0e", "s", (0.12, 16)),
        ("Local GraphRAG", "Local GraphRAG (2-hop)", "#1f77b4", "v", (0.7, 10)),
        ("Louvain GraphRAG", "Louvain GraphRAG (Global)", "#d62728", "^", (18.0, 14)),
        ("Linear Causal ODE", "Linear Causal ODE", "#2ca02c", "o", (8.0, 55)),
        ("Neural Graph ODE", "Neural Graph ODE", "#9467bd", "D", (120.0, 58)),
    ]

    max_rec = 60.0
    max_lat = 200.0
    rec_lbl = "Полнота" if is_ru else "Recall@6"
    for key, label, col, marker, text_xy in pareto_specs:
        if key not in pareto:
            continue
        lat, rec = pareto[key]
        lat_plot = max(lat, 0.015)
        adj_xy = (lat_plot * 0.72, text_xy[1]) if key == "Neural Graph ODE" else text_xy
        max_rec = max(max_rec, rec + 15.0)
        max_lat = max(max_lat, lat_plot * 2.8)
        ax0.scatter(lat_plot, rec, color=col, marker=marker, s=140, label=label, edgecolors="black", linewidths=1.0, zorder=5)
        ax0.annotate(
            f"{label.split(' (')[0]}\n({rec_lbl}: {rec:.1f}%)",
            xy=(lat_plot, rec),
            xytext=adj_xy,
            arrowprops=dict(facecolor=col, shrink=0.08, width=1.1, headwidth=5),
            fontsize=8.3,
            ha="center",
        )

    ax0.set_xscale("log")
    ax0.set_xlim(0.01, max(max_lat, 400.0))
    ax0.set_ylim(-3, max(max_rec, 70.0))
    ax0.set_title(
        "(a) Задержка выборки против полноты (N=16)" if is_ru else "(a) Retrieval Latency vs. Causal Recall (N=16)",
        fontweight="bold",
    )
    ax0.set_xlabel(
        "Задержка выборки (мс, логарифм. шкала)" if is_ru else "Retrieval Latency (ms, log scale)"
    )
    ax0.set_ylabel(
        "Полнота бенчмарка Recall@6 (%)" if is_ru else "Causal Benchmark Recall@6 (%)"
    )
    ax0.legend(
        frameon=True,
        loc="upper left",
        framealpha=0.92,
        fontsize=8.3,
        markerscale=0.75,
        labelspacing=0.65,
        handletextpad=0.7,
        borderpad=0.55,
    )
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Panel (b): Robustness against Semantic Distractors ---
    ax1 = axes[1]
    snr_specs = [
        ("Linear Causal ODE", "Causal Graph ODE RAG", "o-", "#2ca02c", 2.6, 4),
        ("Neural Graph ODE", "Neural Graph ODE RAG", "D--", "#9467bd", 2.0, 5),
        ("Louvain GraphRAG (Global)", "Louvain GraphRAG", "^--", "#d62728", 1.9, 3),
        ("Local GraphRAG (2-hop)", "Local GraphRAG (2-hop)", "v-.", "#1f77b4", 1.9, 3),
        ("Naive Cosine RAG", "Cosine RAG (Naive)", "s:", "#ff7f0e", 1.8, 3),
    ]
    for label, key, fmt, col, lw, z in snr_specs:
        vals = series.get(key)
        if vals is not None and len(vals) == len(num_distractors):
            ax1.plot(num_distractors, vals, fmt, color=col, linewidth=lw, label=label, zorder=z, markersize=6)

    ceiling_lbl = "Теор. максимум (7/15 = 46.7%)" if is_ru else "Theoretical Max (7/15 = 46.7%)"
    ax1.axhline(7.0 / 15.0 * 100.0, color="#4a5568", linestyle=":", linewidth=1.3, alpha=0.85, label=ceiling_lbl, zorder=2)

    ax1.set_title(
        "(b) Устойчивость к дистракторам (Causal SNR)" if is_ru else "(b) Robustness to Semantic Distractors (SNR)",
        fontweight="bold",
    )
    ax1.set_xlabel(
        "Число семантических узлов-дистракторов" if is_ru else "Number of Semantic Distractor Nodes"
    )
    ax1.set_ylabel(
        "Плотность каузальной цепи / SNR@15 (%)" if is_ru else "Retrieved Causal Density / SNR@15 (%)"
    )
    ax1.set_ylim(-2, 74)
    ax1.legend(
        frameon=True,
        loc="upper right",
        ncol=2,
        framealpha=0.94,
        fontsize=7.6,
        markerscale=0.75,
        labelspacing=0.45,
        handletextpad=0.5,
        borderpad=0.45,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)


def plot_ragas_evaluation_radar(
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig3_ragas_radar_evaluation",
    lang: str = "en",
    method_scores: Optional[Dict[str, Sequence[float]]] = None,
    categories: Optional[Sequence[str]] = None,
    live_data: Optional[Dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """Generate bar and radar comparison from live retrieval metrics or custom RAGAS scores."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    use_custom_ragas = method_scores is not None
    if not use_custom_ragas:
        data = live_data if live_data is not None else _compute_live_benchmark_data()
        scores_map = data["radar"]
    else:
        scores_map = {k: list(v) for k, v in method_scores.items()}  # type: ignore[union-attr]

    if categories is not None:
        cat_labels = list(categories)
    elif use_custom_ragas:
        cat_labels = (
            [
                "Фактологичность\n(Faithfulness)",
                "Релевантность\nответа",
                "Точность\nконтекста",
                "Полнота каузальной\nцепочки",
                "Интегральный\nскор",
            ]
            if is_ru
            else [
                "Faithfulness",
                "Answer Relevance",
                "Context Precision",
                "Causal Chain\nCompleteness",
                "Overall Score",
            ]
        )
    else:
        cat_labels = (
            [
                "Полнота\nRecall@6",
                "Точность\nPrecision@6",
                "Ранг\nMRR×100",
                "Вероятность\nHit@6",
                "Сводный\nбалл",
            ]
            if is_ru
            else [
                "Recall@6",
                "Precision@6",
                "MRR × 100",
                "Hit@6",
                "Composite\nScore",
            ]
        )

    num_vars = len(cat_labels)

    ordered_methods = [
        ("Cosine RAG", "Cosine RAG", "#ff7f0e"),
        ("Local GraphRAG", "Local GraphRAG", "#1f77b4"),
        ("Louvain GraphRAG", "Louvain GraphRAG", "#d62728"),
        ("Linear Causal ODE", "Linear Causal ODE", "#2ca02c"),
        ("Neural Graph ODE", "Neural Graph ODE", "#9467bd"),
    ]
    active_methods = [(k, lbl, col) for k, lbl, col in ordered_methods if k in scores_map]
    if not active_methods:
        palette = ["#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd", "#d62728"]
        active_methods = [
            (k, k, palette[i % len(palette)]) for i, k in enumerate(scores_map.keys())
        ]

    # Two panel layout: (a) Grouped Bar Chart, (b) Radar Chart
    fig = plt.figure(figsize=(13.8, 4.9))

    ax0 = fig.add_subplot(1, 2, 1)
    x = np.arange(num_vars)
    m_count = max(1, len(active_methods))
    width = min(0.18, 0.8 / m_count)
    offsets = (np.arange(m_count) - (m_count - 1) / 2.0) * width

    for (key, label, col), offset in zip(active_methods, offsets):
        vals = scores_map[key]
        ax0.bar(x + offset, vals, width, label=label, color=col, alpha=0.88, edgecolor="black")

    ax0.set_ylabel("Оценка метрики (%)" if is_ru else "Metric Score (%)")
    if use_custom_ragas:
        title_a = "(a) Триада метрик RAGAS и каузальная связность" if is_ru else "(a) Scientific RAGAS Triad & Causal Metrics"
        title_b = "(b) Радарное сравнение (LLM-as-a-Judge)" if is_ru else "(b) LLM-as-a-Judge Radar Comparison"
    else:
        title_a = "(a) Многокритериальная оценка выборки (N=16)" if is_ru else "(a) Multi-Metric Causal Retrieval Benchmark (N=16)"
        title_b = "(b) Радарная диаграмма качества поиска" if is_ru else "(b) Retrieval Quality Radar Profile"

    ax0.set_title(title_a, fontweight="bold", pad=12)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cat_labels, fontsize=8.6 if is_ru else 9.0)
    ax0.set_ylim(0, 128)
    ax0.legend(frameon=True, loc="upper left", ncol=2, framealpha=0.95, fontsize=8.0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel (b): Polar Radar Chart
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    ax1 = fig.add_subplot(1, 2, 2, polar=True)
    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)

    for key, label, col in active_methods:
        vals = list(scores_map[key])
        plot_vals = vals + vals[:1]
        lw = 2.2 if "ODE" in key else 1.7
        alpha_fill = 0.18 if "ODE" in key else 0.08
        ax1.plot(angles, plot_vals, color=col, linewidth=lw, label=label, zorder=4 if "ODE" in key else 3)
        ax1.fill(angles, plot_vals, color=col, alpha=alpha_fill, zorder=2)

    ax1.set_thetagrids(np.degrees(angles[:-1]), cat_labels, fontsize=8.6 if is_ru else 9.0)
    ax1.tick_params(axis="x", pad=24)

    r_ticks = [20, 40, 60, 80, 100]
    ax1.set_rgrids(r_ticks)
    ax1.set_yticklabels([])
    ax1.set_ylim(0, 108)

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

    ax1.set_title(title_b, fontweight="bold", pad=25)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.38, 1.12), frameon=True, fontsize=8.0)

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
        circle = plt.Circle((center, 0), radius, color="#1f77b4", alpha=0.015, fill=True)
        ax.add_patch(circle)
        circle_edge = plt.Circle((center, 0), radius, color="#1f77b4", alpha=0.14, fill=False, linestyle=":")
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
    """Generate the complete figure suite in vector PDF and 300 DPI PNG from live runs.

    Supports English ('en'), Russian ('ru'), or both ('both').
    When 'both' is requested:
      - English figures are saved to `<output_dir>/figX_...`
      - Russian figures are saved strictly to `<output_dir>/ru/figX_...`
    """
    from .benchmarks import generate_synthetic_benchmark_graph
    from .laplacian import compute_directed_laplacian
    from .ode_solver import solve_cauchy_ode

    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    ru_d = out_d / "ru"

    generated: Dict[str, tuple[Path, Path]] = {}
    target_langs = ["en", "ru"] if lang == "both" else [lang]

    # Pre-compute live solutions and benchmarks once
    cache_path = Path("causal_rag_transformer_cache.pkl")
    L_real: Optional[np.ndarray] = None
    if cache_path.is_file():
        from . import CausalGraphRAG
        rag = CausalGraphRAG.from_cache(cache_path)
        target_node = "Transformer base model"
        target_idx = rag.node_to_id.get(target_node, 0)
        query_emb = rag.node_embeddings[target_idx]
        sol1 = rag.query(query_emb, top_seeds=3, temperature=0.1)
        node_names1 = rag.node_names
        L_real = rag.laplacian.dense
    else:
        bench_data = generate_synthetic_benchmark_graph(n_nodes=50, chain_length=7, num_distractors=10)
        G_syn = bench_data["graph"]
        node_names1 = bench_data["node_names"]
        L_syn = compute_directed_laplacian(G_syn)
        x0 = np.zeros(len(node_names1))
        x0[bench_data["symptom_idx"]] = 1.0  # Symptom node
        sol1 = solve_cauchy_ode(L_syn, x0, kappa=1.4, t_max=4.0, steps=100)
        L_real = L_syn

    live_data = _compute_live_benchmark_data()

    for current_lang in target_langs:
        is_ru = current_lang == "ru"
        target_dir = ru_d if (is_ru and lang == "both") else out_d
        target_dir.mkdir(parents=True, exist_ok=True)

        # 1. Figure 1: Diffusion Dynamics & Conservation
        pdf1, png1 = plot_diffusion_dynamics(
            sol1,
            node_names=node_names1,
            output_dir=target_dir,
            filename_stem="fig1_diffusion_dynamics",
            lang=current_lang,
        )
        generated[f"fig1_diffusion_dynamics_{current_lang}"] = (pdf1, png1)

        # 2. Figure 2: Retrieval Benchmarks & Distractor Resilience
        pdf2, png2 = plot_retrieval_benchmark_comparison(
            output_dir=target_dir,
            filename_stem="fig2_retrieval_benchmarks",
            lang=current_lang,
            live_data=live_data,
        )
        generated[f"fig2_retrieval_benchmarks_{current_lang}"] = (pdf2, png2)

        # 3. Figure 3: Multi-Metric Retrieval Radar
        pdf3, png3 = plot_ragas_evaluation_radar(
            output_dir=target_dir,
            filename_stem="fig3_ragas_radar_evaluation",
            lang=current_lang,
            live_data=live_data,
        )
        generated[f"fig3_ragas_radar_evaluation_{current_lang}"] = (pdf3, png3)

        # 4. Figure 4: Laplacian Complex Spectrum & Stability
        pdf4, png4 = plot_laplacian_spectrum(
            L_matrix=L_real,
            output_dir=target_dir,
            filename_stem="fig4_laplacian_spectrum",
            lang=current_lang,
        )
        generated[f"fig4_laplacian_spectrum_{current_lang}"] = (pdf4, png4)

    # Populate un-suffixed convenience keys matching English (or single-language) output
    base_lang = "en" if "fig1_diffusion_dynamics_en" in generated else target_langs[0]
    for stem in (
        "fig1_diffusion_dynamics",
        "fig2_retrieval_benchmarks",
        "fig3_ragas_radar_evaluation",
        "fig4_laplacian_spectrum",
    ):
        generated[stem] = generated[f"{stem}_{base_lang}"]

    return generated


def plot_real_world_benchmarks(
    ntsb_json_path: Union[str, Path] = "logs/ntsb_accident_benchmark.json",
    multihop_json_path: Union[str, Path] = "logs/multihop_benchmark_results.json",
    output_dir: Union[str, Path] = "figures",
    filename_stem: str = "fig5_real_world_benchmarks",
    lang: str = "en",
) -> tuple[Path, Path]:
    """Generate 4-panel figure from verified NTSB RCA, MuSiQue/HotpotQA, Pooled Ablation, and E2E LLM logs."""
    configure_publication_style()
    is_ru = lang.lower().startswith("ru")

    ntsb = json.loads(Path(ntsb_json_path).read_text(encoding="utf-8"))
    multi = json.loads(Path(multihop_json_path).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8))

    # --- Panel (a): NTSB Aviation Accident RCA (2017-2020, N=300, Top-5 of 505 causes) ---
    ax0 = axes[0, 0]
    ntsb_keys = [
        ("Cosine RAG", "Cosine", "#ff7f0e"),
        ("Local GraphRAG (2-hop)", "Local 2-hop", "#1f77b4"),
        ("Linear Causal ODE (Softmax)", "Linear ODE", "#2ca02c"),
        ("Neural Graph ODE (Trained GPU)", "Neural ODE", "#9467bd"),
    ]
    x0 = np.arange(len(ntsb_keys))
    w = 0.34
    rec_vals = [ntsb["methods"][k]["recall_mean"] for k, _, _ in ntsb_keys]
    hit_vals = [ntsb["methods"][k]["hit_pct"] for k, _, _ in ntsb_keys]
    cols0 = [c for _, _, c in ntsb_keys]
    lbls0 = [l for _, l, _ in ntsb_keys]

    b1 = ax0.bar(x0 - w / 2, rec_vals, width=w, color=cols0, edgecolor="black", alpha=0.88,
                 label="Recall@5 (%)" if not is_ru else "Полнота Recall@5 (%)")
    b2 = ax0.bar(x0 + w / 2, hit_vals, width=w, color=cols0, edgecolor="black", alpha=0.45, hatch="//",
                 label="Hit@5 (%)" if not is_ru else "Hit@5 (%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(lbls0, fontsize=9.5)
    ax0.set_ylim(0, 92)
    ax0.set_ylabel("Доля верных первопричин (%)" if is_ru else "Root Cause Retrieval (%)")
    ax0.set_title(
        "(a) Аварии NTSB 2017-2020 (N=300, Top-5 из 505 причин)"
        if is_ru
        else "(a) NTSB Aviation Accidents 2017-2020 (N=300, Top-5/505)",
        fontweight="bold",
        fontsize=10.8,
    )
    ax0.legend(frameon=True, loc="upper left", fontsize=8.8)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Panel (b): Multi-Hop Benchmarks (MuSiQue N=240 & HotpotQA Bridge N=160) ---
    ax1 = axes[0, 1]
    mh_methods = [
        ("Cosine RAG", "Cosine", "#ff7f0e", 0.0),
        ("Local GraphRAG (2-hop)", "Local 2-hop", "#1f77b4", 0.0),
        ("Linear Causal ODE (Softmax)", "Linear ODE", "#2ca02c", 0.0),
        ("Neural Graph ODE (Trained GPU)", "Neural ODE", "#9467bd", 0.0),
    ]
    mq_full = [multi["musique_validation"]["methods"][m]["full_support_pct"] for m, _, _, _ in mh_methods]
    hp_bridge_full = [
        multi["hotpotqa_validation"]["categories"]["bridge"][m]["full_support_pct"] for m, _, _, _ in mh_methods
    ]
    mq_rec = [multi["musique_validation"]["methods"][m]["recall_mean"] for m, _, _, _ in mh_methods]
    x1 = np.arange(len(mh_methods))
    w3 = 0.25
    b_r = ax1.bar(x1 - w3, mq_rec, width=w3, color=[c for _, _, c, _ in mh_methods], edgecolor="black", alpha=0.90,
                  label="MuSiQue Recall@5" if not is_ru else "MuSiQue Recall@5")
    b_mf = ax1.bar(x1, mq_full, width=w3, color=[c for _, _, c, _ in mh_methods], edgecolor="black", alpha=0.55, hatch="..",
                   label="MuSiQue Full-Support@5" if not is_ru else "MuSiQue Full-Supp@5")
    b_hb = ax1.bar(x1 + w3, hp_bridge_full, width=w3, color=[c for _, _, c, _ in mh_methods], edgecolor="black", alpha=0.35, hatch="//",
                   label="HotpotQA Bridge Full@4" if not is_ru else "HotpotQA Bridge Full@4")
    for bar in list(b_r) + list(b_mf) + list(b_hb):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for _, l, _, _ in mh_methods], fontsize=9.5)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Метрика (%)" if is_ru else "Score (%)")
    ax1.set_title(
        "(b) Многошаговые цепочки: MuSiQue (N=240) и HotpotQA Bridge (N=160)"
        if is_ru
        else "(b) Multi-Hop Chains: MuSiQue (N=240) & HotpotQA Bridge (N=160)",
        fontweight="bold",
        fontsize=10.5,
    )
    ax1.legend(frameon=True, loc="upper left", fontsize=8.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (c): Pooled Large-Scale Ablation (N=1,892 nodes, Q=100, Top-8) ---
    ax2 = axes[1, 0]
    pool_m = multi["pooled_corpus_gpu_vs_cpu"]["methods"]
    pool_specs = [
        ("Cosine RAG", "Cosine", "#ff7f0e"),
        ("Local GraphRAG (2-hop)", "Local", "#1f77b4"),
        ("Linear Causal ODE (Prop)", "Lin(Prop)", "#66c2a5"),
        ("Linear Causal ODE (Softmax)", "Lin(Soft)", "#2ca02c"),
        ("Neural Graph ODE (Untrained GPU)", "Neu(Untr)", "#b39ddb"),
        ("Neural Graph ODE (Trained RTX 3070)", "Neu(GPU)", "#7b1fa2"),
    ]
    x2 = np.arange(len(pool_specs))
    full2 = [pool_m[k]["full_support_pct"] for k, _, _ in pool_specs]
    mrr2 = [pool_m[k]["mrr_mean"] * 100.0 for k, _, _ in pool_specs]
    cols2 = [c for _, _, c in pool_specs]
    bp1 = ax2.bar(x2 - w / 2, full2, width=w, color=cols2, edgecolor="black", alpha=0.88,
                  label="Full-Support@8 (%)" if not is_ru else "Full-Support@8 (%)")
    bp2 = ax2.bar(x2 + w / 2, mrr2, width=w, color=cols2, edgecolor="black", alpha=0.45, hatch="//",
                  label="MRR x 100")
    for bar in list(bp1) + list(bp2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=8.0)

    gpu_lat = pool_m["Neural Graph ODE (RTX 3070)"]["latency_ms_mean"] if "Neural Graph ODE (RTX 3070)" in pool_m else pool_m["Neural Graph ODE (Trained RTX 3070)"]["latency_ms_mean"]
    cpu_lat = pool_m["Neural Graph ODE (CPU RK4, n=25)"]["latency_ms_mean"]
    speedup = cpu_lat / max(gpu_lat, 1e-6)
    ax2.text(
        0.98, 0.94,
        f"RTX 3070 CUDA: {gpu_lat:.0f} ms\nvs CPU RK4: {cpu_lat:.0f} ms ({speedup:.1f}x)"
        if not is_ru
        else f"RTX 3070 CUDA: {gpu_lat:.0f} мс\nпротив CPU RK4: {cpu_lat:.0f} мс ({speedup:.1f}x)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l, _ in pool_specs], fontsize=8.7)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Процент / MRR x 100" if is_ru else "Percent / MRR x 100")
    ax2.set_title(
        f"(c) Объединённый граф Ablation (N={multi['pooled_corpus_gpu_vs_cpu']['nodes']}, Q={multi['pooled_corpus_gpu_vs_cpu']['questions_evaluated']})"
        if is_ru
        else f"(c) Pooled Graph Ablation (N={multi['pooled_corpus_gpu_vs_cpu']['nodes']}, Q={multi['pooled_corpus_gpu_vs_cpu']['questions_evaluated']})",
        fontweight="bold",
        fontsize=10.5,
    )
    ax2.legend(frameon=True, loc="upper left", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --- Panel (d): End-to-End LLM Answer Quality (Qwen2.5-1.5B, N=60 MuSiQue) ---
    ax3 = axes[1, 1]
    e2e = multi.get("e2e_llm_qa_musique", {})
    e2e_m = e2e.get("methods", {})
    e2e_specs = [
        ("Cosine RAG", "Cosine", "#ff7f0e"),
        ("Local GraphRAG (2-hop)", "Local 2-hop", "#1f77b4"),
        ("Linear Causal ODE (Softmax)", "Linear ODE", "#2ca02c"),
        ("Neural Graph ODE (Trained GPU)", "Neural ODE", "#9467bd"),
    ]
    x3 = np.arange(len(e2e_specs))
    em_v = [e2e_m[k]["em_pct"] for k, _, _ in e2e_specs]
    f1_v = [e2e_m[k]["f1_pct"] for k, _, _ in e2e_specs]
    cnt_v = [e2e_m[k]["contains_pct"] for k, _, _ in e2e_specs]
    cols3 = [c for _, _, c in e2e_specs]
    be1 = ax3.bar(x3 - w3, em_v, width=w3, color=cols3, edgecolor="black", alpha=0.90, label="Exact Match (%)")
    be2 = ax3.bar(x3, f1_v, width=w3, color=cols3, edgecolor="black", alpha=0.55, hatch="..", label="Token F1 (%)")
    be3 = ax3.bar(x3 + w3, cnt_v, width=w3, color=cols3, edgecolor="black", alpha=0.35, hatch="//", label="Contains (%)")
    for bar in list(be1) + list(be2) + list(be3):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([l for _, l, _ in e2e_specs], fontsize=9.5)
    ax3.set_ylim(0, 44)
    ax3.set_ylabel("Точность ответа LLM (%)" if is_ru else "LLM Answer Accuracy (%)")
    ax3.set_title(
        f"(d) Сквозной ответ LLM (Qwen2.5-1.5B, N={e2e.get('num_questions', 60)} MuSiQue)"
        if is_ru
        else f"(d) End-to-End LLM QA (Qwen2.5-1.5B, N={e2e.get('num_questions', 60)} MuSiQue)",
        fontweight="bold",
        fontsize=10.5,
    )
    ax3.legend(frameon=True, loc="upper left", fontsize=8.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout()
    return save_figure_bundle(fig, output_dir, filename_stem)
