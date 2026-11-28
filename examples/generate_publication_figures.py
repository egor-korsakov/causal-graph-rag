"""Generate bilingual research figures (vector PDF and 300 DPI PNG) from live evaluations."""

from pathlib import Path
from causal_rag import generate_all_paper_figures
from causal_rag.visualizer import plot_real_world_benchmarks


def main():
    print("=" * 80)
    print("GENERATING BILINGUAL FIGURES FROM LIVE BENCHMARK RUNS")
    print("=" * 80)

    output_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.resolve()}\n")

    figures = generate_all_paper_figures(output_dir=output_dir, lang="both")
    ntsb_json = Path("logs/ntsb_accident_benchmark.json")
    multi_json = Path("logs/multihop_benchmark_results.json")
    if ntsb_json.is_file() and multi_json.is_file():
        figures["fig5_real_world_benchmarks_en"] = plot_real_world_benchmarks(
            ntsb_json, multi_json, output_dir=output_dir, lang="en"
        )
        figures["fig5_real_world_benchmarks_ru"] = plot_real_world_benchmarks(
            ntsb_json, multi_json, output_dir=output_dir / "ru", lang="ru"
        )

    for name, (pdf_path, png_path) in sorted(figures.items()):
        print(f" [+] {name}: {pdf_path} | {png_path}")


if __name__ == "__main__":
    main()
