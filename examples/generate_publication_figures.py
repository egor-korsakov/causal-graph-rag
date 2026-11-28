"""Generate bilingual research figures (vector PDF and 300 DPI PNG) from live evaluations."""

from pathlib import Path
from causal_rag import generate_all_paper_figures


def main():
    print("=" * 80)
    print("GENERATING BILINGUAL FIGURES FROM LIVE BENCHMARK RUNS")
    print("=" * 80)

    output_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.resolve()}\n")

    figures = generate_all_paper_figures(output_dir=output_dir, lang="both")
    for name, (pdf_path, png_path) in sorted(figures.items()):
        print(f" [+] {name}: {pdf_path} | {png_path}")


if __name__ == "__main__":
    main()
