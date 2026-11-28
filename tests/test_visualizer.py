"""Unit tests for publication visualizer and figure generator."""

import shutil
import tempfile
import unittest
from pathlib import Path

from causal_rag.visualizer import generate_all_paper_figures


class TestVisualizer(unittest.TestCase):
    """Test suite for publication-grade figure generation."""

    def test_generate_all_paper_figures(self):
        """Verify that bilingual paper figures are generated in temp_dir without mutating paper/figures."""
        paper_dir = Path("paper/figures")
        mtimes_before = (
            {p.relative_to(paper_dir): p.stat().st_mtime_ns for p in paper_dir.rglob("*") if p.is_file()}
            if paper_dir.is_dir()
            else {}
        )

        temp_dir = Path(tempfile.mkdtemp())
        try:
            figures = generate_all_paper_figures(output_dir=temp_dir, lang="both")

            expected_stems = [
                "fig1_diffusion_dynamics",
                "fig2_retrieval_benchmarks",
                "fig3_ragas_radar_evaluation",
                "fig4_laplacian_spectrum",
            ]

            for stem in expected_stems:
                for key in (stem, f"{stem}_en", f"{stem}_ru", f"{stem}_ru_folder"):
                    self.assertIn(key, figures)
                    pdf_file, png_file = figures[key]
                    self.assertTrue(pdf_file.exists())
                    self.assertTrue(png_file.exists())
                    self.assertGreater(pdf_file.stat().st_size, 1000)
                    self.assertGreater(png_file.stat().st_size, 1000)

                self.assertTrue((temp_dir / "ru" / f"{stem}.pdf").exists())
                self.assertTrue((temp_dir / "ru" / f"{stem}.png").exists())

            if paper_dir.is_dir():
                mtimes_after = {
                    p.relative_to(paper_dir): p.stat().st_mtime_ns
                    for p in paper_dir.rglob("*")
                    if p.is_file()
                }
                self.assertEqual(mtimes_before, mtimes_after)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
