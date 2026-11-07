"""Unit tests for publication visualizer and figure generator."""

import shutil
import tempfile
import unittest
from pathlib import Path

from causal_rag.visualizer import generate_all_paper_figures


class TestVisualizer(unittest.TestCase):
    """Test suite for publication-grade figure generation."""

    def test_generate_all_paper_figures(self):
        """Verify that all 4 paper figures are successfully created as vector PDF and high-DPI PNG."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            figures = generate_all_paper_figures(output_dir=temp_dir)

            expected_stems = [
                "fig1_diffusion_dynamics",
                "fig2_retrieval_benchmarks",
                "fig3_ragas_radar_evaluation",
                "fig4_laplacian_spectrum",
            ]

            for stem in expected_stems:
                self.assertIn(stem, figures)
                pdf_file, png_file = figures[stem]

                self.assertTrue(pdf_file.exists())
                self.assertTrue(png_file.exists())

                # Check non-empty files
                self.assertGreater(pdf_file.stat().st_size, 1000)
                self.assertGreater(png_file.stat().st_size, 1000)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
