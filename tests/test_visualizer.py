"""Unit tests for scientific visualizer and live figure generator."""

import shutil
import tempfile
import unittest
from pathlib import Path

from causal_rag.visualizer import generate_all_paper_figures


class TestVisualizer(unittest.TestCase):
    """Test suite for bilingual figure generation."""

    def test_generate_all_paper_figures(self):
        """Verify English and Russian figures are generated cleanly in figures/ and figures/ru/."""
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
                for key in (stem, f"{stem}_en", f"{stem}_ru"):
                    self.assertIn(key, figures)
                    pdf_file, png_file = figures[key]
                    self.assertTrue(pdf_file.exists())
                    self.assertTrue(png_file.exists())
                    self.assertGreater(pdf_file.stat().st_size, 1000)
                    self.assertGreater(png_file.stat().st_size, 1000)

                # Confirm clean layout: EN in root, RU strictly in ru/ without *_ru duplicates
                self.assertTrue((temp_dir / f"{stem}.pdf").exists())
                self.assertTrue((temp_dir / f"{stem}.png").exists())
                self.assertTrue((temp_dir / "ru" / f"{stem}.pdf").exists())
                self.assertTrue((temp_dir / "ru" / f"{stem}.png").exists())
                self.assertFalse((temp_dir / f"{stem}_ru.pdf").exists())
                self.assertFalse((temp_dir / f"{stem}_ru.png").exists())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
