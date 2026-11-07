"""Unit tests for bilingual localization (.resx parsing, fallback, and integration)."""

import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from causal_rag.context_logger import (
    CausalRelationLog,
    ContextTraceLogger,
    RetrievalContextTrace,
    TextChunkLog,
    format_llm_context_prompt,
)
from causal_rag.dataset import CausalBenchmarkSample, get_transformer_causal_dataset
from causal_rag.localization import LocalizationManager, get_bundle, i18n, t
from web.app import app


class TestLocalizationManager(unittest.TestCase):
    """Test suite for .resx XML parsing, language resolution, and fallback."""

    def test_resx_files_loaded(self):
        """Verify that standard .resx files are discovered and loaded."""
        langs = i18n.available_languages()
        self.assertIn("en", langs)
        self.assertIn("ru", langs)

    def test_basic_translation_and_fallback(self):
        """Verify string lookup in both EN and RU."""
        en_title = i18n.t("APP_TITLE", "en")
        ru_title = i18n.t("APP_TITLE", "ru")
        self.assertEqual(en_title, "Causal Graph ODE RAG")
        self.assertEqual(ru_title, "Causal Graph ODE RAG")

        en_sub = i18n.t("APP_SUBTITLE", "en")
        ru_sub = i18n.t("APP_SUBTITLE", "ru")
        self.assertEqual(en_sub, "Wave Dynamics")
        self.assertEqual(ru_sub, "Волновая динамика")

        # Missing key in RU falls back to EN
        # If key missing in both, returns default or key
        missing_val = i18n.t("NON_EXISTENT_KEY_12345", "ru", default="MyDefault")
        self.assertEqual(missing_val, "MyDefault")

    def test_kwargs_interpolation(self):
        """Verify {placeholder} interpolation in localized strings."""
        en_full = i18n.t("FULL_GRAPH", "en", count=209)
        ru_full = i18n.t("FULL_GRAPH", "ru", count=209)
        self.assertEqual(en_full, "Full (209 Nodes)")
        self.assertEqual(ru_full, "Полный (209 вершин)")

        en_step = i18n.t("STEP_LABEL", "en", step=5, total=50)
        ru_step = i18n.t("STEP_LABEL", "ru", step=5, total=50)
        self.assertEqual(en_step, "Step 5 / 50")
        self.assertEqual(ru_step, "Шаг 5 / 50")

    def test_get_bundle(self):
        """Verify bundle export for client-side JavaScript."""
        en_bundle = i18n.get_bundle("en")
        ru_bundle = i18n.get_bundle("ru")

        self.assertIsInstance(en_bundle, dict)
        self.assertIsInstance(ru_bundle, dict)
        self.assertIn("APP_SUBTITLE", en_bundle)
        self.assertIn("APP_SUBTITLE", ru_bundle)
        self.assertEqual(ru_bundle["APP_SUBTITLE"], "Волновая динамика")
        self.assertEqual(en_bundle["APP_SUBTITLE"], "Wave Dynamics")

        # RU bundle has all keys that EN has (merged fallback)
        for key in en_bundle:
            self.assertIn(key, ru_bundle)


class TestBilingualDataset(unittest.TestCase):
    """Test suite for dataset sample Russian translations and helper methods."""

    def test_all_16_samples_have_russian(self):
        """Verify that all 16 benchmark samples have non-empty Russian fields."""
        dataset = get_transformer_causal_dataset()
        self.assertEqual(len(dataset), 16)

        for s in dataset:
            self.assertIsNotNone(s.query_ru, f"Sample {s.sample_id} missing query_ru")
            self.assertTrue(len(s.query_ru) > 10, f"Sample {s.sample_id} query_ru too short")
            self.assertIsNotNone(s.category_ru, f"Sample {s.sample_id} missing category_ru")
            self.assertIsNotNone(s.reference_answer_ru, f"Sample {s.sample_id} missing reference_answer_ru")

            # Test helper methods
            self.assertEqual(s.get_query("en"), s.query)
            self.assertEqual(s.get_query("ru"), s.query_ru)
            self.assertEqual(s.get_category("en"), s.category)
            self.assertEqual(s.get_category("ru"), s.category_ru)
            self.assertEqual(s.get_reference_answer("en"), s.reference_answer)
            self.assertEqual(s.get_reference_answer("ru"), s.reference_answer_ru)

    def test_to_dict_bilingual(self):
        """Verify to_dict resolves correct language fields."""
        s = get_transformer_causal_dataset()[0]
        d_en = s.to_dict(lang="en")
        d_ru = s.to_dict(lang="ru")

        self.assertEqual(d_en["query"], s.query)
        self.assertEqual(d_ru["query"], s.query_ru)
        self.assertEqual(d_ru["category"], s.category_ru)


class TestBilingualContextLogger(unittest.TestCase):
    """Test suite for bilingual LLM prompts and markdown/html reports."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_russian_context_prompt_formatting(self):
        """Verify prompt formatting in Russian language."""
        rels = [
            CausalRelationLog(
                source="Stacked self-attention",
                relation="enables",
                target="Parallelism",
                weight=1.0,
                informativeness_score=0.95,
                causal_flow=0.90,
                badge="★ GOLDEN CAUSAL PATH",
            )
        ]
        chunks = [
            TextChunkLog(
                chunk_id=1,
                text_snippet="Self-attention allows computing all representations in parallel.",
                matched_entities=["Stacked self-attention"],
                informativeness_score=0.92,
                causal_density=0.8,
                query_similarity=0.85,
                badge="★ GOLDEN CAUSAL PATH",
            )
        ]

        # EN Prompt
        prompt_en = format_llm_context_prompt(rels, chunks, lang="en")
        self.assertIn("=== RETRIEVED CONTEXT FOR CAUSAL REASONING ===", prompt_en)
        self.assertIn("★ GOLDEN CAUSAL PATH", prompt_en)

        # RU Prompt
        prompt_ru = format_llm_context_prompt(rels, chunks, lang="ru")
        self.assertIn("=== ИЗВЛЕЧЁННЫЙ КОНТЕКСТ ДЛЯ КАУЗАЛЬНОГО РАССУЖДЕНИЯ ===", prompt_ru)
        self.assertIn("★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ", prompt_ru)
        self.assertIn("Фрагмент #1", prompt_ru)
        self.assertIn("Оценка: 0.95", prompt_ru)

    def test_bilingual_markdown_and_html_export(self):
        """Verify report exports in Russian."""
        logger = ContextTraceLogger(log_dir=self.log_dir)
        trace = RetrievalContextTrace(
            trace_id="test_ru_01",
            timestamp="2026-10-18T12:00:00",
            sample_id="C-01",
            query="Почему Transformer быстрее?",
            category="Параллелизация",
            method_name="Linear Causal ODE",
            hyperparameters={"top_k": 4, "kappa": 1.4},
            retrieved_entities=["Stacked self-attention"],
            retrieved_relations=[CausalRelationLog(source="Stacked self-attention", relation="enables", target="Parallelism")],
            retrieved_chunks=[TextChunkLog(chunk_id=0, text_snippet="Тестовый чанк", matched_entities=["Stacked self-attention"])],
            full_llm_context="[Контекст]",
            metrics={"recall": 1.0, "precision": 0.5, "mrr": 1.0, "hit_at_k": 1.0, "latency_ms": 15.0},
        )
        logger.log_trace(trace)

        # Markdown RU
        md_path = logger.export_markdown_report("report_ru.md", lang="ru")
        self.assertTrue(md_path.exists())
        md_content = md_path.read_text(encoding="utf-8")
        self.assertIn("Отчёт аудита контекста извлечения Causal RAG", md_content)
        self.assertIn("Всего записанных трассировок", md_content)
        self.assertIn("Метод:", md_content)
        self.assertIn("Метрики:", md_content)

        # HTML RU
        html_path = logger.export_html_inspection_dashboard("dash_ru.html", lang="ru")
        self.assertTrue(html_path.exists())
        html_content = html_path.read_text(encoding="utf-8")
        self.assertIn('<html lang="ru">', html_content)
        self.assertIn("Causal Graph RAG - LLM Context Retrieval Inspector", html_content)


class TestWebLocalizationAPI(unittest.TestCase):
    """Test suite for FastAPI i18n endpoints and localized responses."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_i18n_api_endpoints(self):
        """Verify GET /api/i18n/en and GET /api/i18n/ru."""
        res_en = self.client.get("/api/i18n/en")
        self.assertEqual(res_en.status_code, 200)
        data_en = res_en.json()
        self.assertEqual(data_en["APP_SUBTITLE"], "Wave Dynamics")

        res_ru = self.client.get("/api/i18n/ru")
        self.assertEqual(res_ru.status_code, 200)
        data_ru = res_ru.json()
        self.assertEqual(data_ru["APP_SUBTITLE"], "Волновая динамика")

    def test_metadata_bilingual_fields(self):
        """Verify GET /api/metadata returns Russian fields."""
        res = self.client.get("/api/metadata")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        first_q = data["queries"][0]
        self.assertIn("query_ru", first_q)
        self.assertIn("category_ru", first_q)
        self.assertIn("reference_answer_ru", first_q)
        self.assertIsNotNone(first_q["query_ru"])

    def test_simulate_with_russian_language(self):
        """Verify POST /api/simulate returns Russian badges when lang='ru'."""
        res = self.client.post("/api/simulate", json={
            "query_id": "C-01",
            "method": "linear_ode",
            "kappa": 1.4,
            "t_max": 2.0,
            "steps": 20,
            "top_k": 4,
            "lang": "ru"
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")

        # Top ranked nodes should have Russian badges
        top_nodes = data["top_ranked_nodes"]
        self.assertTrue(len(top_nodes) > 0)
        badges = [n["badge"] for n in top_nodes]
        # At least one should have Russian badge
        has_ru_badge = any("ЭТАЛОНН" in b or "ВЫСОК" in b or "ФОНОВ" in b or "ПОТОК" in b for b in badges)
        self.assertTrue(has_ru_badge, f"Badges were not localized: {badges}")
