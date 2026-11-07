"""Unit tests for context trace logging, chunk mapping, and hyperparameter sweeping."""

import json
import tempfile
import unittest
from pathlib import Path
import networkx as nx
import numpy as np

from causal_rag.context_logger import (
    CausalRelationLog,
    ContextTraceLogger,
    RetrievalContextTrace,
    TextChunkLog,
    format_llm_context_prompt,
)
from causal_rag.dataset import CausalBenchmarkSample
from causal_rag.dataset_evaluator import DatasetEvaluator


class TestContextLogger(unittest.TestCase):
    """Test suite for ContextTraceLogger and prompt formatting."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_context_prompt_formatting(self):
        """Verify prompt formatting with causal relations and text chunks."""
        rels = [
            CausalRelationLog(
                source="Self-Attention",
                relation="enables",
                target="Parallelism",
                weight=0.95,
                informativeness_score=0.92,
                causal_flow=0.85,
                is_on_causal_path=True,
                badge="★ GOLDEN CAUSAL PATH",
            ),
            CausalRelationLog(
                source="Multi-Head",
                relation="projects into",
                target="Subspaces",
                weight=0.90,
                informativeness_score=0.75,
                causal_flow=0.60,
                badge="▲ HIGH INFORMATIVENESS",
            ),
        ]
        chunks = [
            TextChunkLog(
                chunk_id=1,
                text_snippet="Self-attention relates different positions.",
                matched_entities=["Self-Attention"],
                informativeness_score=0.88,
                causal_density=0.66,
                query_similarity=0.75,
                badge="★ PRIMARY CAUSAL EVIDENCE",
            ),
            TextChunkLog(
                chunk_id=2,
                text_snippet="Multi-head allows attending to information.",
                matched_entities=["Multi-Head"],
                informativeness_score=0.65,
                causal_density=0.33,
                query_similarity=0.60,
                badge="▲ HIGH RELEVANCE",
            ),
        ]

        prompt = format_llm_context_prompt(rels, chunks)
        self.assertIn("RETRIEVED CONTEXT FOR CAUSAL REASONING", prompt)
        self.assertIn("[★ GOLDEN CAUSAL PATH | Score: 0.92 | Flow: 0.85]", prompt)
        self.assertIn("[Self-Attention] --(enables)--> [Parallelism]", prompt)
        self.assertIn("[Chunk #1 | Score: 0.88 | ★ PRIMARY CAUSAL EVIDENCE", prompt)
        self.assertIn("Matched: Self-Attention", prompt)
        self.assertIn("[Chunk #2 | Score: 0.65 | ▲ HIGH RELEVANCE", prompt)

        # Test Naive Cosine RAG prompt formatting with empty relations
        cos_prompt = format_llm_context_prompt([], chunks, method_name="Cosine RAG")
        self.assertIn("Naive Cosine RAG operates strictly on unstructured text passages", cos_prompt)

    def test_logger_file_exports(self):
        """Verify JSON, JSONL, Markdown, and HTML report generation."""
        logger = ContextTraceLogger(log_dir=self.log_dir)

        trace = RetrievalContextTrace(
            trace_id="test_001",
            timestamp="2026-10-18T12:00:00",
            sample_id="C-01",
            query="Why Transformer?",
            category="Parallelism",
            method_name="Linear Causal ODE",
            hyperparameters={"top_k": 4, "kappa": 1.4},
            retrieved_entities=["Self-Attention", "Parallelism"],
            retrieved_relations=[CausalRelationLog(source="Self-Attention", relation="causes", target="Parallelism")],
            retrieved_chunks=[TextChunkLog(chunk_id=0, text_snippet="Test chunk", matched_entities=["Self-Attention"])],
            full_llm_context="[Context string]",
            metrics={"recall": 1.0, "precision": 0.5, "mrr": 1.0, "hit_at_k": 1.0, "latency_ms": 12.5},
        )
        logger.log_trace(trace)
        self.assertEqual(len(logger.traces), 1)

        # 1. JSON
        json_file = logger.save_json("test_traces.json")
        self.assertTrue(json_file.exists())
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]["sample_id"], "C-01")

        # 2. JSONL
        jsonl_file = logger.save_jsonl("test_traces.jsonl")
        self.assertTrue(jsonl_file.exists())

        # 3. Markdown Report
        md_file = logger.export_markdown_report("test_report.md")
        self.assertTrue(md_file.exists())
        md_text = md_file.read_text(encoding="utf-8")
        self.assertIn("Causal RAG Context Retrieval Audit Report", md_text)
        self.assertIn("Linear Causal ODE", md_text)

        # 4. HTML Dashboard
        html_file = logger.export_html_inspection_dashboard("test_inspector.html")
        self.assertTrue(html_file.exists())
        html_text = html_file.read_text(encoding="utf-8")
        self.assertIn("Causal Graph RAG - LLM Context Retrieval Inspector", html_text)


class TestEvaluatorLoggingIntegration(unittest.TestCase):
    """Test suite for DatasetEvaluator trace logging and hyperparameter sweeps."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name)

        # Create small test graph with chunks
        self.G = nx.DiGraph()
        self.node_names = ["Cause_A", "Intermediate_B", "Symptom_C"]
        self.G.add_edge("Cause_A", "Intermediate_B", relation="activates", weight=1.0)
        self.G.add_edge("Intermediate_B", "Symptom_C", relation="causes", weight=0.9)

        self.chunks = [
            "Cause_A initiates the entire pipeline leading to Intermediate_B.",
            "Intermediate_B directly causes Symptom_C in the observed system.",
        ]

        rng = np.random.default_rng(42)
        self.embeddings = rng.normal(0, 0.1, (len(self.node_names), 8))
        self.embeddings /= np.linalg.norm(self.embeddings, axis=1, keepdims=True)

        self.sample = CausalBenchmarkSample(
            sample_id="C-TEST",
            query="What caused Symptom C?",
            category="Causality",
            seed_nodes=["Symptom_C"],
            ground_truth_causes=["Cause_A", "Intermediate_B"],
            reference_answer="Cause A caused B which caused C.",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_evaluate_sample_with_logger(self):
        """Verify that evaluate_sample records complete traces with relations and chunks."""
        logger = ContextTraceLogger(log_dir=self.log_dir)
        evaluator = DatasetEvaluator(
            graph=self.G,
            node_embeddings=self.embeddings,
            node_names=self.node_names,
            chunks=self.chunks,
            steps=10,
        )

        res = evaluator.evaluate_sample(
            sample=self.sample,
            top_k=2,
            include_neural=False,
            logger=logger,
        )

        # 4 methods evaluated (Cosine, Louvain, Local, Linear ODE)
        self.assertEqual(len(logger.traces), 4)

        for trace in logger.traces:
            self.assertEqual(trace.sample_id, "C-TEST")
            self.assertIn("top_k", trace.hyperparameters)
            self.assertGreater(len(trace.full_llm_context), 10)

        # Verify Linear Causal ODE trace details
        ode_trace = [t for t in logger.traces if t.method_name == "Linear Causal ODE"][0]
        self.assertGreaterEqual(ode_trace.metrics["recall"], 0.5)
        # Should have found at least one causal edge
        self.assertGreaterEqual(len(ode_trace.retrieved_relations), 1)

    def test_hyperparameter_sweep(self):
        """Verify evaluate_hyperparameter_sweep records traces across grid combinations."""
        logger = ContextTraceLogger(log_dir=self.log_dir)
        evaluator = DatasetEvaluator(
            graph=self.G,
            node_embeddings=self.embeddings,
            node_names=self.node_names,
            chunks=self.chunks,
            steps=10,
        )

        reports = evaluator.evaluate_hyperparameter_sweep(
            dataset=[self.sample],
            top_k_grid=[2, 3],
            kappa_grid=[1.0, 1.4],
            logger=logger,
            include_neural=False,
        )

        # 2 (top_k) * 2 (kappa) = 4 configurations
        self.assertEqual(len(reports), 4)
        # Each configuration evaluated 4 methods for 1 sample -> 4 * 4 = 16 traces
        self.assertEqual(len(logger.traces), 16)


if __name__ == "__main__":
    unittest.main()
