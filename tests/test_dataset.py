"""Unit tests for curated causal benchmark dataset and DatasetEvaluator."""

import unittest
import networkx as nx
import numpy as np

from causal_rag.dataset import CausalBenchmarkSample, get_transformer_causal_dataset
from causal_rag.dataset_evaluator import (
    DatasetEvaluationReport,
    DatasetEvaluator,
    MethodEvaluationSummary,
)


class TestCausalDataset(unittest.TestCase):
    """Test suite for causal dataset definitions and retrieval evaluation metrics."""

    def test_dataset_integrity(self):
        """Verify that the curated Transformer dataset contains 16 valid, annotated samples."""
        dataset = get_transformer_causal_dataset()
        self.assertEqual(len(dataset), 16)

        categories = set()
        for sample in dataset:
            self.assertTrue(sample.sample_id.startswith("C-"))
            self.assertGreater(len(sample.query), 15)
            self.assertGreater(len(sample.category), 3)
            self.assertGreater(len(sample.seed_nodes), 0)
            self.assertGreater(len(sample.ground_truth_causes), 0)
            self.assertGreater(len(sample.reference_answer), 20)
            categories.add(sample.category)

        # Ensure multi-dimensional coverage across architectural aspects
        self.assertGreaterEqual(len(categories), 5)

    def test_evaluate_retrieval_metrics(self):
        """Verify Recall, Precision, MRR, and Hit@K calculations."""
        sample = CausalBenchmarkSample(
            sample_id="TEST-01",
            query="Test causal query?",
            category="Test Category",
            seed_nodes=["Symptom A"],
            ground_truth_causes=["Cause 1", "Cause 2"],
            reference_answer="Test answer reference.",
        )

        # 1. Perfect retrieval (both causes in first 2 ranks)
        res_perfect = sample.evaluate_retrieval(["Cause 1", "Cause 2", "Distractor 1"], top_k=2)
        self.assertAlmostEqual(res_perfect["recall"], 1.0)
        self.assertAlmostEqual(res_perfect["precision"], 1.0)
        self.assertAlmostEqual(res_perfect["mrr"], 1.0)
        self.assertAlmostEqual(res_perfect["hit_at_k"], 1.0)

        # 2. Partial retrieval with top_k=4
        res_partial = sample.evaluate_retrieval(["Distractor 1", "Cause 2", "Distractor 2", "Distractor 3"], top_k=4)
        self.assertAlmostEqual(res_partial["recall"], 0.5)  # 1 out of 2 causes
        self.assertAlmostEqual(res_partial["precision"], 0.25)  # 1 out of 4 predictions
        self.assertAlmostEqual(res_partial["mrr"], 0.5)  # Hit at rank 2 -> 1/2
        self.assertAlmostEqual(res_partial["hit_at_k"], 1.0)

        # 3. Zero retrieval
        res_zero = sample.evaluate_retrieval(["Distractor 1", "Distractor 2"], top_k=2)
        self.assertAlmostEqual(res_zero["recall"], 0.0)
        self.assertAlmostEqual(res_zero["precision"], 0.0)
        self.assertAlmostEqual(res_zero["mrr"], 0.0)
        self.assertAlmostEqual(res_zero["hit_at_k"], 0.0)

        # 4. Empty ground truth edge case
        empty_sample = CausalBenchmarkSample(
            sample_id="TEST-02",
            query="Empty query?",
            category="Empty",
            seed_nodes=[],
            ground_truth_causes=[],
            reference_answer="None.",
        )
        res_empty = empty_sample.evaluate_retrieval(["Cause 1"])
        self.assertAlmostEqual(res_empty["recall"], 0.0)


class TestDatasetEvaluator(unittest.TestCase):
    """Test suite for DatasetEvaluator pipeline and reporting."""

    def setUp(self):
        # Create a small synthetic causal graph
        self.G = nx.DiGraph()
        self.node_names = ["Cause_A", "Intermediate_B", "Symptom_C", "Distractor_D", "Distractor_E"]
        self.G.add_edge("Cause_A", "Intermediate_B", weight=0.9)
        self.G.add_edge("Intermediate_B", "Symptom_C", weight=0.9)
        self.G.add_edge("Distractor_D", "Distractor_E", weight=0.5)

        # Create 16-dimensional embeddings
        rng = np.random.default_rng(42)
        self.embeddings = rng.normal(0, 0.1, (len(self.node_names), 16))
        # Normalize
        self.embeddings /= np.linalg.norm(self.embeddings, axis=1, keepdims=True)

        self.test_samples = [
            CausalBenchmarkSample(
                sample_id="SYN-01",
                query="What caused Symptom C?",
                category="Cascade",
                seed_nodes=["Symptom_C"],
                ground_truth_causes=["Cause_A", "Intermediate_B"],
                reference_answer="Cause A caused Intermediate B which caused Symptom C.",
            )
        ]

    def test_evaluator_execution_and_reports(self):
        """Verify that DatasetEvaluator runs across all methods and produces valid markdown and LaTeX tables."""
        evaluator = DatasetEvaluator(
            graph=self.G,
            node_embeddings=self.embeddings,
            node_names=self.node_names,
            steps=10,
        )

        report = evaluator.evaluate_dataset(
            dataset=self.test_samples,
            top_k=3,
            include_neural=False,  # Keep unit test fast
        )

        self.assertIsInstance(report, DatasetEvaluationReport)
        self.assertEqual(report.num_samples, 1)
        self.assertEqual(report.top_k, 3)

        # Check that standard paradigms are present in report
        expected_methods = ["Cosine RAG", "Louvain GraphRAG", "Local GraphRAG", "Linear Causal ODE"]
        for m in expected_methods:
            self.assertIn(m, report.summaries)
            summary = report.summaries[m]
            self.assertIsInstance(summary, MethodEvaluationSummary)
            self.assertGreaterEqual(summary.recall_mean, 0.0)
            self.assertLessEqual(summary.recall_mean, 1.0)
            self.assertGreater(summary.latency_ms_mean, 0.0)

        # Verify Markdown export
        md_table = report.to_markdown_table()
        self.assertIn("Multi-Query Causal Retrieval Benchmark", md_table)
        self.assertIn("Linear Causal ODE", md_table)
        self.assertIn("Local GraphRAG", md_table)

        # Verify LaTeX export
        latex_table = report.to_latex_table()
        self.assertIn(r"\begin{table*}", latex_table)
        self.assertIn(r"\end{table*}", latex_table)
        self.assertIn("Linear Causal ODE", latex_table)
        self.assertIn("Local GraphRAG", latex_table)


if __name__ == "__main__":
    unittest.main()
