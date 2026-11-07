"""Unit tests for RAGAS evaluation module, LLM-as-a-Judge, and latency telemetry."""

import unittest
from causal_rag.evaluator import (
    RAGASEvaluationResult,
    RagasJudge,
    format_evaluation_summary_table,
)


class TestEvaluator(unittest.TestCase):
    """Test suite for RAGAS metrics, judge parsing, and evaluation reporting."""

    def test_evaluation_result_creation_and_serialization(self):
        """Verify RAGASEvaluationResult metrics and dictionary conversion."""
        result = RAGASEvaluationResult(
            method_name="Causal Graph ODE RAG",
            query="Why did the system halt?",
            retrieved_context="- [Bearing wear] --(causes)--> [Vibration]",
            generated_answer="The root cause was bearing wear.",
            faithfulness=0.98,
            answer_relevance=0.95,
            context_precision=0.90,
            causal_completeness=0.92,
            overall_ragas_score=0.9375,
            retrieval_latency_ms=1.2,
            generation_latency_ms=45.0,
            total_latency_ms=46.2,
            judge_model="oss-120b",
            judge_rationale="Causal chain correctly links bearing wear to halt.",
        )

        d = result.to_dict()
        self.assertEqual(d["faithfulness"], 0.98)
        self.assertEqual(d["total_latency_ms"], 46.2)
        self.assertAlmostEqual(result.overall_ragas_score, 0.9375)

    def test_ragas_judge_fallback_evaluation(self):
        """Verify judge evaluation with graceful heuristic fallback when remote API is mocked/empty."""
        judge = RagasJudge(model="oss-120b", api_key="INVALID_TEST_KEY", timeout=1.0)
        eval_res = judge.evaluate_sample(
            query="Why did the Transformer train faster?",
            retrieved_context="- [Self-Attention] --(causes)--> [Parallelization]",
            generated_answer="Self-Attention enables full parallelization across sequence positions.",
            method_name="Causal ODE",
            retrieval_latency_ms=2.5,
            generation_latency_ms=120.0,
        )

        self.assertIsInstance(eval_res, RAGASEvaluationResult)
        self.assertEqual(eval_res.method_name, "Causal ODE")
        self.assertGreaterEqual(eval_res.faithfulness, 0.0)
        self.assertLessEqual(eval_res.faithfulness, 1.0)
        self.assertAlmostEqual(eval_res.total_latency_ms, 122.5)

    def test_format_evaluation_summary_table(self):
        """Verify markdown table formatting of comparative RAGAS evaluations."""
        r1 = RAGASEvaluationResult(
            method_name="Cosine RAG",
            query="Q",
            retrieved_context="C1",
            generated_answer="A1",
            faithfulness=0.60,
            answer_relevance=0.55,
            context_precision=0.40,
            causal_completeness=0.30,
            overall_ragas_score=0.4625,
            retrieval_latency_ms=0.1,
            generation_latency_ms=50.0,
            total_latency_ms=50.1,
            judge_model="oss-120b",
            judge_rationale="Low precision due to distractors.",
        )
        r2 = RAGASEvaluationResult(
            method_name="Causal ODE RAG",
            query="Q",
            retrieved_context="C2",
            generated_answer="A2",
            faithfulness=0.95,
            answer_relevance=0.92,
            context_precision=0.88,
            causal_completeness=0.90,
            overall_ragas_score=0.9125,
            retrieval_latency_ms=1.4,
            generation_latency_ms=45.0,
            total_latency_ms=46.4,
            judge_model="oss-120b",
            judge_rationale="Identified exact root cause.",
        )

        table_md = format_evaluation_summary_table([r1, r2])
        self.assertIn("| **Cosine RAG**", table_md)
        self.assertIn("| **Causal ODE RAG**", table_md)
        self.assertIn("Faithfulness", table_md)
        self.assertIn("Overall RAGAS", table_md)


if __name__ == "__main__":
    unittest.main()
