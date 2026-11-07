"""Unit tests for comparative benchmarks: Causal ODE vs Louvain GraphRAG and Cosine RAG."""

import unittest
from causal_rag.benchmarks import (
    generate_synthetic_benchmark_graph,
    evaluate_retrieval_benchmarks,
    run_cosine_rag,
    run_local_graphrag,
    run_louvain_graphrag,
    run_causal_ode_rag,
)
from causal_rag.laplacian import compute_directed_laplacian


class TestBenchmarks(unittest.TestCase):
    """Test suite for synthetic graph benchmarking and comparative evaluations."""

    def setUp(self):
        self.data = generate_synthetic_benchmark_graph(
            n_nodes=150,
            chain_length=5,
            num_distractors=20,
            p_random=0.01,
            d_emb=16,
            seed=42,
        )

    def test_synthetic_graph_structure(self):
        """Verify topological and embedding properties of generated synthetic benchmark."""
        self.assertEqual(self.data["n_nodes"], 150)
        self.assertEqual(len(self.data["chain_indices"]), 5)
        self.assertEqual(self.data["root_cause_idx"], 0)
        self.assertEqual(self.data["symptom_idx"], 4)

        G = self.data["graph"]
        # Verify causal chain edges exist
        for i in range(4):
            self.assertTrue(G.has_edge(i, i + 1))
            self.assertAlmostEqual(G[i][i + 1]["weight"], 0.95)

    def test_benchmark_methods_execution(self):
        """Verify that all three retrieval algorithms run and produce valid output."""
        node_embs = self.data["node_embeddings"]
        query_emb = self.data["query_embedding"]
        graph = self.data["graph"]

        # 1. Cosine RAG
        top_cos, lat_cos = run_cosine_rag(node_embs, query_emb, top_k=10)
        self.assertEqual(len(top_cos), 10)
        self.assertGreater(lat_cos, 0.0)

        # 2. Louvain GraphRAG
        top_grag, lat_grag, meta_grag = run_louvain_graphrag(
            graph, node_embs, query_emb, top_k=10, seed=42
        )
        self.assertGreater(len(top_grag), 0)
        self.assertGreater(lat_grag, 0.0)

        # 2b. Local GraphRAG (2-hop ego expansion)
        top_loc, lat_loc, meta_loc = run_local_graphrag(
            graph, node_embs, query_emb, top_k=10, k_hops=2, alpha_deg=0.3
        )
        self.assertGreater(len(top_loc), 0)
        self.assertGreater(lat_loc, 0.0)
        self.assertIn("num_candidates", meta_loc)

        # 3. Causal ODE RAG
        L_sparse = compute_directed_laplacian(graph, sparse=True)
        import numpy as np
        x0 = np.zeros(150)
        x0[self.data["symptom_idx"]] = 1.0

        top_ode, lat_ode, energy = run_causal_ode_rag(L_sparse, x0, kappa=1.4, top_k=10)
        self.assertEqual(len(top_ode), 10)
        self.assertGreater(lat_ode, 0.0)
        self.assertEqual(len(energy), 150)

        # 4. Neural Graph ODE RAG
        from causal_rag.neural_ode import run_neural_ode_rag
        top_node, lat_node, energy_node, _ = run_neural_ode_rag(
            graph, node_embs, query_emb, top_k=10, steps=15
        )
        self.assertEqual(len(top_node), 10)
        self.assertGreater(lat_node, 0.0)
        self.assertEqual(len(energy_node), 150)

    def test_comparative_benchmark_evaluation(self):
        """Verify full benchmark evaluation pipeline and root cause ranking across all four paradigms."""
        results = evaluate_retrieval_benchmarks(
            self.data,
            top_k=10,
            kappa=1.4,
            num_runs=2,
            include_neural_ode=True,
            neural_steps=15,
        )

        self.assertEqual(len(results), 4)
        res_cos, res_grag, res_ode, res_neural = results

        self.assertEqual(res_cos.method_name, "Cosine RAG (Naive)")
        self.assertEqual(res_grag.method_name, "Louvain GraphRAG")
        self.assertEqual(res_ode.method_name, "Causal Graph ODE RAG")
        self.assertEqual(res_neural.method_name, "Neural Graph ODE RAG")

        # In this synthetic benchmark with semantic distractors,
        # both Causal ODE variants should rank the root cause (node 0) significantly better than Cosine RAG
        self.assertIsNotNone(res_ode.root_cause_rank)
        self.assertIsNotNone(res_neural.root_cause_rank)
        self.assertIsNotNone(res_cos.root_cause_rank)
        self.assertLess(res_ode.root_cause_rank, res_cos.root_cause_rank)
        self.assertLess(res_neural.root_cause_rank, res_cos.root_cause_rank)


if __name__ == "__main__":
    unittest.main()
