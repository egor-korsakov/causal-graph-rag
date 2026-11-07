"""Unit tests for directed causal Laplacian and spectral properties."""

import unittest
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import networkx as nx

from causal_rag.laplacian import (
    compute_directed_laplacian,
    verify_conservation_property,
    compute_spectrum,
    analyze_harmonic_modes,
    CausalLaplacian,
)


class TestCausalLaplacian(unittest.TestCase):
    """Test suite for Laplacian computation, algebraic properties, and spectra."""

    def setUp(self):
        # 1. Simple causal chain: 0 -> 1 -> 2
        self.G_chain = nx.DiGraph()
        self.G_chain.add_edge(0, 1, weight=0.9)
        self.G_chain.add_edge(1, 2, weight=0.8)

        # 2. Cyclic directed graph: 0 -> 1 -> 2 -> 0
        self.G_cycle = nx.DiGraph()
        self.G_cycle.add_edge(0, 1, weight=1.0)
        self.G_cycle.add_edge(1, 2, weight=1.0)
        self.G_cycle.add_edge(2, 0, weight=1.0)

        # 3. Branching causal DAG: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
        self.G_dag = nx.DiGraph()
        self.G_dag.add_edge(0, 1, weight=0.9)
        self.G_dag.add_edge(0, 2, weight=0.7)
        self.G_dag.add_edge(1, 3, weight=0.85)
        self.G_dag.add_edge(2, 3, weight=0.6)

    def test_laplacian_formula_dense(self):
        """Test L = D_in - A on a 3-node chain: 0 -> 1 -> 2."""
        L = compute_directed_laplacian(self.G_chain, sparse=False, nodelist=[0, 1, 2])
        # Expected:
        # A = [[0, 0.9, 0], [0, 0, 0.8], [0, 0, 0]]
        # In-degrees (column sums): [0, 0.9, 0.8]
        # D_in = diag([0, 0.9, 0.8])
        # L = D_in - A = [[0, -0.9, 0], [0, 0.9, -0.8], [0, 0, 0.8]]
        expected_L = np.array([
            [0.0, -0.9,  0.0],
            [0.0,  0.9, -0.8],
            [0.0,  0.0,  0.8],
        ])
        np.testing.assert_allclose(L, expected_L, atol=1e-12)

    def test_conservation_column_sums_zero(self):
        """Verify that column sums of L are identically zero (1^T * L = 0^T)."""
        for g in [self.G_chain, self.G_cycle, self.G_dag]:
            L_dense = compute_directed_laplacian(g, sparse=False)
            self.assertTrue(verify_conservation_property(L_dense))
            col_sums = np.sum(L_dense, axis=0)
            np.testing.assert_allclose(col_sums, np.zeros_like(col_sums), atol=1e-12)

    def test_sparse_dense_equivalence(self):
        """Verify that sparse and dense Laplacians match exactly."""
        L_dense = compute_directed_laplacian(self.G_dag, sparse=False)
        L_sparse = compute_directed_laplacian(self.G_dag, sparse=True)

        self.assertTrue(sp.issparse(L_sparse))
        np.testing.assert_allclose(L_dense, L_sparse.toarray(), atol=1e-12)
        self.assertTrue(verify_conservation_property(L_sparse))

    def test_random_graph_conservation(self):
        """Test column sum conservation on random directed graphs of varying density."""
        rng = np.random.default_rng(123)
        for n in [10, 50, 100]:
            G = nx.gnp_random_graph(n, p=0.08, directed=True, seed=42)
            for u, v in G.edges():
                G[u][v]["weight"] = float(rng.uniform(0.1, 1.0))

            L_sparse = compute_directed_laplacian(G, sparse=True)
            self.assertTrue(verify_conservation_property(L_sparse, tol=1e-10))

    def test_spectral_properties(self):
        """Verify that all eigenvalues satisfy Re(lambda) >= 0 and lambda_0 = 0 exists."""
        L = compute_directed_laplacian(self.G_dag, sparse=False)
        vals, vecs = compute_spectrum(L)

        # Gershgorin stability theorem: Re(lambda) >= 0
        self.assertTrue(np.all(np.real(vals) >= -1e-12))

        # Ground mode: lambda_0 = 0
        min_abs_val = np.min(np.abs(vals))
        self.assertLess(min_abs_val, 1e-10)

        # Harmonic modes analysis
        modes = analyze_harmonic_modes(L, top_k=3)
        self.assertTrue(modes["is_stable"])
        self.assertGreaterEqual(modes["zero_modes_count"], 1)

    def test_causal_laplacian_class_wrapper(self):
        """Test CausalLaplacian high-level class interface."""
        lap = CausalLaplacian(self.G_dag)
        self.assertEqual(lap.num_nodes, 4)
        self.assertTrue(lap.verify_conservation())
        self.assertEqual(lap.dense.shape, (4, 4))
        self.assertEqual(lap.sparse.shape, (4, 4))

        vals, vecs = lap.spectrum()
        self.assertEqual(len(vals), 4)


if __name__ == "__main__":
    unittest.main()
