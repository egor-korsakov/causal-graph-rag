"""Unit tests for Cauchy ODE solver, energy conservation sum(dot(x)) = 0, and Krylov diffusion."""

import unittest
import numpy as np
import scipy.sparse as sp
import networkx as nx

from causal_rag.laplacian import compute_directed_laplacian
from causal_rag.ode_solver import (
    solve_cauchy_ode,
    compute_causal_energy,
    compute_initial_impulse,
    extract_causal_subgraph_context,
)


class TestODESolver(unittest.TestCase):
    """Test suite for ODE integration, conservation laws, and causal propagation."""

    def setUp(self):
        # 5-node causal chain: 0 -> 1 -> 2 -> 3 -> 4
        # Plus an isolated distractor node: 5
        self.G = nx.DiGraph()
        for i in range(4):
            self.G.add_edge(i, i + 1, weight=0.95)
        self.G.add_node(5)  # Isolated noise node

        self.N = 6
        self.L_dense = compute_directed_laplacian(self.G, sparse=False, nodelist=list(range(self.N)))
        self.L_sparse = compute_directed_laplacian(self.G, sparse=True, nodelist=list(range(self.N)))

    def test_instantaneous_energy_flux_conservation(self):
        """Verify the exact law of conservation of energy flux: sum_i dot(x)_i = 0.

        From d/dt sum_i x_i = 1^T * (-kappa * L * x) = -kappa * (1^T * L) * x = 0.
        """
        rng = np.random.default_rng(42)
        kappa = 1.5

        # Test on 10 random state vectors x
        for _ in range(10):
            x = rng.uniform(0.0, 1.0, size=self.N)
            x /= np.sum(x)  # Normalized probability mass

            # Dense derivative
            x_dot_dense = -kappa * (self.L_dense @ x)
            sum_dot_dense = float(np.sum(x_dot_dense))
            self.assertAlmostEqual(sum_dot_dense, 0.0, delta=1e-12)

            # Sparse derivative
            x_dot_sparse = -kappa * (self.L_sparse @ x)
            sum_dot_sparse = float(np.sum(x_dot_sparse))
            self.assertAlmostEqual(sum_dot_sparse, 0.0, delta=1e-12)

    def test_trajectory_mass_conservation_dense(self):
        """Verify sum_i x_i(t) == sum_i x_i(0) across the entire trajectory using dense solver."""
        x0 = np.zeros(self.N)
        x0[4] = 1.0  # Symptom node activation

        sol = solve_cauchy_ode(
            L=self.L_dense,
            x0=x0,
            kappa=1.2,
            t_max=3.0,
            steps=50,
            use_krylov=False,
        )

        self.assertLess(sol.max_conservation_error, 1e-10)
        trajectory_sums = np.sum(sol.trajectory, axis=1)
        np.testing.assert_allclose(trajectory_sums, np.ones(50), atol=1e-10)

    def test_trajectory_mass_conservation_krylov(self):
        """Verify sum_i x_i(t) == sum_i x_i(0) across the trajectory using sparse Krylov solver."""
        x0 = np.zeros(self.N)
        x0[4] = 1.0

        sol = solve_cauchy_ode(
            L=self.L_sparse,
            x0=x0,
            kappa=1.2,
            t_max=3.0,
            steps=50,
            use_krylov=True,
        )

        self.assertLess(sol.max_conservation_error, 1e-6)
        trajectory_sums = np.sum(sol.trajectory, axis=1)
        np.testing.assert_allclose(trajectory_sums, np.ones(50), atol=1e-5)

    def test_dense_vs_krylov_agreement(self):
        """Verify that sparse Krylov expm_multiply matches dense matrix exponential."""
        x0 = np.zeros(self.N)
        x0[4] = 1.0

        sol_dense = solve_cauchy_ode(
            L=self.L_dense,
            x0=x0,
            kappa=1.4,
            t_max=4.0,
            steps=80,
            use_krylov=False,
        )
        sol_krylov = solve_cauchy_ode(
            L=self.L_sparse,
            x0=x0,
            kappa=1.4,
            t_max=4.0,
            steps=80,
            use_krylov=True,
        )

        max_diff = float(np.max(np.abs(sol_dense.trajectory - sol_krylov.trajectory)))
        self.assertLess(max_diff, 1e-4)

        energy_diff = float(np.max(np.abs(sol_dense.energy - sol_krylov.energy)))
        self.assertLess(energy_diff, 1e-4)

    def test_backward_causal_propagation(self):
        """Verify that backward diffusion propagates energy from symptom 4 back to root cause 0.

        Chain: 0 -> 1 -> 2 -> 3 -> 4.
        Impulse starts at node 4.
        Energy must reach 3, 2, 1, 0 in sequence.
        Isolated node 5 must receive zero energy.
        """
        x0 = np.zeros(self.N)
        x0[4] = 1.0

        sol = solve_cauchy_ode(
            L=self.L_sparse,
            x0=x0,
            kappa=1.5,
            t_max=5.0,
            steps=100,
            use_krylov=True,
        )

        # Root cause 0 must accumulate significant causal energy
        self.assertGreater(sol.energy[0], 0.05)
        # Intermediate nodes must also have energy
        for i in range(5):
            self.assertGreater(sol.energy[i], 0.0)

        # Isolated distractor 5 receives zero energy
        self.assertAlmostEqual(sol.energy[5], 0.0, delta=1e-10)

        # Top nodes ranking
        top = sol.top_nodes(k=3)
        self.assertEqual(len(top), 3)

    def test_initial_impulse_generation(self):
        """Verify softmax initial impulse computation from cosine similarities."""
        rng = np.random.default_rng(101)
        node_embs = rng.normal(0, 1, (10, 8))
        node_embs /= np.linalg.norm(node_embs, axis=1, keepdims=True)

        query = node_embs[3]  # Query matches node 3 exactly

        x0, seeds = compute_initial_impulse(
            query_embedding=query,
            node_embeddings=node_embs,
            top_seeds=3,
            temperature=0.1,
        )

        self.assertEqual(seeds[0], 3)
        self.assertAlmostEqual(float(np.sum(x0)), 1.0, delta=1e-10)
        self.assertGreater(x0[3], 0.5)

    def test_context_extraction(self):
        """Verify extraction of causal edge prompt strings."""
        top_indices = [0, 1, 2]
        node_names = [f"node_{i}" for i in range(6)]
        context = extract_causal_subgraph_context(
            top_node_indices=top_indices,
            node_names=node_names,
            graph_or_triples=self.G,
            max_edges=5,
        )
        self.assertIn("node_0", context)
        self.assertIn("node_1", context)


if __name__ == "__main__":
    unittest.main()
