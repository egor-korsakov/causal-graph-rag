"""Unit tests for Neural Graph Differential Equations module."""

import unittest
import networkx as nx
import numpy as np
import torch

from causal_rag.neural_ode import (
    CausalODEFunction,
    NeuralCausalODE,
    NeuralODESolution,
    run_neural_ode_rag,
)


class TestNeuralCausalODE(unittest.TestCase):
    """Test suite for continuous Neural Graph ODE causal diffusion."""

    def setUp(self):
        # Create a simple directed causal graph: 0 -> 1 -> 2 -> 3 -> 4
        self.num_nodes = 25
        self.d_model = 16
        self.graph = nx.DiGraph()
        for i in range(self.num_nodes):
            self.graph.add_node(i)

        for i in range(4):
            self.graph.add_edge(i, i + 1, weight=1.0)

        # Add some random background connections
        rng = np.random.default_rng(42)
        for _ in range(15):
            u = rng.integers(5, self.num_nodes)
            v = rng.integers(5, self.num_nodes)
            if u != v:
                self.graph.add_edge(int(u), int(v), weight=float(rng.uniform(0.1, 0.5)))

        self.node_embeddings = rng.normal(0, 0.1, (self.num_nodes, self.d_model)).astype(np.float32)
        # Normalize
        self.node_embeddings /= np.linalg.norm(self.node_embeddings, axis=1, keepdims=True)

        self.query_embedding = self.node_embeddings[4].copy()  # Query symptom is node 4

    def test_rk4_trajectory_and_energy(self):
        """Verify RK4 forward integration produces correct shapes and monotonically positive energy."""
        model = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.0,
            alpha_source=0.3,
            steps=20,
            t_max=2.0,
            integration_method="rk4",
        )

        solution = model.solve(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            seed_indices=[4],
        )

        self.assertIsInstance(solution, NeuralODESolution)
        self.assertEqual(solution.num_steps, 20)
        self.assertEqual(solution.num_nodes, self.num_nodes)
        self.assertEqual(solution.latent_dim, self.d_model)
        self.assertEqual(solution.energy.shape, (self.num_nodes,))
        self.assertTrue(np.all(solution.energy >= 0.0))
        # Causal ancestors 0..4 receive positive energy while disconnected nodes 5..24 stay isolated at 0
        self.assertGreater(float(solution.energy[0]), 0.0)
        self.assertAlmostEqual(float(np.max(solution.energy[5:])), 0.0, places=6)

        top = solution.top_nodes(5)
        self.assertEqual(len(top), 5)
        self.assertIn(top[0][2], range(self.num_nodes))

    def test_dopri5_integration(self):
        """Verify adaptive Dopri5 solver via torchdiffeq."""
        model = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.0,
            alpha_source=0.2,
            steps=15,
            t_max=1.5,
            integration_method="dopri5",
        )

        solution = model.solve(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            top_seeds=2,
        )

        self.assertEqual(solution.trajectory.shape, (15, self.num_nodes, self.d_model))
        self.assertEqual(len(solution.energy), self.num_nodes)

    def test_source_anchor_prevents_oversmoothing(self):
        """Verify that the GRAND++ source anchor S_q preserves seed activation."""
        # Model with source term
        model_with_source = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.5,
            alpha_source=1.0,
            steps=30,
            t_max=5.0,
        )
        sol_with = model_with_source.solve(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            seed_indices=[4],
        )

        # Model without source term
        model_no_source = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.5,
            alpha_source=0.0,
            steps=30,
            t_max=5.0,
        )
        sol_without = model_no_source.solve(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            seed_indices=[4],
        )

        # At the end of time horizon (t=5.0), the source-anchored trajectory preserves higher energy at the seed
        end_norm_with = np.linalg.norm(sol_with.trajectory[-1, 4])
        end_norm_without = np.linalg.norm(sol_without.trajectory[-1, 4])
        self.assertGreater(end_norm_with, end_norm_without)

    def test_train_step_gradient_flow(self):
        """Verify backpropagation through Neural ODE dynamics."""
        model = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.0,
            alpha_source=0.3,
            steps=10,
            t_max=1.0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        A_dense = nx.to_numpy_array(self.graph, nodelist=range(self.num_nodes), dtype=np.float32)
        d_in = np.sum(A_dense, axis=0)
        D_in = np.diag(d_in)
        L_dense = D_in - A_dense
        d_in_safe = np.where(d_in > 0, d_in, 1.0)
        A_norm_dense = A_dense / d_in_safe[None, :]

        L_c_t = torch.tensor(L_dense, dtype=torch.float32)
        A_norm_t = torch.tensor(A_norm_dense, dtype=torch.float32)
        H0_t = torch.tensor(self.node_embeddings, dtype=torch.float32)
        q_t = torch.tensor(self.query_embedding, dtype=torch.float32).unsqueeze(0)
        S_q_t = torch.zeros_like(H0_t)
        S_q_t[4] = q_t

        loss = model.train_step(
            L_c=L_c_t,
            A_norm=A_norm_t,
            H0=H0_t,
            q_emb=q_t,
            S_q=S_q_t,
            positive_indices=[0, 1, 2, 3],
            negative_indices=[10, 11, 12],
            optimizer=optimizer,
        )

        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(loss, 0.0)

    def test_run_neural_ode_rag_function(self):
        """Verify high-level run_neural_ode_rag wrapper function."""
        top_idx, lat, energy, sol = run_neural_ode_rag(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            top_k=5,
            steps=15,
        )

        self.assertEqual(len(top_idx), 5)
        self.assertGreater(lat, 0.0)
        self.assertEqual(len(energy), self.num_nodes)
        self.assertIsInstance(sol, NeuralODESolution)

    def test_resolve_device(self):
        """Verify auto/explicit device resolution helper."""
        from causal_rag.neural_ode import resolve_device

        self.assertEqual(resolve_device("cpu"), "cpu")
        expected_auto = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(resolve_device("auto"), expected_auto)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_solve_and_train_step(self):
        """Verify NeuralCausalODE forward solve and backward training step on CUDA GPU."""
        d_model = self.node_embeddings.shape[1]
        model = NeuralCausalODE(
            d_model=d_model,
            kappa=1.2,
            alpha_source=0.4,
            hidden_dim=16,
            integration_method="rk4",
            steps=10,
            t_max=1.5,
        )
        sol = model.solve(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=self.query_embedding,
            top_seeds=2,
            device="cuda",
        )
        self.assertTrue(next(model.parameters()).is_cuda)
        self.assertEqual(sol.energy.shape, (self.num_nodes,))
        self.assertTrue(np.all(np.isfinite(sol.energy)))
        self.assertGreater(sol.energy.sum(), 0.0)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        A_dense = nx.to_numpy_array(self.graph, nodelist=range(self.num_nodes), dtype=np.float32)
        d_in = np.sum(A_dense, axis=0)
        L_dense = np.diag(d_in) - A_dense
        d_in_safe = np.where(d_in > 0, d_in, 1.0)
        A_norm_dense = A_dense / d_in_safe[None, :]

        dev = torch.device("cuda")
        L_c_t = torch.tensor(L_dense, dtype=torch.float32, device=dev)
        A_norm_t = torch.tensor(A_norm_dense, dtype=torch.float32, device=dev)
        H0_t = torch.tensor(self.node_embeddings, dtype=torch.float32, device=dev)
        q_t = torch.tensor(self.query_embedding, dtype=torch.float32, device=dev).unsqueeze(0)
        S_q_t = torch.zeros_like(H0_t)
        S_q_t[4] = q_t

        loss = model.train_step(
            L_c=L_c_t,
            A_norm=A_norm_t,
            H0=H0_t,
            q_emb=q_t,
            S_q=S_q_t,
            positive_indices=[0, 1, 2, 3],
            negative_indices=[10, 11, 12],
            optimizer=optimizer,
        )
        self.assertIsInstance(loss, float)
        self.assertTrue(np.isfinite(loss))
        self.assertGreaterEqual(loss, 0.0)

    def test_trained_model_preserves_mass_conservation_and_isolation(self):
        """Verify learned edge-gated L_theta strictly preserves 1^T L_theta = 0^T and distractor isolation."""
        model = NeuralCausalODE(
            d_model=self.d_model,
            kappa=1.0,
            alpha_source=0.3,
            hidden_dim=16,
            steps=12,
            t_max=1.5,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        A_dense = nx.to_numpy_array(self.graph, nodelist=range(self.num_nodes), dtype=np.float32)
        d_in = np.sum(A_dense, axis=0)
        L_dense = np.diag(d_in) - A_dense
        d_in_safe = np.where(d_in > 0, d_in, 1.0)
        A_norm_dense = A_dense / d_in_safe[None, :]

        L_c_t = torch.tensor(L_dense, dtype=torch.float32)
        A_norm_t = torch.tensor(A_norm_dense, dtype=torch.float32)
        X_t = torch.tensor(self.node_embeddings, dtype=torch.float32)
        s_vec = torch.zeros((self.num_nodes, 1), dtype=torch.float32)
        s_vec[4] = 1.0
        H0_t = s_vec * X_t
        q_t = torch.tensor(self.query_embedding, dtype=torch.float32).unsqueeze(0)
        S_q_t = s_vec * q_t

        for _ in range(3):
            model.train_step(
                L_c=L_c_t,
                A_norm=A_norm_t,
                H0=H0_t,
                q_emb=q_t,
                S_q=S_q_t,
                positive_indices=[0, 1, 2, 3, 4],
                negative_indices=list(range(5, self.num_nodes)),
                optimizer=optimizer,
                node_features=X_t,
            )

        with torch.no_grad():
            L_theta = model._build_conservative_laplacian(L_c_t, X_t, q_t)
            col_sums = L_theta.sum(dim=0).abs().max().item()
            self.assertLess(col_sums, 1e-5)

        sol_cpu = model.solve(
            self.graph, self.node_embeddings, self.query_embedding, seed_indices=[4], device="cpu"
        )
        self.assertGreater(float(sol_cpu.energy[0]), 0.0)
        self.assertAlmostEqual(float(np.max(sol_cpu.energy[5:])), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
