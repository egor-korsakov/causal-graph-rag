"""Neural Graph Differential Equations for Continuous Causal Dynamics.

Implements the three-level neuro-differential framework formulated for causal RAG:
    dH(tau)/dtau = -kappa * L_c * H(tau) + F_theta(H(tau), A_c, q, tau) + S_q

where:
- H(tau) in R^{N x d} represents continuous latent representations of graph nodes.
- L_c = D_in - A is the directed causal Laplacian operator.
- F_theta(H, A_c, q, tau) is a parameterized neural velocity field (drift operator)
  modeling continuous nonlinear interaction between node states, causal message passing,
  and the semantic query vector q.
- S_q is a continuous query source/anchor term (inspired by GRAND++) preventing
  oversmoothing and maintaining causal focus on query seed nodes.
- Causal energy is computed via temporal quadrature:
    E_i = int_0^T [ ||h_i(tau)||_2 + beta * max(0, <h_i(tau), q>) ] dtau.

Supports numerical integration via torchdiffeq (Dopri5, RK4, Euler) with a built-in
vectorized RK4 fallback.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchdiffeq import odeint as torch_odeint
    HAS_TORCHDIFFEQ = True
except ImportError:
    HAS_TORCHDIFFEQ = False


@dataclass
class NeuralODESolution:
    """Stores the continuous trajectory and causal energy resulting from Neural Graph ODE diffusion."""

    t_eval: np.ndarray
    trajectory: np.ndarray  # Shape: (num_steps, num_nodes, d)
    energy: np.ndarray      # Shape: (num_nodes,)
    node_names: List[str]
    kappa: float
    alpha_source: float
    integration_method: str
    seed_indices: Optional[List[int]] = None

    @property
    def num_steps(self) -> int:
        """Number of discrete time integration observation points."""
        return len(self.t_eval)

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        return self.trajectory.shape[1]

    @property
    def latent_dim(self) -> int:
        """Dimensionality of the latent node representations."""
        return self.trajectory.shape[2]

    def top_nodes(self, k: int = 10) -> List[Tuple[str, float, int]]:
        """Return the top-k nodes ranked by accumulated continuous causal energy.

        Parameters
        ----------
        k : int, default=10
            Number of highest-energy nodes to return.

        Returns
        -------
        List[Tuple[str, float, int]]
            Tuples of (node_name, causal_energy, node_idx).
        """
        sorted_indices = np.argsort(self.energy)[::-1][:k]
        return [
            (self.node_names[idx], float(self.energy[idx]), int(idx))
            for idx in sorted_indices
        ]


class CausalODEFunction(nn.Module):
    """Right-hand side velocity function of the Causal Graph Neural ODE:

        dH/dtau = -kappa * L_c * H + F_theta(H, A_c, q, tau) + S_q
    """

    def __init__(
        self,
        d_model: int,
        L_c: torch.Tensor,
        A_norm: torch.Tensor,
        q_emb: torch.Tensor,
        S_q: torch.Tensor,
        kappa: float = 1.0,
        alpha_source: float = 0.5,
        hidden_dim: Optional[int] = None,
        use_time_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.kappa = kappa
        self.alpha_source = alpha_source
        self.use_time_encoding = use_time_encoding

        # Register non-parameter graph tensors as buffers
        self.register_buffer("L_c", L_c)
        self.register_buffer("A_norm", A_norm)
        self.register_buffer("q_emb", q_emb)  # Shape: (1, d_model)
        self.register_buffer("S_q", S_q)      # Shape: (N, d_model)

        h_dim = hidden_dim or max(d_model, 64)
        input_dim = d_model * 3 + (16 if use_time_encoding else 0)

        # Non-linear velocity field F_theta
        self.net = nn.Sequential(
            nn.Linear(input_dim, h_dim),
            nn.GELU(),
            nn.LayerNorm(h_dim),
            nn.Linear(h_dim, d_model),
            nn.Tanh(),  # Bounded drift for numerical Lipschitz stability
        )
        # Learnable gating multiplier for drift intensity
        self.drift_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def _time_embedding(self, tau: torch.Tensor, dim: int = 16) -> torch.Tensor:
        """Sinusoidal continuous time embedding."""
        half_dim = dim // 2
        freqs = torch.exp(
            torch.arange(half_dim, dtype=torch.float32, device=tau.device)
            * -(math.log(10000.0) / (half_dim - 1))
        )
        args = tau.view(-1, 1) * freqs.view(1, -1)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, tau: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """Evaluate dH/dtau at continuous time tau.

        Parameters
        ----------
        tau : torch.Tensor
            Current continuous integration scalar time.
        H : torch.Tensor
            Current node latent representation matrix of shape (N, d_model).

        Returns
        -------
        torch.Tensor
            Time derivative dH/dtau of shape (N, d_model).
        """
        N = H.shape[0]

        # 1. Directed Causal Laplacian Diffusion: -kappa * L_c * H
        if self.L_c.is_sparse:
            diffusion = -self.kappa * torch.sparse.mm(self.L_c, H)
        else:
            diffusion = -self.kappa * torch.matmul(self.L_c, H)

        # 2. Causal Neighborhood Message Passing: Z = A_norm * H
        if self.A_norm.is_sparse:
            Z = torch.sparse.mm(self.A_norm, H)
        else:
            Z = torch.matmul(self.A_norm, H)

        # 3. Query Context Broadcast: Q in R^{N x d}
        Q = self.q_emb.expand(N, -1)

        # 4. Construct features for F_theta
        features = [H, Z, Q]
        if self.use_time_encoding:
            tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(tau, device=H.device)
            t_emb = self._time_embedding(tau_tensor, dim=16).expand(N, -1)
            features.append(t_emb)

        cat_feat = torch.cat(features, dim=-1)
        F_theta = self.drift_scale * self.net(cat_feat)

        # 5. GRAND++ Anchor Source Term: S_q
        source = self.alpha_source * self.S_q

        # Complete Continuous Dynamics Equation
        dH_dt = diffusion + F_theta + source
        return dH_dt


class NeuralCausalODE(nn.Module):
    """End-to-End Neural Graph Differential Equation Architecture for Causal RAG."""

    def __init__(
        self,
        d_model: int,
        kappa: float = 1.2,
        alpha_source: float = 0.4,
        hidden_dim: Optional[int] = None,
        integration_method: str = "rk4",
        t_max: float = 4.0,
        steps: int = 50,
        beta_query_align: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.kappa = kappa
        self.alpha_source = alpha_source
        self.hidden_dim = hidden_dim or max(d_model, 64)
        self.integration_method = integration_method
        self.t_max = t_max
        self.steps = steps
        self.beta_query_align = beta_query_align

        # Trainable projection heads for query and node alignment
        self.node_proj = nn.Linear(d_model, d_model)
        self.query_proj = nn.Linear(d_model, d_model)

        # Template network for velocity field
        self.velocity_net = nn.Sequential(
            nn.Linear(d_model * 3 + 16, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, d_model),
            nn.Tanh(),
        )
        # Initialize output layer near zero for stable baseline physical dynamics before gradient training
        nn.init.zeros_(self.velocity_net[-2].weight)
        nn.init.zeros_(self.velocity_net[-2].bias)
        self.drift_scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def _rk4_integrator(
        self,
        func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        y0: torch.Tensor,
        t_points: torch.Tensor,
    ) -> torch.Tensor:
        """Built-in vectorized 4th-order Runge-Kutta ODE solver."""
        device = y0.device
        dtype = y0.dtype
        num_steps = len(t_points)
        trajectory = [y0]
        y = y0

        for i in range(num_steps - 1):
            t = t_points[i]
            dt = t_points[i + 1] - t

            k1 = func(t, y)
            k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1)
            k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2)
            k4 = func(t + dt, y + dt * k3)

            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            trajectory.append(y)

        return torch.stack(trajectory, dim=0)

    def forward_trajectory(
        self,
        L_c: torch.Tensor,
        A_norm: torch.Tensor,
        H0: torch.Tensor,
        q_emb: torch.Tensor,
        S_q: torch.Tensor,
        t_eval: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Solve the continuous Neural ODE trajectory from tau=0 to tau=T_max.

        Returns
        -------
        torch.Tensor
            Trajectory of shape (num_steps, num_nodes, d_model).
        """
        device = H0.device
        if t_eval is None:
            t_eval = torch.linspace(0.0, self.t_max, self.steps, device=device)

        # Instantiate ODE system function
        ode_func = CausalODEFunction(
            d_model=self.d_model,
            L_c=L_c,
            A_norm=A_norm,
            q_emb=q_emb,
            S_q=S_q,
            kappa=self.kappa,
            alpha_source=self.alpha_source,
            hidden_dim=self.hidden_dim,
            use_time_encoding=True,
        )
        # Share weights with module
        ode_func.net = self.velocity_net
        ode_func.drift_scale = self.drift_scale

        if HAS_TORCHDIFFEQ and self.integration_method in ["dopri5", "rk4", "euler"]:
            try:
                trajectory = torch_odeint(
                    ode_func,
                    H0,
                    t_eval,
                    method=self.integration_method,
                    rtol=1e-4,
                    atol=1e-5,
                )
                return trajectory
            except Exception:
                # Fallback to built-in vectorized RK4 if torchdiffeq encounters numerical step issues
                return self._rk4_integrator(ode_func, H0, t_eval)
        else:
            return self._rk4_integrator(ode_func, H0, t_eval)

    def solve(
        self,
        graph: nx.DiGraph,
        node_embeddings: np.ndarray,
        query_embedding: np.ndarray,
        node_names: Optional[List[str]] = None,
        top_seeds: int = 3,
        seed_indices: Optional[List[int]] = None,
        device: str = "cpu",
    ) -> NeuralODESolution:
        """Execute end-to-end continuous neural retrieval over the causal graph.

        Parameters
        ----------
        graph : nx.DiGraph
            Directed causal knowledge graph.
        node_embeddings : np.ndarray
            Semantic representations of graph nodes of shape (N, d).
        query_embedding : np.ndarray
            Query vector of shape (d,).
        node_names : List[str], optional
            Human-readable labels for graph nodes.
        top_seeds : int, default=3
            Number of seed symptom nodes to initialize if seed_indices is None.
        seed_indices : List[int], optional
            Directly specified seed node indices.
        device : str, default='cpu'
            PyTorch compute device ('cpu' or 'cuda').

        Returns
        -------
        NeuralODESolution
            Continuous trajectory, integrated causal energy, and top-ranked causes.
        """
        self.eval()
        N, d = node_embeddings.shape
        if node_names is not None:
            names = list(node_names)
            graph_nodes = set(graph.nodes())
            if not set(names).issubset(graph_nodes):
                G_matched = nx.DiGraph()
                G_matched.add_nodes_from(names)
                for u, v, d in graph.edges(data=True):
                    if u in G_matched and v in G_matched:
                        G_matched.add_edge(u, v, **d)
                A_dense = nx.to_numpy_array(G_matched, nodelist=names, weight="weight", dtype=np.float32)
            else:
                A_dense = nx.to_numpy_array(graph, nodelist=names, weight="weight", dtype=np.float32)
        else:
            names = list(graph.nodes())
            A_dense = nx.to_numpy_array(graph, nodelist=names, weight="weight", dtype=np.float32)

        # In-degree diagonal matrix
        d_in = np.sum(A_dense, axis=0)
        D_in = np.diag(d_in)
        L_dense = D_in - A_dense

        # In-degree normalized adjacency for causal message propagation
        d_in_safe = np.where(d_in > 0, d_in, 1.0)
        A_norm_dense = A_dense / d_in_safe[:, None]

        # Convert to PyTorch tensors
        dev = torch.device(device)
        L_c_t = torch.tensor(L_dense, dtype=torch.float32, device=dev)
        A_norm_t = torch.tensor(A_norm_dense, dtype=torch.float32, device=dev)

        # 2. Setup Query and Seed Activation
        q_norm = query_embedding / max(np.linalg.norm(query_embedding), 1e-8)
        q_t = torch.tensor(q_norm, dtype=torch.float32, device=dev).unsqueeze(0)  # (1, d)

        if seed_indices is None:
            sims = np.dot(node_embeddings, q_norm)
            seeds = list(np.argsort(sims)[::-1][:top_seeds])
        else:
            seeds = list(seed_indices)

        # Initial impulse vector s in R^N
        s_vector = np.zeros((N, 1), dtype=np.float32)
        for s_idx in seeds:
            s_vector[s_idx] = 1.0 / len(seeds)

        # Initial state H0: node embeddings modulated with seed activation
        H0_np = (0.05 * node_embeddings + 0.95 * s_vector * node_embeddings).astype(np.float32)
        # Source term S_q continuously injects seed query energy
        S_q_np = s_vector * q_norm[None, :]

        H0_t = torch.tensor(H0_np, dtype=torch.float32, device=dev)
        S_q_t = torch.tensor(S_q_np, dtype=torch.float32, device=dev)

        # 3. Integrate Continuous Trajectory
        t_eval_np = np.linspace(0.0, self.t_max, self.steps)
        t_eval_t = torch.tensor(t_eval_np, dtype=torch.float32, device=dev)

        with torch.no_grad():
            trajectory_t = self.forward_trajectory(
                L_c=L_c_t,
                A_norm=A_norm_t,
                H0=H0_t,
                q_emb=q_t,
                S_q=S_q_t,
                t_eval=t_eval_t,
            )

        trajectory_np = trajectory_t.cpu().numpy()  # (steps, N, d)

        # 4. Compute Causal Energy Quadrature E_i = int_0^T [ ||h_i(t)|| + beta * <h_i(t), q> ] dt
        # Norm term: (steps, N)
        latent_norms = np.linalg.norm(trajectory_np, axis=-1)
        # Query alignment term: (steps, N)
        q_align = np.einsum("tnd,d->tn", trajectory_np, q_norm)
        q_align_positive = np.maximum(0.0, q_align)

        instantaneous_energy = latent_norms + self.beta_query_align * q_align_positive
        from scipy.integrate import trapezoid
        total_energy = trapezoid(instantaneous_energy, t_eval_np, axis=0)

        return NeuralODESolution(
            t_eval=t_eval_np,
            trajectory=trajectory_np,
            energy=total_energy,
            node_names=names,
            kappa=self.kappa,
            alpha_source=self.alpha_source,
            integration_method=self.integration_method,
            seed_indices=seeds,
        )

    def train_step(
        self,
        L_c: torch.Tensor,
        A_norm: torch.Tensor,
        H0: torch.Tensor,
        q_emb: torch.Tensor,
        S_q: torch.Tensor,
        positive_indices: List[int],
        negative_indices: List[int],
        optimizer: torch.optim.Optimizer,
        margin: float = 0.5,
        smoothness_reg: float = 0.01,
    ) -> float:
        """Perform a single contrastive optimization step via backpropagation.

        Optimizes velocity field parameters theta so that ground-truth causal nodes
        accumulate higher integrated energy than distractor nodes while penalizing
        excessive trajectory derivative (Dirichlet smoothness).
        """
        self.train()
        optimizer.zero_grad()

        trajectory = self.forward_trajectory(L_c, A_norm, H0, q_emb, S_q)
        # Integrate energy: (N,)
        norms = torch.norm(trajectory, dim=-1)  # (steps, N)
        q_norm = q_emb / torch.norm(q_emb, dim=-1, keepdim=True).clamp(min=1e-8)
        align = torch.einsum("tnd,bd->tn", trajectory, q_norm)
        energy = torch.mean(norms + self.beta_query_align * F.relu(align), dim=0)  # (N,)

        pos_energy = energy[positive_indices].mean()
        neg_energy = energy[negative_indices].mean()

        # Contrastive margin loss
        rank_loss = F.relu(margin - pos_energy + neg_energy)

        # Smoothness regularization (Dirichlet energy along time)
        diff = trajectory[1:] - trajectory[:-1]
        smooth_loss = torch.mean(diff ** 2)

        total_loss = rank_loss + smoothness_reg * smooth_loss
        total_loss.backward()
        optimizer.step()

        return float(total_loss.item())


def run_neural_ode_rag(
    graph: nx.DiGraph,
    node_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    node_names: Optional[List[str]] = None,
    top_k: int = 15,
    kappa: float = 1.2,
    alpha_source: float = 0.4,
    top_seeds: int = 3,
    seed_indices: Optional[List[int]] = None,
    steps: int = 50,
    integration_method: str = "rk4",
    neural_model: Optional[NeuralCausalODE] = None,
) -> Tuple[np.ndarray, float, np.ndarray, NeuralODESolution]:
    """Execute Continuous Neural Graph ODE RAG retrieval.

    Parameters
    ----------
    graph : nx.DiGraph
        Directed causal knowledge graph.
    node_embeddings : np.ndarray
        Array of node vectors of shape (N, d).
    query_embedding : np.ndarray
        Query vector of shape (d,).
    node_names : List[str], optional
        Human-readable node names.
    top_k : int, default=15
        Number of top nodes to retrieve.
    kappa : float, default=1.2
        Causal conduction rate.
    alpha_source : float, default=0.4
        Strength of GRAND++ query source anchor.
    top_seeds : int, default=3
        Number of seed symptom nodes.
    seed_indices : List[int], optional
        Directly specified seed node indices.
    steps : int, default=50
        Time integration points.
    integration_method : str, default='rk4'
        ODE solver algorithm ('rk4', 'dopri5', 'euler').
    neural_model : NeuralCausalODE, optional
        Pre-instantiated or fine-tuned model instance.

    Returns
    -------
    top_indices : np.ndarray
        Retrieved node indices ranked by accumulated causal energy.
    latency_ms : float
        Retrieval latency in milliseconds.
    energy_scores : np.ndarray
        Full energy array for all nodes.
    solution : NeuralODESolution
        Complete solution object with trajectory and metadata.
    """
    t_start = time.perf_counter()

    d = node_embeddings.shape[1]
    model = neural_model or NeuralCausalODE(
        d_model=d,
        kappa=kappa,
        alpha_source=alpha_source,
        integration_method=integration_method,
        steps=steps,
    )

    solution = model.solve(
        graph=graph,
        node_embeddings=node_embeddings,
        query_embedding=query_embedding,
        node_names=node_names,
        top_seeds=top_seeds,
        seed_indices=seed_indices,
    )

    energy = solution.energy
    top_indices = np.argsort(energy)[::-1][:top_k]
    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return top_indices, latency_ms, energy, solution
