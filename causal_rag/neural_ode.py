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


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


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
    """Conservative edge-gated right-hand side of the Neural Graph ODE:

        dH/dtau = -kappa_theta(tau, q) * L_theta(X_feat, q) * H + alpha_source * (S_q - M_seed * H)

    Because L_theta = diag(1^T A_theta) - A_theta is constructed exclusively over
    existing non-zero edges of A with non-negative conductances A_theta >= 0,
    column sums remain strictly zero (1^T L_theta = 0^T) at all times tau, preserving
    total activation mass and isolating disconnected semantic distractors.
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
        L_theta: Optional[torch.Tensor] = None,
        time_gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.kappa = kappa
        self.alpha_source = alpha_source
        self.use_time_encoding = use_time_encoding
        self.time_gate_fn = time_gate_fn

        # Register non-parameter graph tensors / precomputed conservative operator
        self.register_buffer("L_c", L_c)
        self.register_buffer("A_norm", A_norm)
        self.register_buffer("q_emb", q_emb)  # Shape: (1, d_model)
        self.register_buffer("S_q", S_q)      # Shape: (N, d_model)
        self._L_theta_ref = L_theta  # Keep autograd graph intact when passed from forward_trajectory
        self.register_buffer("seed_mask", (S_q.abs().sum(dim=-1, keepdim=True) > 0).to(S_q.dtype))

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
        """Evaluate conservative dH/dtau at continuous time tau."""
        L_op = self._L_theta_ref if self._L_theta_ref is not None else self.L_c
        kappa_eff: Union[float, torch.Tensor] = self.kappa
        if self.time_gate_fn is not None and self.use_time_encoding:
            tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(tau, device=H.device)
            t_emb = self._time_embedding(tau_tensor, dim=16)
            kappa_eff = self.kappa * self.time_gate_fn(t_emb)

        if L_op.is_sparse:
            diffusion = -kappa_eff * torch.sparse.mm(L_op, H)
        else:
            diffusion = -kappa_eff * torch.matmul(L_op, H)

        source = self.alpha_source * (self.S_q - self.seed_mask * H)
        return diffusion + source


class NeuralCausalODE(nn.Module):
    """End-to-End Conservative Edge-Gated Neural Graph Differential Equation for Causal RAG."""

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
        self.hidden_dim = hidden_dim or min(max(d_model, 24), 48)
        self.edge_dim = min(max(self.hidden_dim, 16), 32)
        self.integration_method = integration_method
        self.t_max = t_max
        self.steps = steps
        self.beta_query_align = beta_query_align

        # Low-parameter rotation-invariant geometric edge scorer (~1k params total -> zero overfitting):
        # features per edge (src -> dst): [cos(src, q), cos(dst, q), cos(src, dst), prod, diff, log1p(w)]
        self.edge_scorer = nn.Sequential(
            nn.Linear(6, self.edge_dim),
            nn.GELU(),
            nn.Linear(self.edge_dim, self.edge_dim),
            nn.GELU(),
            nn.Linear(self.edge_dim, 1),
        )
        # Smooth temporal conductivity modulator kappa(tau)
        self.time_net = nn.Sequential(
            nn.Linear(16, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Zero-initialize output layers so untrained dynamics exactly match physical Linear Causal ODE
        nn.init.zeros_(self.edge_scorer[-1].weight)
        nn.init.zeros_(self.edge_scorer[-1].bias)
        nn.init.zeros_(self.time_net[-1].weight)
        nn.init.zeros_(self.time_net[-1].bias)
        self.drift_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.time_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def _compute_edge_gates(
        self,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        X_feat: torch.Tensor,
        q_emb: torch.Tensor,
        base_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute bounded non-negative edge conductance multipliers g_ij in (0.05, 1.95)."""
        if src_idx.numel() == 0:
            return torch.empty(0, dtype=X_feat.dtype, device=X_feat.device)

        X_norm = X_feat / X_feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        q_vec = q_emb.view(1, -1)
        q_norm = q_vec / q_vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        cos_q = torch.matmul(X_norm, q_norm.t()).squeeze(-1)  # (N,)
        c_src = cos_q[src_idx]
        c_dst = cos_q[dst_idx]
        c_edge = (X_norm[src_idx] * X_norm[dst_idx]).sum(dim=-1)
        log_w = torch.log1p(
            base_w if base_w is not None else torch.ones_like(c_src)
        )

        edge_feat = torch.stack(
            [c_src, c_dst, c_edge, c_src * c_dst, c_src - c_dst, log_w],
            dim=-1,
        )
        raw_logits = self.edge_scorer(edge_feat).squeeze(-1)
        # Centered sigmoid in (0.05, 1.95); equals 1.0 when raw_logits == 0
        return 0.05 + 1.90 * torch.sigmoid(self.drift_scale * raw_logits)

    def _build_conservative_laplacian(
        self,
        L_c: torch.Tensor,
        X_feat: torch.Tensor,
        q_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct base edges A from L_c and build edge-gated L_theta with 1^T L_theta = 0^T."""
        if L_c.is_sparse:
            L_coal = L_c.coalesce()
            idx = L_coal.indices()
            vals = L_coal.values()
            off_diag = idx[0] != idx[1]
            src_idx = idx[0][off_diag]
            dst_idx = idx[1][off_diag]
            base_w = (-vals[off_diag]).clamp(min=0.0)
            pos_mask = base_w > 1e-12
            src_idx, dst_idx, base_w = src_idx[pos_mask], dst_idx[pos_mask], base_w[pos_mask]
            gates = self._compute_edge_gates(src_idx, dst_idx, X_feat, q_emb, base_w=base_w)
            w_theta = base_w * gates

            n = L_c.shape[0]
            d_in = torch.zeros(n, dtype=L_c.dtype, device=L_c.device)
            if dst_idx.numel() > 0:
                d_in.index_add_(0, dst_idx, w_theta)
            diag_idx = torch.arange(n, device=L_c.device)
            all_idx = torch.cat(
                [torch.stack([diag_idx, diag_idx], dim=0), torch.stack([src_idx, dst_idx], dim=0)],
                dim=1,
            )
            all_vals = torch.cat([d_in, -w_theta], dim=0)
            return torch.sparse_coo_tensor(all_idx, all_vals, size=(n, n)).coalesce()

        n = L_c.shape[0]
        eye = torch.eye(n, dtype=L_c.dtype, device=L_c.device)
        A_base = ((-L_c) * (1.0 - eye)).clamp(min=0.0)
        nz = (A_base > 1e-12).nonzero(as_tuple=False)
        if nz.shape[0] == 0:
            return torch.zeros_like(L_c)

        src_idx, dst_idx = nz[:, 0], nz[:, 1]
        base_w = A_base[src_idx, dst_idx]
        gates = self._compute_edge_gates(src_idx, dst_idx, X_feat, q_emb, base_w=base_w)
        w_theta = base_w * gates

        A_theta = torch.zeros_like(A_base)
        A_theta[src_idx, dst_idx] = w_theta
        d_in = A_theta.sum(dim=0)
        return torch.diag(d_in) - A_theta

    def _make_time_gate_fn(self, q_emb: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Create smooth positive temporal modulation multiplier kappa_scale(tau) > 0."""
        def time_gate(t_emb: torch.Tensor) -> torch.Tensor:
            raw_t = self.time_net(t_emb).squeeze()
            # Centered at 1.0 when time_net output is 0 -> preserves baseline kappa at init
            return 0.25 + 1.50 * torch.sigmoid(self.time_scale * raw_t)

        return time_gate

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
        node_features: Optional[torch.Tensor] = None,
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

        feat = node_features if node_features is not None else H0
        L_theta = self._build_conservative_laplacian(L_c, feat, q_emb)
        time_gate_fn = self._make_time_gate_fn(q_emb)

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
            L_theta=L_theta,
            time_gate_fn=time_gate_fn,
        ).to(device)

        if self.integration_method == "rk4":
            return self._rk4_integrator(ode_func, H0, t_eval)
        if HAS_TORCHDIFFEQ and self.integration_method in ["dopri5", "euler"]:
            try:
                return torch_odeint(
                    ode_func,
                    H0,
                    t_eval,
                    method=self.integration_method,
                    rtol=1e-4,
                    atol=1e-5,
                )
            except Exception:
                return self._rk4_integrator(ode_func, H0, t_eval)
        return self._rk4_integrator(ode_func, H0, t_eval)

    def solve(
        self,
        graph: nx.DiGraph,
        node_embeddings: np.ndarray,
        query_embedding: np.ndarray,
        node_names: Optional[List[str]] = None,
        top_seeds: int = 3,
        seed_indices: Optional[List[int]] = None,
        device: str = "auto",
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
                A_sparse = nx.to_scipy_sparse_array(G_matched, nodelist=names, weight="weight", format="csr")
            else:
                A_sparse = nx.to_scipy_sparse_array(graph, nodelist=names, weight="weight", format="csr")
        else:
            names = list(graph.nodes())
            A_sparse = nx.to_scipy_sparse_array(graph, nodelist=names, weight="weight", format="csr")

        # In-degree diagonal matrix L_c = D_in - A (sparse CSR)
        A_f32 = A_sparse.astype(np.float32)
        d_in = np.asarray(A_f32.sum(axis=0)).flatten().astype(np.float32)
        d_in_safe = np.where(d_in > 0, d_in, 1.0).astype(np.float32)
        L_csr = (sp.diags(d_in, format="csr") - A_f32).tocsr()
        A_norm_csr = (A_f32 @ sp.diags(1.0 / d_in_safe, format="csr")).tocsr()

        resolved_device = resolve_device(device)
        dev = torch.device(resolved_device)
        self.to(dev)

        # 2. Setup Query and Seed Activation (strictly zero outside seed symptom nodes)
        q_norm = (query_embedding / max(np.linalg.norm(query_embedding), 1e-8)).astype(np.float32)

        if seed_indices is None:
            norm_emb = node_embeddings / np.maximum(np.linalg.norm(node_embeddings, axis=1, keepdims=True), 1e-8)
            sims = np.dot(norm_emb, q_norm)
            seeds = list(np.argsort(sims)[::-1][:top_seeds])
            seed_logits = sims[seeds] / 0.1
            seed_logits = seed_logits - np.max(seed_logits)
            seed_weights = np.exp(seed_logits)
            seed_weights = seed_weights / np.maximum(np.sum(seed_weights), 1e-8)
        else:
            seeds = list(seed_indices)
            seed_weights = np.full(len(seeds), 1.0 / max(1, len(seeds)), dtype=np.float32)

        # Initial impulse vector s in R^N (confidence-weighted when seeds chosen automatically)
        s_vector = np.zeros((N, 1), dtype=np.float32)
        for idx_pos, s_idx in enumerate(seeds):
            s_vector[s_idx] = float(seed_weights[idx_pos])

        # Strict causal initialization: non-zero ONLY at seed nodes (isolates distractors)
        H0_np = (s_vector * node_embeddings).astype(np.float32)
        # Source term S_q continuously anchors seed query energy
        S_q_np = (s_vector * q_norm[None, :]).astype(np.float32)

        # 3. Integrate Continuous Trajectory
        t_eval_np = np.linspace(0.0, self.t_max, self.steps)

        if dev.type == "cpu" and self.integration_method == "rk4":
            trajectory_np = self._solve_rk4_cpu(
                A_csr=A_f32,
                H0_np=H0_np,
                X_feat_np=node_embeddings.astype(np.float32),
                q_norm=q_norm,
                S_q_np=S_q_np,
                seed_mask_np=(s_vector > 0).astype(np.float32),
                t_eval_np=t_eval_np,
            )
        else:
            dense_threshold = 4096 if dev.type == "cuda" else 256
            if N <= dense_threshold:
                L_c_t = torch.tensor(L_csr.toarray(), dtype=torch.float32, device=dev)
                A_norm_t = torch.tensor(A_norm_csr.toarray(), dtype=torch.float32, device=dev)
            else:
                L_coo = L_csr.tocoo()
                A_coo = A_norm_csr.tocoo()
                L_c_t = torch.sparse_coo_tensor(
                    torch.tensor(np.vstack([L_coo.row, L_coo.col]), dtype=torch.long, device=dev),
                    torch.tensor(L_coo.data, dtype=torch.float32, device=dev),
                    size=(N, N),
                    device=dev,
                ).coalesce()
                A_norm_t = torch.sparse_coo_tensor(
                    torch.tensor(np.vstack([A_coo.row, A_coo.col]), dtype=torch.long, device=dev),
                    torch.tensor(A_coo.data, dtype=torch.float32, device=dev),
                    size=(N, N),
                    device=dev,
                ).coalesce()

            q_t = torch.tensor(q_norm, dtype=torch.float32, device=dev).unsqueeze(0)
            H0_t = torch.tensor(H0_np, dtype=torch.float32, device=dev)
            X_feat_t = torch.tensor(node_embeddings, dtype=torch.float32, device=dev)
            S_q_t = torch.tensor(S_q_np, dtype=torch.float32, device=dev)
            t_eval_t = torch.tensor(t_eval_np, dtype=torch.float32, device=dev)

            with torch.no_grad():
                trajectory_t = self.forward_trajectory(
                    L_c=L_c_t,
                    A_norm=A_norm_t,
                    H0=H0_t,
                    q_emb=q_t,
                    S_q=S_q_t,
                    t_eval=t_eval_t,
                    node_features=X_feat_t,
                )
            trajectory_np = trajectory_t.cpu().numpy()  # (steps, N, d)

        # 4. Compute Causal Energy Quadrature E_i = int_0^T [ ||h_i(t)|| + beta * <h_i(t), q> ] dt
        latent_norms = np.linalg.norm(trajectory_np, axis=-1)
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

    def _solve_rk4_cpu(
        self,
        A_csr: sp.csr_matrix,
        H0_np: np.ndarray,
        X_feat_np: np.ndarray,
        q_norm: np.ndarray,
        S_q_np: np.ndarray,
        seed_mask_np: np.ndarray,
        t_eval_np: np.ndarray,
    ) -> np.ndarray:
        """Fast SciPy-CSR conservative edge-gated RK4 integrator for CPU inference."""
        A_coo = A_csr.tocoo()
        N = H0_np.shape[0]
        q_t = torch.from_numpy(q_norm).unsqueeze(0)
        with torch.no_grad():
            if A_coo.nnz > 0:
                src_t = torch.from_numpy(A_coo.row.astype(np.int64))
                dst_t = torch.from_numpy(A_coo.col.astype(np.int64))
                X_t = torch.from_numpy(X_feat_np)
                base_w_t = torch.from_numpy(A_coo.data.astype(np.float32))
                gates_np = self._compute_edge_gates(src_t, dst_t, X_t, q_t, base_w=base_w_t).numpy().astype(np.float32)
                w_theta = A_coo.data.astype(np.float32) * gates_np
            else:
                w_theta = A_coo.data.astype(np.float32)

        A_theta_csr = sp.csr_matrix((w_theta, (A_coo.row, A_coo.col)), shape=(N, N), dtype=np.float32)
        d_in_theta = np.asarray(A_theta_csr.sum(axis=0)).flatten().astype(np.float32)
        L_theta_csr = (sp.diags(d_in_theta, format="csr") - A_theta_csr).tocsr()

        time_gate_fn = self._make_time_gate_fn(q_t)

        def _time_emb(tau_val: float, dim: int = 16) -> torch.Tensor:
            half_dim = dim // 2
            freqs = np.exp(np.arange(half_dim, dtype=np.float32) * -(math.log(10000.0) / (half_dim - 1)))
            args = tau_val * freqs
            return torch.from_numpy(np.concatenate([np.sin(args), np.cos(args)]).astype(np.float32)).unsqueeze(0)

        def rhs(tau_val: float, H: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                kappa_eff = float(self.kappa * time_gate_fn(_time_emb(tau_val)).item())
            return -kappa_eff * (L_theta_csr @ H) + self.alpha_source * (S_q_np - seed_mask_np * H)

        H = H0_np.copy()
        trajectory = [H.copy()]
        for i in range(len(t_eval_np) - 1):
            t = float(t_eval_np[i])
            dt = float(t_eval_np[i + 1] - t_eval_np[i])
            k1 = rhs(t, H)
            k2 = rhs(t + 0.5 * dt, H + 0.5 * dt * k1)
            k3 = rhs(t + 0.5 * dt, H + 0.5 * dt * k2)
            k4 = rhs(t + dt, H + dt * k3)
            H = H + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            trajectory.append(H.copy())

        return np.stack(trajectory, axis=0)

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
        node_features: Optional[torch.Tensor] = None,
    ) -> float:
        """Perform a single contrastive optimization step via backpropagation.

        Combines multi-positive InfoNCE with hard-negative pairwise ranking over
        trapezoidally integrated causal energy so edge gates suppress top distractors
        while maintaining 1^T L_theta = 0^T mass conservation.
        """
        self.train()
        optimizer.zero_grad()

        t_eval = torch.linspace(0.0, self.t_max, self.steps, device=H0.device)
        trajectory = self.forward_trajectory(
            L_c, A_norm, H0, q_emb, S_q, t_eval=t_eval, node_features=node_features
        )
        # Trapezoidal causal energy quadrature matching solve() identically
        norms = torch.norm(trajectory, dim=-1)  # (steps, N)
        q_norm = q_emb / torch.norm(q_emb, dim=-1, keepdim=True).clamp(min=1e-8)
        align = torch.einsum("tnd,bd->tn", trajectory, q_norm)
        inst_energy = norms + self.beta_query_align * F.relu(align)
        energy = torch.trapezoid(inst_energy, t_eval, dim=0)  # (N,)

        pos_e = energy[positive_indices]
        neg_e = energy[negative_indices]

        # Focus on hardest top-k distractors plus pairwise ranking & multi-positive InfoNCE
        hard_k = min(3, max(1, neg_e.numel()))
        hard_neg = torch.topk(neg_e, hard_k).values.mean() if neg_e.numel() > 0 else energy.new_tensor(0.0)
        hard_hinge = F.relu(margin - pos_e.mean() + hard_neg)
        pairwise_hinge = F.relu(margin - pos_e[:, None] + neg_e[None, :]).mean() if neg_e.numel() > 0 else energy.new_tensor(0.0)

        scale = energy.detach().mean().clamp(min=1e-4) * 0.5
        logits_pos = pos_e / scale
        logits_all = torch.cat([pos_e, neg_e], dim=0) / scale
        infonce_loss = -(torch.logsumexp(logits_pos, dim=0) - torch.logsumexp(logits_all, dim=0))

        rank_loss = 0.50 * infonce_loss + 0.30 * hard_hinge + 0.20 * pairwise_hinge

        # Smoothness regularization (Dirichlet energy along time)
        diff = trajectory[1:] - trajectory[:-1]
        smooth_loss = torch.mean(diff ** 2)

        total_loss = rank_loss + smoothness_reg * smooth_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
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
    device: str = "auto",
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
        device=device,
    )

    energy = solution.energy
    top_indices = np.argsort(energy)[::-1][:top_k]
    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return top_indices, latency_ms, energy, solution
