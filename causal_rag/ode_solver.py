"""Continuous Causal Diffusion Solver via Cauchy Problem and Krylov Subspaces.

This module solves the linear Cauchy initial value problem on directed knowledge graphs:
    dx(t)/dt = -kappa * L_causal * x(t),  x(0) = x_0
where L_causal = D_in - A.

Numerical methods:
- Sparse action via Krylov subspace projection (scipy.sparse.linalg.expm_multiply)
  scaling in O(|E|) time per time step without instantiating the N x N matrix exponential.
- Dense exponential solver via scipy.linalg.expm for theoretical analysis.
- Integral causal energy calculation via trapezoidal quadrature:
    E_i = int_0^{T_max} x_i(t) dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import trapezoid
from scipy.special import softmax


@dataclass
class ODESolution:
    """Stores the trajectory and energy results of a causal ODE diffusion simulation."""

    t_eval: np.ndarray
    trajectory: np.ndarray  # Shape: (num_steps, num_nodes)
    energy: np.ndarray      # Shape: (num_nodes,)
    node_names: List[str]
    max_conservation_error: float
    kappa: float

    @property
    def num_steps(self) -> int:
        """Number of time integration steps."""
        return len(self.t_eval)

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        return self.trajectory.shape[1]

    def top_nodes(self, k: int = 10) -> List[Tuple[str, float, int]]:
        """Return the top-k nodes ranked by accumulated causal energy.

        Returns
        -------
        List[Tuple[str, float, int]]
            List of (node_name, causal_energy, node_idx) tuples.
        """
        sorted_indices = np.argsort(self.energy)[::-1][:k]
        return [
            (self.node_names[idx], float(self.energy[idx]), int(idx))
            for idx in sorted_indices
        ]


def compute_initial_impulse(
    query_embedding: np.ndarray,
    node_embeddings: np.ndarray,
    top_seeds: int = 3,
    temperature: float = 0.1,
    filter_fn: Optional[Callable[[int, float], bool]] = None,
) -> Tuple[np.ndarray, List[int]]:
    """Compute the initial state impulse vector x(0) from query-node similarities.

    Parameters
    ----------
    query_embedding : np.ndarray
        Normalized 1D query vector of shape (d,).
    node_embeddings : np.ndarray
        Normalized 2D array of node vectors of shape (N, d).
    top_seeds : int, default=3
        Number of highest-similarity nodes to activate as entry seeds.
    temperature : float, default=0.1
        Softmax temperature for distributing initial activation mass among seeds.
    filter_fn : Callable[[int, float], bool], optional
        Optional predicate (node_idx, similarity) -> bool to filter out unwanted seed candidates.

    Returns
    -------
    x0 : np.ndarray
        Normalized impulse vector of shape (N,) summing to 1.0.
    seed_indices : List[int]
        Indices of chosen seed nodes.
    """
    cosine_sim = np.dot(node_embeddings, query_embedding)
    ranked_indices = np.argsort(cosine_sim)[::-1]

    chosen_seeds: List[int] = []
    for idx in ranked_indices:
        sim = float(cosine_sim[idx])
        if filter_fn is None or filter_fn(int(idx), sim):
            chosen_seeds.append(int(idx))
        if len(chosen_seeds) == top_seeds:
            break

    if not chosen_seeds:
        chosen_seeds = [int(ranked_indices[0])]

    x0 = np.zeros(node_embeddings.shape[0], dtype=np.float64)
    seed_scores = cosine_sim[chosen_seeds]

    # Softmax distribution of activation mass
    weights = softmax(seed_scores / max(temperature, 1e-6))
    for seed_idx, weight in zip(chosen_seeds, weights):
        x0[seed_idx] = weight

    return x0, chosen_seeds


def solve_cauchy_ode(
    L: Union[np.ndarray, sp.spmatrix, sp.sparray],
    x0: np.ndarray,
    kappa: float = 1.2,
    t_max: float = 4.0,
    steps: int = 100,
    use_krylov: Optional[bool] = None,
    node_names: Optional[List[str]] = None,
) -> ODESolution:
    """Solve the Cauchy problem for continuous causal diffusion.

        dx/dt = -kappa * L * x(t),  x(0) = x0

    Parameters
    ----------
    L : Union[np.ndarray, sp.spmatrix, sp.sparray]
        Directed causal Laplacian matrix L = D_in - A.
    x0 : np.ndarray
        Initial activation vector of shape (N,).
    kappa : float, default=1.2
        Causal conduction (diffusion) coefficient.
    t_max : float, default=4.0
        Upper bound of continuous integration time.
    steps : int, default=100
        Number of discrete observation points in [0, t_max].
    use_krylov : bool, optional
        Whether to use Krylov subspace expm_multiply.
        Defaults to True for sparse matrices or N > 128, False otherwise.
    node_names : List[str], optional
        Names of graph nodes. Defaults to ['v0', 'v1', ...].

    Returns
    -------
    ODESolution
        Solution containing trajectory, causal energy, and conservation metrics.
    """
    N = x0.shape[0]
    names = node_names if node_names is not None else [f"v{i}" for i in range(N)]
    t_eval = np.linspace(0, t_max, steps)

    is_sparse = sp.issparse(L)
    if use_krylov is None:
        use_krylov = is_sparse or N > 128

    if use_krylov:
        L_sparse = L.tocsr() if is_sparse else sp.csr_matrix(L)
        operator = -kappa * L_sparse
        # Compute trajectory across time grid via Krylov projection method
        trajectory = spla.expm_multiply(
            operator,
            x0,
            start=0.0,
            stop=t_max,
            num=steps,
            endpoint=True,
        )
    else:
        L_dense = L.toarray() if is_sparse else np.asarray(L, dtype=np.float64)
        trajectory = np.zeros((steps, N), dtype=np.float64)
        for i, t in enumerate(t_eval):
            prop = la.expm(-kappa * L_dense * t)
            trajectory[i] = prop @ x0

    # Integral causal energy: int_0^T x_i(t) dt
    energy = trapezoid(trajectory, t_eval, axis=0)

    # Verification of total mass conservation: sum_i x_i(t) == sum_i x_i(0)
    initial_mass = float(np.sum(x0))
    step_masses = np.sum(trajectory, axis=1)
    conservation_errors = np.abs(step_masses - initial_mass)
    max_conservation_error = float(np.max(conservation_errors))

    return ODESolution(
        t_eval=t_eval,
        trajectory=trajectory,
        energy=energy,
        node_names=names,
        max_conservation_error=max_conservation_error,
        kappa=kappa,
    )


def compute_causal_energy(
    trajectory: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    """Compute the integrated causal energy for each node.

        E_i = int_0^{T_max} x_i(t) dt

    Parameters
    ----------
    trajectory : np.ndarray
        State trajectory of shape (num_steps, num_nodes).
    t_eval : np.ndarray
        Monotonically increasing time grid of shape (num_steps,).

    Returns
    -------
    np.ndarray
        Integrated energy scores of shape (num_nodes,).
    """
    return trapezoid(trajectory, t_eval, axis=0)


def extract_causal_subgraph_context(
    top_node_indices: Sequence[int],
    node_names: Sequence[str],
    graph_or_triples: Union[nx.DiGraph, Sequence[Any]],
    max_edges: int = 7,
    entity_map: Optional[Dict[str, str]] = None,
    seed_indices: Optional[Sequence[int]] = None,
) -> str:
    """Extract causal triples linking top-activated causal nodes into context strings for LLM prompting.

    Parameters
    ----------
    top_node_indices : Sequence[int]
        Indices of top nodes ranked by causal energy.
    node_names : Sequence[str]
        List of node labels.
    graph_or_triples : Union[nx.DiGraph, Sequence[Any]]
        Directed knowledge graph or raw triples list.
    max_edges : int, default=7
        Maximum number of causal edges to include in context.
    entity_map : Dict[str, str], optional
        Optional synonym normalization map.
    seed_indices : Sequence[int], optional
        Optional seed symptom node indices to include in context edges.

    Returns
    -------
    str
        Formatted context string of directed causal relations.
    """
    relevant_indices = set(top_node_indices)
    if seed_indices:
        relevant_indices.update(seed_indices)

    top_set = set([node_names[idx] for idx in relevant_indices if idx < len(node_names)])
    edges_found: List[str] = []
    map_lookup = entity_map or {}

    if isinstance(graph_or_triples, nx.DiGraph):
        G = graph_or_triples
        for u, v, data in G.edges(data=True):
            u_name = node_names[u] if isinstance(u, int) and 0 <= u < len(node_names) else str(u)
            v_name = node_names[v] if isinstance(v, int) and 0 <= v < len(node_names) else str(v)
            if (u in top_set or u_name in top_set) and (v in top_set or v_name in top_set):
                rel = data.get("relation", "causes / leads to")
                edge_str = f"- [{u_name}] --({rel})--> [{v_name}]"
                if edge_str not in edges_found:
                    edges_found.append(edge_str)
                if len(edges_found) >= max_edges:
                    break
    else:
        for t in graph_or_triples:
            if hasattr(t, "cause"):
                raw_c = getattr(t, "cause", "")
                raw_e = getattr(t, "effect", "")
                rel = getattr(t, "relation", "causes / leads to")
            elif isinstance(t, dict):
                raw_c = t.get("cause", "")
                raw_e = t.get("effect", "")
                rel = t.get("relation", "causes / leads to")
            else:
                continue

            clean_c = re.sub(r"[\.\,\;\'\"]", "", str(raw_c)).strip()
            clean_e = re.sub(r"[\.\,\;\'\"]", "", str(raw_e)).strip()
            src = map_lookup.get(clean_c, clean_c)
            dst = map_lookup.get(clean_e, clean_e)

            if src in top_set and dst in top_set and src != dst:
                edge_str = f"- [{src}] --({rel})--> [{dst}]"
                if edge_str not in edges_found:
                    edges_found.append(edge_str)
                if len(edges_found) >= max_edges:
                    break

    return "\n".join(edges_found)
