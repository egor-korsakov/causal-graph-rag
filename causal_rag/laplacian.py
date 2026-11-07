"""Directed Causal Laplacian and Spectral Graph Analysis.

This module formalizes the mathematical foundation of continuous causal diffusion
on directed knowledge graphs:
    L_causal = D_in - A
where A_ij represents causal influence from cause v_i to effect v_j,
and D_in is the in-degree diagonal matrix (column sums of A).

Key mathematical properties:
1. Column-sum zero: 1^T * L_causal = 0^T.
2. Infinitesimal generator: -kappa * L_causal generates a continuous-time Markovian
   or conservative flow on the graph.
3. Energy conservation: d/dt (sum_i x_i(t)) = 0.
4. Non-negative spectrum: all eigenvalues have Re(lambda) >= 0 (Gershgorin disc theorem),
   guaranteeing Lyapunov stability of the Cauchy problem.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import scipy.sparse as sp


def compute_directed_laplacian(
    adjacency_or_graph: Union[np.ndarray, sp.spmatrix, sp.sparray, nx.DiGraph],
    sparse: bool = False,
    nodelist: Optional[List[Any]] = None,
) -> Union[np.ndarray, sp.csr_matrix]:
    """Compute the directed reverse causal Laplacian: L = D_in - A.

    Parameters
    ----------
    adjacency_or_graph : Union[np.ndarray, sp.spmatrix, sp.sparray, nx.DiGraph]
        Directed graph (nx.DiGraph) or adjacency matrix A (dense or sparse).
        If A_ij > 0, an edge exists from i to j (i causes j).
    sparse : bool, default=False
        Whether to return a scipy.sparse.csr_matrix.
    nodelist : List[Any], optional
        Ordering of nodes if an nx.DiGraph is passed.

    Returns
    -------
    Union[np.ndarray, sp.csr_matrix]
        Directed causal Laplacian matrix L = D_in - A.

    Notes
    -----
    In backward root-cause tracing, activation flows from effect to cause:
        dx_i/dt = sum_{j} A_{ij} x_j - (sum_k A_{ki}) x_i
    In matrix form:
        dx/dt = -kappa * (D_in - A) * x = -kappa * L_causal * x
    """
    if isinstance(adjacency_or_graph, (nx.DiGraph, nx.Graph)):
        G = adjacency_or_graph
        nodes = nodelist if nodelist is not None else list(G.nodes())
        if sparse:
            A_sparse = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", format="csr")
            in_degrees = np.array(A_sparse.sum(axis=0)).flatten()
            D_in = sp.diags(in_degrees, format="csr")
            return D_in - A_sparse
        else:
            A_dense = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
            in_degrees = np.sum(A_dense, axis=0)
            D_in = np.diag(in_degrees)
            return D_in - A_dense

    # Handling scipy sparse matrices / arrays
    if sp.issparse(adjacency_or_graph):
        A_sp = adjacency_or_graph.tocsr()
        in_degrees = np.array(A_sp.sum(axis=0)).flatten()
        D_in = sp.diags(in_degrees, format="csr")
        L_sp = D_in - A_sp
        return L_sp if sparse else L_sp.toarray()

    # Handling dense numpy arrays
    A_dense = np.asarray(adjacency_or_graph, dtype=np.float64)
    in_degrees = np.sum(A_dense, axis=0)
    D_in = np.diag(in_degrees)
    L_dense = D_in - A_dense

    if sparse:
        return sp.csr_matrix(L_dense)
    return L_dense


def verify_conservation_property(
    L: Union[np.ndarray, sp.spmatrix, sp.sparray],
    tol: float = 1e-10,
) -> bool:
    """Verify that column sums of L are identically zero (1^T * L = 0^T).

    This algebraic property is necessary and sufficient to guarantee total mass/energy
    conservation: d/dt sum_i x_i(t) = 0 for any state vector x(t).

    Parameters
    ----------
    L : Union[np.ndarray, sp.spmatrix, sp.sparray]
        Directed causal Laplacian matrix.
    tol : float, default=1e-10
        Numerical tolerance for floating-point comparisons.

    Returns
    -------
    bool
        True if all column sums satisfy |sum_i L_ij| < tol.
    """
    if sp.issparse(L):
        col_sums = np.array(L.sum(axis=0)).flatten()
    else:
        col_sums = np.sum(L, axis=0)

    max_abs_col_sum = float(np.max(np.abs(col_sums)))
    return max_abs_col_sum < tol


def compute_spectrum(
    L: Union[np.ndarray, sp.spmatrix, sp.sparray],
    k: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and right eigenvectors of the Laplacian operator.

    Parameters
    ----------
    L : Union[np.ndarray, sp.spmatrix, sp.sparray]
        Laplacian matrix.
    k : int, optional
        If specified and L is sparse, computes k smallest eigenvalues using ARPACK.
        If None, computes the full dense spectrum.

    Returns
    -------
    eigenvalues : np.ndarray
        1D array of eigenvalues sorted in ascending order of their real parts.
    eigenvectors : np.ndarray
        2D array whose columns are the corresponding right eigenvectors.
    """
    if k is not None and sp.issparse(L) and k < L.shape[0] - 1:
        # ARPACK solver for largest or smallest magnitude
        import scipy.sparse.linalg as spla

        vals, vecs = spla.eigs(L, k=k, which="SM")
    else:
        dense_L = L.toarray() if sp.issparse(L) else np.asarray(L)
        vals, vecs = np.linalg.eig(dense_L)

    # Sort by real parts
    sort_idx = np.argsort(np.real(vals))
    sorted_vals = vals[sort_idx]
    sorted_vecs = vecs[:, sort_idx]

    return sorted_vals, sorted_vecs


def analyze_harmonic_modes(
    L: np.ndarray,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Perform harmonic spectral analysis on the causal diffusion operator.

    Decomposes L into independent harmonic modes:
        L = U * Lambda * U^{-1}
        c_k(t) = exp(-kappa * lambda_k * t) * c_k(0)

    Modes with small Re(lambda_k) (low-frequency modes) decay slowly and capture
    long-range persistent causal paths, whereas high Re(lambda_k) modes decay rapidly.

    Parameters
    ----------
    L : np.ndarray
        Dense Laplacian matrix.
    top_k : int, default=5
        Number of lowest-frequency modes to analyze.

    Returns
    -------
    Dict[str, Any]
        Spectral summary containing:
        - 'eigenvalues': sorted eigenvalues
        - 'spectral_gap': distance between lambda_0 and lambda_1
        - 'stable': boolean indicating if all Re(lambda) >= -1e-12
        - 'zero_modes': count of zero eigenvalues (connected components / root sinks)
    """
    vals, vecs = compute_spectrum(L)
    real_parts = np.real(vals)

    is_stable = bool(np.all(real_parts >= -1e-12))
    zero_modes = int(np.sum(np.abs(real_parts) < 1e-8))

    spectral_gap = float(real_parts[1] - real_parts[0]) if len(real_parts) > 1 else 0.0

    return {
        "eigenvalues": vals[:top_k],
        "spectral_gap": spectral_gap,
        "is_stable": is_stable,
        "zero_modes_count": zero_modes,
        "all_eigenvalues": vals,
        "eigenvectors": vecs,
    }


class CausalLaplacian:
    """Encapsulates directed causal Laplacian representations and spectral operations."""

    def __init__(
        self,
        graph_or_adj: Union[nx.DiGraph, np.ndarray, sp.spmatrix],
        nodelist: Optional[List[Any]] = None,
    ) -> None:
        """Initialize CausalLaplacian from a graph or adjacency matrix."""
        if isinstance(graph_or_adj, nx.DiGraph):
            self.graph = graph_or_adj
            self.nodes = nodelist if nodelist is not None else list(graph_or_adj.nodes())
            self.node_to_id = {node: i for i, node in enumerate(self.nodes)}
            self.num_nodes = len(self.nodes)
            self._dense_adj = nx.to_numpy_array(self.graph, nodelist=self.nodes, weight="weight")
            self._sparse_adj = nx.to_scipy_sparse_array(self.graph, nodelist=self.nodes, weight="weight", format="csr")
        else:
            self.graph = None
            self.num_nodes = graph_or_adj.shape[0]
            self.nodes = nodelist if nodelist is not None else [f"v{i}" for i in range(self.num_nodes)]
            self.node_to_id = {node: i for i, node in enumerate(self.nodes)}
            if sp.issparse(graph_or_adj):
                self._sparse_adj = graph_or_adj.tocsr()
                self._dense_adj = self._sparse_adj.toarray()
            else:
                self._dense_adj = np.asarray(graph_or_adj, dtype=np.float64)
                self._sparse_adj = sp.csr_matrix(self._dense_adj)

        self._dense_laplacian: Optional[np.ndarray] = None
        self._sparse_laplacian: Optional[sp.csr_matrix] = None

    @property
    def dense(self) -> np.ndarray:
        """Get dense directed Laplacian L = D_in - A."""
        if self._dense_laplacian is None:
            self._dense_laplacian = compute_directed_laplacian(self._dense_adj, sparse=False)
        return self._dense_laplacian

    @property
    def sparse(self) -> sp.csr_matrix:
        """Get sparse CSR directed Laplacian L = D_in - A."""
        if self._sparse_laplacian is None:
            self._sparse_laplacian = compute_directed_laplacian(self._sparse_adj, sparse=True)
        return self._sparse_laplacian

    def verify_conservation(self, tol: float = 1e-10) -> bool:
        """Check column-sum zero conservation law 1^T * L = 0^T."""
        return verify_conservation_property(self.dense, tol=tol)

    def spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute full eigenvalues and eigenvectors."""
        return compute_spectrum(self.dense)

    def analyze_spectrum(self, top_k: int = 5) -> Dict[str, Any]:
        """Analyze low-frequency harmonic diffusion modes."""
        return analyze_harmonic_modes(self.dense, top_k=top_k)
