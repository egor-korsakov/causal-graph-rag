"""Comparative Benchmarking Suite for Causal Graph ODE vs GraphRAG and Cosine RAG.

This module implements the comparative evaluation framework comparing four paradigms:
1. Cosine RAG: Naive lexical/vector cosine similarity retrieval.
2. Louvain GraphRAG: Microsoft-style community-based retrieval using Louvain modularity.
3. Causal Graph ODE RAG: Continuous backward causal diffusion via Krylov subspaces.
4. Neural Graph ODE RAG: Continuous neuro-dynamics with GRAND++ source anchor and drift field.

Includes a synthetic benchmark generator modeling industrial cascades with semantic distractors,
measuring Latency, Root Cause Rank, Recall@K, and Causal Signal-to-Noise Ratio (SNR).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import trapezoid

from .laplacian import compute_directed_laplacian
from .ode_solver import solve_cauchy_ode
from .neural_ode import NeuralCausalODE, run_neural_ode_rag


@dataclass
class BenchmarkResult:
    """Stores benchmark metrics for a retrieval method."""

    method_name: str
    latency_ms: float
    root_cause_rank: Optional[int]
    top_k_indices: List[int]
    recall_at_k: float
    causal_density: float
    additional_metadata: Dict[str, Any]


def generate_synthetic_benchmark_graph(
    n_nodes: int = 1000,
    chain_length: int = 7,
    num_distractors: int = 100,
    p_random: float = 0.0035,
    d_emb: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a synthetic directed graph with a ground-truth causal chain and semantic distractors.

    Structure:
    1. Causal chain: C_0 -> C_1 -> ... -> C_{chain_length-1} with high weight (0.95).
       Node 0 is the root cause; Node chain_length-1 is the observed symptom.
    2. Background graph: Random directed Erdős-Rényi graph (G(N, p)) with weak edge weights.
    3. Embeddings:
       - Query vector targets the symptom (node chain_length-1).
       - Distractor nodes (nodes chain_length .. chain_length + num_distractors - 1) have
         artificially high cosine similarity to the query (semantic traps).
       - Root cause (node 0) has zero initial semantic correlation with the query.

    Parameters
    ----------
    n_nodes : int, default=1000
        Total number of nodes.
    chain_length : int, default=7
        Length of the true causal cascade.
    num_distractors : int, default=100
        Number of semantic distractors.
    p_random : float, default=0.0035
        Probability of random background directed edges.
    d_emb : int, default=32
        Dimension of latent embedding space.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    Dict[str, Any]
        Dictionary with graph, embeddings, query vector, and ground-truth metadata.
    """
    rng = np.random.default_rng(seed)

    # 1. Background random directed graph
    G = nx.gnp_random_graph(n_nodes, p=p_random, directed=True, seed=seed)

    # 2. Add ground truth causal chain
    causal_edges: List[Tuple[int, int]] = []
    for i in range(chain_length - 1):
        G.add_edge(i, i + 1, weight=0.95)
        causal_edges.append((i, i + 1))

    # Add random weights to background edges
    for u, v in G.edges():
        if (u, v) not in causal_edges:
            G[u][v]["weight"] = float(rng.uniform(0.1, 0.4))

    # 3. Construct synthetic embeddings
    node_embeddings = rng.normal(0, 0.1, (n_nodes, d_emb))

    # Query vector matches concept of symptom C_{chain_length - 1}
    query_emb = np.zeros(d_emb)
    query_emb[0:min(3, d_emb)] = [1.0, 0.8, 0.6][:min(3, d_emb)]
    query_emb /= np.linalg.norm(query_emb)

    # Symptom node is close to query
    symptom_idx = chain_length - 1
    node_embeddings[symptom_idx] = query_emb * 0.95 + rng.normal(0, 0.02, d_emb)

    # Root cause node (0) has NO lexical overlap with query
    node_embeddings[0] = rng.normal(0, 0.05, d_emb)

    # Distractor nodes: high cosine similarity to query
    for i in range(chain_length, min(chain_length + num_distractors, n_nodes)):
        node_embeddings[i] = query_emb * rng.uniform(0.70, 0.92) + rng.normal(0, 0.05, d_emb)

    # Normalize all node embeddings
    norms = np.linalg.norm(node_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    node_embeddings /= norms

    node_names = [
        f"C_{i} (Chain)" if i < chain_length
        else (f"D_{i} (Distractor)" if i < chain_length + num_distractors else f"Node_{i}")
        for i in range(n_nodes)
    ]

    return {
        "graph": G,
        "node_embeddings": node_embeddings,
        "query_embedding": query_emb,
        "node_names": node_names,
        "root_cause_idx": 0,
        "symptom_idx": symptom_idx,
        "chain_indices": list(range(chain_length)),
        "n_nodes": n_nodes,
        "num_distractors": num_distractors,
    }


def run_cosine_rag(
    node_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    top_k: int = 15,
) -> Tuple[np.ndarray, float]:
    """Execute Naive Cosine RAG retrieval.

    Parameters
    ----------
    node_embeddings : np.ndarray
        Array of normalized node vectors of shape (N, d).
    query_embedding : np.ndarray
        Normalized query vector of shape (d,).
    top_k : int, default=15
        Number of top nodes to retrieve.

    Returns
    -------
    top_indices : np.ndarray
        Retrieved node indices.
    latency_ms : float
        Retrieval latency in milliseconds.
    """
    t_start = time.perf_counter()
    scores = np.dot(node_embeddings, query_embedding)
    top_indices = np.argsort(scores)[::-1][:top_k]
    latency_ms = (time.perf_counter() - t_start) * 1000.0
    return top_indices, latency_ms


def run_louvain_graphrag(
    graph: nx.DiGraph,
    node_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    top_k: int = 15,
    top_communities: int = 2,
    seed: int = 42,
    node_to_id: Optional[Dict[Any, int]] = None,
) -> Tuple[List[int], float, Dict[str, Any]]:
    """Execute Microsoft-style Louvain Community GraphRAG retrieval.

    1. Undirected projection of the directed graph.
    2. Louvain community detection (Newman-Girvan modularity optimization).
    3. Community ranking by mean cosine similarity to query.
    4. Retrieval of nodes from top-ranked communities.

    Parameters
    ----------
    graph : nx.DiGraph
        Directed knowledge graph.
    node_embeddings : np.ndarray
        Node embedding matrix of shape (N, d).
    query_embedding : np.ndarray
        Query vector of shape (d,).
    top_k : int, default=15
        Total number of nodes to extract.
    top_communities : int, default=2
        Number of top communities to select.
    seed : int, default=42
        Random seed for Louvain algorithm.
    node_to_id : Dict[Any, int], optional
        Mapping from graph node identifier to embedding index.

    Returns
    -------
    selected_nodes : List[int]
        Retrieved node indices.
    latency_ms : float
        Retrieval latency in milliseconds.
    metadata : Dict[str, Any]
        Community sizes and statistics.
    """
    t_start = time.perf_counter()

    lookup = node_to_id if node_to_id is not None else {node: i for i, node in enumerate(graph.nodes())}

    # 1. Project onto undirected graph
    G_undirected = graph.to_undirected()

    # 2. Detect modularity communities
    communities = list(nx.community.louvain_communities(G_undirected, seed=seed))

    # 3. Score each community by salient entity relevance (avoiding cluster mean dilution)
    # In Microsoft GraphRAG, community summaries highlight salient entities rather than taking
    # an unweighted mean over dozens of background nodes.
    comm_scores = []
    for comm in communities:
        c_nodes = []
        c_indices = []
        for n in comm:
            idx = lookup.get(n) if n in lookup else (n if isinstance(n, int) else None)
            if idx is not None and 0 <= idx < len(node_embeddings):
                c_nodes.append(n)
                c_indices.append(idx)
        if c_indices:
            sims = np.dot(node_embeddings[c_indices], query_embedding)
            # Salience-based score: primary entity relevance to prevent background dilution
            salience_score = float(np.max(sims))
            comm_scores.append((salience_score, c_indices, c_nodes))

    comm_scores.sort(key=lambda x: x[0], reverse=True)

    # 4. Extract nodes from top communities using structural degree and semantic relevance
    extracted_nodes: List[int] = []
    for _, comm_members, comm_nodes in comm_scores[:top_communities]:
        subgraph = G_undirected.subgraph(comm_nodes)
        sub_sims = np.dot(node_embeddings[comm_members], query_embedding)
        degs = np.array([subgraph.degree(n) for n in comm_nodes], dtype=float)
        max_d = max(1.0, degs.max())
        # Hybrid ranking inside community: semantic relevance + community degree centrality
        node_scores = 0.6 * sub_sims + 0.4 * (degs / max_d)
        ranked_comm = [comm_members[i] for i in np.argsort(node_scores)[::-1]]
        extracted_nodes.extend(ranked_comm)

    # Limit to top_k nodes
    if len(extracted_nodes) > top_k:
        extracted_nodes = extracted_nodes[:top_k]

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return (
        extracted_nodes,
        latency_ms,
        {
            "num_communities": len(communities),
            "community_sizes": [len(c) for c in communities],
        },
    )


def run_local_graphrag(
    graph: nx.DiGraph,
    node_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    seed_indices: Optional[List[int]] = None,
    node_to_id: Optional[Dict[Any, int]] = None,
    top_k: int = 15,
    k_hops: int = 2,
    alpha_deg: float = 0.3,
) -> Tuple[List[int], float, Dict[str, Any]]:
    """Execute Microsoft-style Local Search GraphRAG retrieval.

    1. Identifies seed entities via cosine similarity with query (or uses seed_indices).
    2. Projects the directed knowledge graph onto an undirected graph (as in Microsoft GraphRAG).
    3. Traverses k-hop ego neighborhood around seed entities.
    4. Ranks candidate entities in the neighborhood by a hybrid score:
       score(v) = (1 - alpha_deg) * cos(query, v) + alpha_deg * (degree(v) / max_deg).
    5. Returns top-k nodes and latency.

    Notes
    -----
    Because Local GraphRAG expands along undirected edges, it CAN find 1-hop and 2-hop
    causal parents (yielding a realistic Recall ~30-45%), but simultaneously expands into
    effect children, siblings, and false neighbors, resulting in lower Precision and SNR
    compared to directed continuous Causal ODE diffusion.
    """
    t_start = time.perf_counter()
    lookup = node_to_id if node_to_id is not None else {node: i for i, node in enumerate(graph.nodes())}
    id_to_node = {i: node for node, i in lookup.items()}
    n_nodes = len(node_embeddings)

    # 1. Identify seed nodes if not provided
    if seed_indices is None or len(seed_indices) == 0:
        sims = np.dot(node_embeddings, query_embedding)
        seed_indices = list(np.argsort(sims)[::-1][:3])

    # 2. Project onto undirected graph
    G_undirected = graph.to_undirected()

    # 3. Expand k-hop neighborhood from seed entities
    candidate_indices: set[int] = set(seed_indices)
    current_front = set(seed_indices)

    for _ in range(k_hops):
        next_front: set[int] = set()
        for idx in current_front:
            node_key = id_to_node.get(idx)
            if node_key is not None and node_key in G_undirected:
                for neighbor in G_undirected.neighbors(node_key):
                    n_idx = lookup.get(neighbor)
                    if n_idx is not None and 0 <= n_idx < n_nodes:
                        if n_idx not in candidate_indices:
                            next_front.add(n_idx)
                            candidate_indices.add(n_idx)
        current_front = next_front

    candidate_list = list(candidate_indices)
    if not candidate_list:
        candidate_list = list(range(min(top_k, n_nodes)))

    # 4. Hybrid ranking in local neighborhood: semantic similarity + degree centrality
    sub_embs = node_embeddings[candidate_list]
    cos_sims = np.dot(sub_embs, query_embedding)

    degrees = []
    for idx in candidate_list:
        node_key = id_to_node.get(idx)
        deg = G_undirected.degree(node_key) if (node_key is not None and node_key in G_undirected) else 0
        degrees.append(float(deg))
    degrees_arr = np.array(degrees)
    max_d = float(np.max(degrees_arr)) if len(degrees_arr) > 0 and np.max(degrees_arr) > 0 else 1.0
    norm_deg = degrees_arr / max_d

    hybrid_scores = (1.0 - alpha_deg) * cos_sims + alpha_deg * norm_deg
    rank_order = np.argsort(hybrid_scores)[::-1]
    extracted_nodes = [candidate_list[i] for i in rank_order[:top_k]]

    latency_ms = (time.perf_counter() - t_start) * 1000.0
    return (
        extracted_nodes,
        latency_ms,
        {
            "num_candidates": len(candidate_list),
            "k_hops": k_hops,
            "seed_indices": seed_indices,
        },
    )


def run_causal_ode_rag(
    laplacian_sparse: sp.csr_matrix,
    x0: np.ndarray,
    kappa: float = 1.4,
    t_max: float = 4.0,
    steps: int = 50,
    top_k: int = 15,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Execute Causal Graph ODE RAG retrieval via Krylov subspace diffusion.

    Solves dx/dt = -kappa * L * x(t), integrates causal energy, and ranks nodes.

    Parameters
    ----------
    laplacian_sparse : sp.csr_matrix
        Sparse directed causal Laplacian L = D_in - A.
    x0 : np.ndarray
        Initial state vector activating symptom / query concept.
    kappa : float, default=1.4
        Conduction coefficient.
    t_max : float, default=4.0
        Maximum time horizon.
    steps : int, default=50
        Number of time grid steps.
    top_k : int, default=15
        Number of top nodes to retrieve.

    Returns
    -------
    top_indices : np.ndarray
        Retrieved node indices ranked by accumulated causal energy.
    latency_ms : float
        Retrieval latency in milliseconds.
    energy_scores : np.ndarray
        Full energy array for all nodes.
    """
    t_start = time.perf_counter()

    t_eval = np.linspace(0, t_max, steps)
    trajectory = spla.expm_multiply(
        -kappa * laplacian_sparse,
        x0,
        start=0.0,
        stop=t_max,
        num=steps,
        endpoint=True,
    )
    energy = trapezoid(trajectory, t_eval, axis=0)
    top_indices = np.argsort(energy)[::-1][:top_k]

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return top_indices, latency_ms, energy


def evaluate_retrieval_benchmarks(
    benchmark_data: Dict[str, Any],
    top_k: int = 15,
    kappa: float = 1.4,
    num_runs: int = 5,
    include_neural_ode: bool = True,
    neural_steps: int = 25,
    include_local_graphrag: bool = False,
    device: str = "auto",
) -> List[BenchmarkResult]:
    """Run comparative benchmark evaluating Cosine RAG, Louvain GraphRAG, Linear Causal ODE, and Neural Graph ODE.

    Parameters
    ----------
    benchmark_data : Dict[str, Any]
        Data produced by `generate_synthetic_benchmark_graph`.
    top_k : int, default=15
        Number of retrieved context nodes.
    kappa : float, default=1.4
        Diffusion coefficient for Causal ODE.
    num_runs : int, default=5
        Number of repetitions to average retrieval latency.
    include_neural_ode : bool, default=True
        Whether to include Neural Graph ODE in evaluation.
    neural_steps : int, default=25
        Number of time discretization steps for Neural ODE solver.
    include_local_graphrag : bool, default=False
        Whether to include Local GraphRAG (2-hop ego expansion) in evaluation.

    Returns
    -------
    List[BenchmarkResult]
        Comparative benchmark metrics for each method.
    """
    graph: nx.DiGraph = benchmark_data["graph"]
    node_embeddings: np.ndarray = benchmark_data["node_embeddings"]
    query_emb: np.ndarray = benchmark_data["query_embedding"]
    root_cause_idx: int = benchmark_data["root_cause_idx"]
    symptom_idx: int = benchmark_data["symptom_idx"]
    chain_indices: List[int] = benchmark_data["chain_indices"]
    chain_set = set(chain_indices)
    n_nodes: int = benchmark_data["n_nodes"]

    # Precompute sparse Laplacian
    L_sparse = compute_directed_laplacian(graph, sparse=True)
    x0 = np.zeros(n_nodes, dtype=np.float64)
    x0[symptom_idx] = 1.0

    # 1. Cosine RAG
    cos_latencies = []
    top_cos = np.array([])
    all_cos_scores = np.dot(node_embeddings, query_emb)
    rank_cos_root = int(np.where(np.argsort(all_cos_scores)[::-1] == root_cause_idx)[0][0]) + 1

    for _ in range(num_runs):
        top_cos, lat = run_cosine_rag(node_embeddings, query_emb, top_k=top_k)
        cos_latencies.append(lat)

    cos_recall = float(len([idx for idx in top_cos if idx in chain_set])) / len(chain_indices)
    cos_causal_density = float(len([idx for idx in top_cos if idx in chain_set])) / len(top_cos) * 100

    res_cos = BenchmarkResult(
        method_name="Cosine RAG (Naive)",
        latency_ms=float(np.mean(cos_latencies)),
        root_cause_rank=rank_cos_root,
        top_k_indices=[int(x) for x in top_cos],
        recall_at_k=cos_recall,
        causal_density=cos_causal_density,
        additional_metadata={"avg_similarity": float(np.mean(all_cos_scores[top_cos]))},
    )

    # 2. Louvain GraphRAG
    grag_latencies = []
    top_grag: List[int] = []
    grag_meta: Dict[str, Any] = {}

    for _ in range(num_runs):
        top_grag, lat, grag_meta = run_louvain_graphrag(
            graph, node_embeddings, query_emb, top_k=top_k
        )
        grag_latencies.append(lat)

    grag_recall = float(len([idx for idx in top_grag if idx in chain_set])) / len(chain_indices)
    grag_root_rank = (top_grag.index(root_cause_idx) + 1) if root_cause_idx in top_grag else None
    grag_causal_density = (
        float(len([idx for idx in top_grag if idx in chain_set])) / len(top_grag) * 100
        if top_grag else 0.0
    )

    res_grag = BenchmarkResult(
        method_name="Louvain GraphRAG",
        latency_ms=float(np.mean(grag_latencies)),
        root_cause_rank=grag_root_rank,
        top_k_indices=[int(x) for x in top_grag],
        recall_at_k=grag_recall,
        causal_density=grag_causal_density,
        additional_metadata=grag_meta,
    )

    # 2b. Local GraphRAG (2-hop Local Search)
    res_local = None
    if include_local_graphrag:
        local_latencies = []
        top_local: List[int] = []
        local_meta: Dict[str, Any] = {}
        for _ in range(num_runs):
            top_local, lat, local_meta = run_local_graphrag(
                graph, node_embeddings, query_emb, top_k=top_k, k_hops=2, alpha_deg=0.3
            )
            local_latencies.append(lat)

        local_recall = float(len([idx for idx in top_local if idx in chain_set])) / len(chain_indices)
        local_root_rank = (top_local.index(root_cause_idx) + 1) if root_cause_idx in top_local else None
        local_causal_density = (
            float(len([idx for idx in top_local if idx in chain_set])) / len(top_local) * 100
            if top_local else 0.0
        )
        res_local = BenchmarkResult(
            method_name="Local GraphRAG (2-hop)",
            latency_ms=float(np.mean(local_latencies)),
            root_cause_rank=local_root_rank,
            top_k_indices=[int(x) for x in top_local],
            recall_at_k=local_recall,
            causal_density=local_causal_density,
            additional_metadata=local_meta,
        )

    # 3. Causal Graph ODE RAG (Linear Krylov)
    ode_latencies = []
    top_ode = np.array([])
    all_energy = np.array([])

    for _ in range(num_runs):
        top_ode, lat, all_energy = run_causal_ode_rag(
            L_sparse, x0, kappa=kappa, top_k=top_k
        )
        ode_latencies.append(lat)

    rank_ode_root = int(np.where(np.argsort(all_energy)[::-1] == root_cause_idx)[0][0]) + 1
    ode_recall = float(len([idx for idx in top_ode if idx in chain_set])) / len(chain_indices)
    ode_causal_density = float(len([idx for idx in top_ode if idx in chain_set])) / len(top_ode) * 100

    res_ode = BenchmarkResult(
        method_name="Causal Graph ODE RAG",
        latency_ms=float(np.mean(ode_latencies)),
        root_cause_rank=rank_ode_root,
        top_k_indices=[int(x) for x in top_ode],
        recall_at_k=ode_recall,
        causal_density=ode_causal_density,
        additional_metadata={"kappa": kappa},
    )

    # 4. Neural Graph ODE RAG (Continuous Neuro-Dynamics with Source Anchor)
    if include_neural_ode:
        neural_latencies = []
        top_neural = np.array([])
        all_neural_energy = np.array([])
        d_emb = node_embeddings.shape[1]
        neural_model = NeuralCausalODE(
            d_model=d_emb,
            kappa=kappa,
            alpha_source=0.4,
            steps=neural_steps,
            t_max=4.0,
            integration_method="rk4",
        )
        for _ in range(num_runs):
            top_neural, lat, all_neural_energy, _ = run_neural_ode_rag(
                graph=graph,
                node_embeddings=node_embeddings,
                query_embedding=query_emb,
                top_k=top_k,
                kappa=kappa,
                steps=neural_steps,
                neural_model=neural_model,
                top_seeds=1,
                device=device,
            )
            neural_latencies.append(lat)

        rank_neural_root = int(np.where(np.argsort(all_neural_energy)[::-1] == root_cause_idx)[0][0]) + 1
        neural_recall = float(len([idx for idx in top_neural if idx in chain_set])) / len(chain_indices)
        neural_causal_density = float(len([idx for idx in top_neural if idx in chain_set])) / len(top_neural) * 100

        res_neural = BenchmarkResult(
            method_name="Neural Graph ODE RAG",
            latency_ms=float(np.mean(neural_latencies)),
            root_cause_rank=rank_neural_root,
            top_k_indices=[int(x) for x in top_neural],
            recall_at_k=neural_recall,
            causal_density=neural_causal_density,
            additional_metadata={"kappa": kappa, "alpha_source": 0.4},
        )
        out = [res_cos]
        if res_local is not None:
            out.append(res_local)
        out.extend([res_grag, res_ode, res_neural])
        return out

    out = [res_cos]
    if res_local is not None:
        out.append(res_local)
    out.extend([res_grag, res_ode])
    return out
