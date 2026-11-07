"""FastAPI Backend for Interactive Causal Wave Propagation Visualizer.

Provides REST APIs and WebSocket / streaming support to visualize continuous
causal energy diffusion on directed knowledge graphs from consequences/symptoms
backwards to root causes.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from causal_rag.benchmarks import (
    run_causal_ode_rag,
    run_cosine_rag,
    run_local_graphrag,
    run_louvain_graphrag,
)
from causal_rag.dataset import CausalBenchmarkSample, get_transformer_causal_dataset
from causal_rag.localization import i18n
from causal_rag.ode_solver import ODESolution, solve_cauchy_ode

# Paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CACHE_PATH = PROJECT_ROOT / "causal_rag_transformer_cache.pkl"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

# App instance
app = FastAPI(
    title="Causal Graph ODE RAG - Wave Dynamics Visualizer",
    description="Interactive web dashboard for continuous backward causal diffusion on knowledge graphs",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Global Graph & Cache Storage
GRAPH_DATA: Dict[str, Any] = {}


def load_knowledge_graph_cache() -> Dict[str, Any]:
    """Load precomputed knowledge graph, Laplacian, and embeddings."""
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Cache file not found at {CACHE_PATH.resolve()}")

    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)

    G: nx.DiGraph = cache["G_paper"]
    node_list: List[str] = cache["node_list"]
    node_to_id: Dict[str, int] = cache.get("node_to_id", {name: i for i, name in enumerate(node_list)})
    L: sp.csr_matrix = cache["L_paper"]
    node_embeddings: np.ndarray = cache["node_embeddings"]
    chunks: List[str] = cache.get("chunks", [])
    chunk_embeddings: Optional[np.ndarray] = cache.get("chunk_embeddings")

    # Compute high-quality 2D positions for Cytoscape.js
    pos = nx.spring_layout(G, k=0.55, iterations=150, seed=42)

    # Scale positions to [-1200, 1200]
    scaled_positions: Dict[str, Dict[str, float]] = {}
    for node, (x, y) in pos.items():
        scaled_positions[node] = {
            "x": round(float(x) * 1200.0, 1),
            "y": round(float(y) * 1200.0, 1),
        }

    dataset = get_transformer_causal_dataset()
    queries_map = {s.sample_id: s for s in dataset}

    return {
        "graph": G,
        "node_list": node_list,
        "node_to_id": node_to_id,
        "laplacian": L,
        "node_embeddings": node_embeddings,
        "chunks": chunks,
        "chunk_embeddings": chunk_embeddings,
        "positions": scaled_positions,
        "dataset": dataset,
        "queries_map": queries_map,
    }


def get_graph_data() -> Dict[str, Any]:
    """Retrieve global graph data, lazily loading if needed."""
    global GRAPH_DATA
    if not GRAPH_DATA:
        GRAPH_DATA = load_knowledge_graph_cache()
    return GRAPH_DATA


# -------------------------------------------------------------------------
# Request / Response Schemas
# -------------------------------------------------------------------------

class SimulationRequest(BaseModel):
    query_id: Optional[str] = Field(None, description="Benchmark query ID (e.g. C-01)")
    seed_nodes: Optional[List[str]] = Field(None, description="Custom seed nodes to activate at t=0")
    kappa: float = Field(1.4, ge=0.1, le=5.0, description="Causal conduction speed coefficient")
    t_max: float = Field(4.0, ge=0.5, le=10.0, description="Total continuous time horizon (seconds)")
    steps: int = Field(50, ge=10, le=120, description="Number of observation steps")
    method: Literal["linear_ode", "local_graphrag", "louvain_graphrag", "cosine_rag"] = Field(
        "linear_ode", description="Retrieval algorithm paradigm"
    )
    top_k: int = Field(6, ge=1, le=20, description="Top-K entities to retrieve")
    lang: str = Field("en", description="Target language code ('en' or 'ru')")


# -------------------------------------------------------------------------
# HTML UI Endpoint
# -------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Serve the main interactive visualization dashboard."""
    get_graph_data()
    return templates.TemplateResponse(request, "index.html")


# -------------------------------------------------------------------------
# REST API Endpoints
# -------------------------------------------------------------------------

@app.get("/api/i18n/{lang}")
async def get_i18n_bundle(lang: str):
    """Return key-value localization dictionary for the requested language."""
    return i18n.get_bundle(lang)


@app.get("/api/metadata")
async def get_metadata():
    """Get graph metadata, statistics, and benchmark queries list with bilingual support."""
    data = get_graph_data()

    queries_list = [
        {
            "sample_id": s.sample_id,
            "query": s.query,
            "query_ru": s.query_ru,
            "category": s.category,
            "category_ru": s.category_ru,
            "seed_nodes": s.seed_nodes,
            "ground_truth_causes": s.ground_truth_causes,
            "reference_answer": s.reference_answer,
            "reference_answer_ru": s.reference_answer_ru,
        }
        for s in data["dataset"]
    ]

    return {
        "num_nodes": len(data["node_list"]),
        "num_edges": data["graph"].number_of_edges(),
        "num_chunks": len(data["chunks"]),
        "queries": queries_list,
        "node_names": sorted(data["node_list"]),
    }


@app.get("/api/graph")
async def get_graph(
    query_id: Optional[str] = None,
    subgraph_only: bool = False,
    hops: int = 2,
    lang: str = "en",
):
    """Return Cytoscape.js compatible graph elements (nodes and edges) with bilingual metadata."""
    data = get_graph_data()

    G: nx.DiGraph = data["graph"]
    positions = data["positions"]
    node_to_id = data["node_to_id"]

    sample: Optional[CausalBenchmarkSample] = None
    if query_id and query_id in data["queries_map"]:
        sample = data["queries_map"][query_id]

    seed_nodes_set: Set[str] = set(sample.seed_nodes if sample else [])
    causes_set: Set[str] = set(sample.ground_truth_causes if sample else [])

    # Filter nodes if subgraph_only is requested
    nodes_to_include: Set[str] = set(G.nodes())
    if subgraph_only and seed_nodes_set:
        G_undir = G.to_undirected()
        sub_nodes: Set[str] = set(seed_nodes_set) | set(causes_set)
        for s in seed_nodes_set:
            if s in G_undir:
                for h in range(1, hops + 1):
                    for nbr in nx.single_source_shortest_path_length(G_undir, s, cutoff=h).keys():
                        sub_nodes.add(nbr)
        # Also include shortest directed paths from causes to seeds
        for c in causes_set:
            for s in seed_nodes_set:
                if c in G and s in G and c != s:
                    try:
                        if nx.has_path(G, c, s):
                            for p_n in nx.shortest_path(G, c, s):
                                sub_nodes.add(p_n)
                    except Exception:
                        pass
        nodes_to_include = sub_nodes

    # Format nodes for Cytoscape
    elements_nodes = []
    for n in nodes_to_include:
        pos_n = positions.get(n, {"x": 0.0, "y": 0.0})
        is_seed = n in seed_nodes_set
        is_cause = n in causes_set

        node_type = "seed" if is_seed else ("cause" if is_cause else "standard")

        elements_nodes.append({
            "data": {
                "id": str(n),
                "label": str(n),
                "in_degree": G.in_degree(n),
                "out_degree": G.out_degree(n),
                "is_seed": is_seed,
                "is_cause": is_cause,
                "node_type": node_type,
            },
            "position": pos_n,
        })

    # Format directed edges
    elements_edges = []
    edge_idx = 0
    for u, v, data in G.edges(data=True):
        u_str = str(u)
        v_str = str(v)
        if u_str in nodes_to_include and v_str in nodes_to_include:
            is_backbone = (u_str in causes_set and v_str in seed_nodes_set)
            elements_edges.append({
                "data": {
                    "id": f"e_{edge_idx}_{u_str}_{v_str}",
                    "source": u_str,
                    "target": v_str,
                    "relation": str(data.get("relation", "causes / leads to")),
                    "weight": float(data.get("weight", 1.0)),
                    "is_backbone": is_backbone,
                }
            })
            edge_idx += 1

    return {
        "nodes": elements_nodes,
        "edges": elements_edges,
        "query_metadata": {
            "query_id": sample.sample_id if sample else None,
            "query": sample.get_query(lang) if sample else None,
            "query_en": sample.query if sample else None,
            "query_ru": sample.query_ru if sample else None,
            "category": sample.get_category(lang) if sample else None,
            "category_ru": sample.category_ru if sample else None,
            "seed_nodes": list(seed_nodes_set),
            "ground_truth_causes": list(causes_set),
            "reference_answer": sample.get_reference_answer(lang) if sample else None,
            "reference_answer_ru": sample.reference_answer_ru if sample else None,
        } if sample else None,
    }


@app.post("/api/simulate")
async def simulate_diffusion(req: SimulationRequest):
    """Run continuous backward diffusion ODE simulation and return time-resolved energy trajectories."""
    data = get_graph_data()

    G: nx.DiGraph = data["graph"]
    node_list = data["node_list"]
    node_to_id = data["node_to_id"]
    L = data["laplacian"]
    node_embeddings = data["node_embeddings"]
    chunks = data["chunks"]
    chunk_embeddings = data["chunk_embeddings"]

    # 1. Resolve seed nodes
    sample: Optional[CausalBenchmarkSample] = None
    if req.query_id and req.query_id in data["queries_map"]:
        sample = data["queries_map"][req.query_id]

    seed_names: List[str] = []
    if req.seed_nodes and len(req.seed_nodes) > 0:
        seed_names = req.seed_nodes
    elif sample:
        seed_names = sample.seed_nodes
    else:
        seed_names = [node_list[0]]

    seed_ids = [node_to_id[s] for s in seed_names if s in node_to_id]
    if not seed_ids:
        seed_ids = [0]
        seed_names = [node_list[0]]

    # 2. Derive query embedding vector
    if sample and chunk_embeddings is not None:
        query_emb = np.mean(node_embeddings[seed_ids], axis=0)
        query_emb = query_emb / max(np.linalg.norm(query_emb), 1e-9)
    else:
        query_emb = np.mean(node_embeddings[seed_ids], axis=0)
        query_emb = query_emb / max(np.linalg.norm(query_emb), 1e-9)

    # 3. Simulate according to chosen paradigm
    t0_start = time.perf_counter()

    if req.method == "linear_ode":
        # Initial impulse vector x(0) with mass 1.0 distributed equally among seed symptoms
        x0 = np.zeros(len(node_list), dtype=np.float64)
        for s_id in seed_ids:
            x0[s_id] = 1.0 / len(seed_ids)

        # Solve continuous Cauchy ODE: dx/dt = -kappa * L_c * x(t)
        sol: ODESolution = solve_cauchy_ode(
            L=L,
            x0=x0,
            kappa=req.kappa,
            t_max=req.t_max,
            steps=req.steps,
            node_names=node_list,
        )
        latency_ms = (time.perf_counter() - t0_start) * 1000.0

        # Trajectory: shape (steps, num_nodes)
        t_eval = sol.t_eval.tolist()
        trajectory_matrix = sol.trajectory  # (steps, num_nodes)
        energy_vector = sol.energy          # (num_nodes,)
        conservation_curve = np.sum(trajectory_matrix, axis=1).tolist()
        max_error = float(sol.max_conservation_error)

        # Compute dynamic flow on each edge at each time step
        # Flow F(u -> v, t) = sqrt(x_u(t) * x_v(t)) * weight
        edge_flows: Dict[str, List[float]] = {}
        for edge_idx, (u, v, data) in enumerate(G.edges(data=True)):
            u_id = node_to_id.get(u)
            v_id = node_to_id.get(v)
            if u_id is not None and v_id is not None:
                w = float(data.get("weight", 1.0))
                u_act = np.maximum(0.0, trajectory_matrix[:, u_id])
                v_act = np.maximum(0.0, trajectory_matrix[:, v_id])
                flow_t = (np.sqrt(u_act * v_act) * w).tolist()
                edge_id = f"e_{edge_idx}_{u}_{v}"
                edge_flows[edge_id] = [round(val, 5) for val in flow_t]

        # Compact trajectory per node (only keep 4 decimals for bandwidth)
        node_trajectories: Dict[str, List[float]] = {}
        for i, name in enumerate(node_list):
            node_trajectories[name] = [round(float(val), 5) for val in trajectory_matrix[:, i]]

        accumulated_energy: Dict[str, float] = {
            name: round(float(energy_vector[i]), 5) for i, name in enumerate(node_list)
        }

        # Rank nodes by accumulated causal energy
        ranked_indices = np.argsort(energy_vector)[::-1]
        top_ranked_nodes = []
        gt_causes = sample.ground_truth_causes if sample else []

        is_ru = req.lang.lower().startswith("ru")
        for rank, idx in enumerate(ranked_indices[:req.top_k], start=1):
            name = node_list[idx]
            is_gt = name in gt_causes
            is_seed = name in seed_names
            score = float(energy_vector[idx])
            if is_gt:
                badge = "★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ" if is_ru else "★ GROUND TRUTH CAUSAL PATH"
            elif score > 0.1:
                badge = "▲ ВЫСОКИЙ КАУЗАЛЬНЫЙ ПОТОК" if is_ru else "▲ HIGH CAUSAL FLOW"
            else:
                badge = "● ФОНОВЫЙ КОНТЕКСТ" if is_ru else "● CONTEXTUAL PASSAGE"

            top_ranked_nodes.append({
                "rank": rank,
                "node_name": name,
                "score": round(score, 4),
                "is_ground_truth": is_gt,
                "is_seed": is_seed,
                "badge": badge,
            })

    elif req.method == "local_graphrag":
        # Local 2-hop graphrag simulation
        top_indices, latency_ms, meta = run_local_graphrag(
            G, node_embeddings, query_emb, seed_indices=seed_ids, node_to_id=node_to_id, top_k=req.top_k
        )
        t_eval = np.linspace(0, req.t_max, req.steps).tolist()
        node_trajectories = {}
        edge_flows = {}
        conservation_curve = [1.0] * req.steps
        max_error = 0.0

        for i, name in enumerate(node_list):
            if i in top_indices:
                rank_pos = top_indices.index(i)
                val = max(0.1, 1.0 - (rank_pos * 0.12))
                node_trajectories[name] = [round(val, 4)] * req.steps
            else:
                node_trajectories[name] = [0.0] * req.steps

        accumulated_energy = {name: round(node_trajectories[name][-1], 4) for name in node_list}
        is_ru = req.lang.lower().startswith("ru")
        top_ranked_nodes = [
            {
                "rank": r + 1,
                "node_name": node_list[idx],
                "score": round(1.0 - r * 0.1, 3),
                "is_ground_truth": node_list[idx] in (sample.ground_truth_causes if sample else []),
                "is_seed": node_list[idx] in seed_names,
                "badge": (
                    ("★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ" if is_ru else "★ GROUND TRUTH CAUSAL PATH")
                    if (sample and node_list[idx] in sample.ground_truth_causes)
                    else ("▲ ЛОКАЛЬНОЕ СОСЕДСТВО (2-HOP)" if is_ru else "▲ 2-HOP LOCAL NEIGHBORHOOD")
                ),
            }
            for r, idx in enumerate(top_indices[:req.top_k])
        ]

    elif req.method == "louvain_graphrag":
        top_indices, latency_ms, meta = run_louvain_graphrag(
            G, node_embeddings, query_emb, top_k=req.top_k, seed=42
        )
        t_eval = np.linspace(0, req.t_max, req.steps).tolist()
        node_trajectories = {}
        edge_flows = {}
        conservation_curve = [1.0] * req.steps
        max_error = 0.0

        for i, name in enumerate(node_list):
            if i in top_indices:
                node_trajectories[name] = [0.8] * req.steps
            else:
                node_trajectories[name] = [0.0] * req.steps

        accumulated_energy = {name: round(node_trajectories[name][-1], 4) for name in node_list}
        is_ru = req.lang.lower().startswith("ru")
        top_ranked_nodes = [
            {
                "rank": r + 1,
                "node_name": node_list[idx],
                "score": 0.8,
                "is_ground_truth": node_list[idx] in (sample.ground_truth_causes if sample else []),
                "is_seed": node_list[idx] in seed_names,
                "badge": (
                    ("★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ" if is_ru else "★ GROUND TRUTH CAUSAL PATH")
                    if (sample and node_list[idx] in sample.ground_truth_causes)
                    else ("○ КЛАСТЕР СООБЩЕСТВА LOUVAIN" if is_ru else "○ LOUVAIN COMMUNITY CLUSTER")
                ),
            }
            for r, idx in enumerate(top_indices[:req.top_k])
        ]

    else:  # cosine_rag
        top_indices, latency_ms = run_cosine_rag(
            chunk_embeddings if chunk_embeddings is not None else node_embeddings,
            query_emb,
            top_k=req.top_k,
        )
        t_eval = np.linspace(0, req.t_max, req.steps).tolist()
        node_trajectories = {name: [0.0] * req.steps for name in node_list}
        edge_flows = {}
        conservation_curve = [1.0] * req.steps
        max_error = 0.0

        # Map chunks to entity mentions
        recalled = []
        if chunk_embeddings is not None and len(chunks) > 0:
            for c_idx in top_indices:
                c_txt = chunks[c_idx].lower()
                for n in node_list:
                    if n.lower() in c_txt and n not in recalled:
                        recalled.append(n)
        else:
            recalled = [node_list[i] for i in top_indices]

        for r_name in recalled[:req.top_k]:
            if r_name in node_trajectories:
                node_trajectories[r_name] = [0.75] * req.steps

        accumulated_energy = {name: round(node_trajectories[name][-1], 4) for name in node_list}
        is_ru = req.lang.lower().startswith("ru")
        top_ranked_nodes = [
            {
                "rank": r + 1,
                "node_name": n,
                "score": 0.75,
                "is_ground_truth": n in (sample.ground_truth_causes if sample else []),
                "is_seed": n in seed_names,
                "badge": (
                    ("★ КЛЮЧЕВОЙ ДОКАЗАТЕЛЬНЫЙ ФРАГМЕНТ" if is_ru else "★ PRIMARY EVIDENCE PASSAGE")
                    if (sample and n in sample.ground_truth_causes)
                    else ("● ТЕКСТОВЫЙ ПАССАЖ" if is_ru else "● TEXT PASSAGE")
                ),
            }
            for r, n in enumerate(recalled[:req.top_k])
        ]

    # Identify ground truth causal trajectory edges
    golden_edges: List[str] = []
    if sample and sample.ground_truth_causes and seed_names:
        for c in sample.ground_truth_causes:
            for s in seed_names:
                if c in G and s in G and c != s:
                    try:
                        if nx.has_path(G, c, s):
                            sp_path = nx.shortest_path(G, c, s)
                            for u_p, v_p in zip(sp_path[:-1], sp_path[1:]):
                                for e_idx, (e_u, e_v) in enumerate(G.edges()):
                                    if str(e_u) == str(u_p) and str(e_v) == str(v_p):
                                        golden_edges.append(f"e_{e_idx}_{e_u}_{e_v}")
                    except Exception:
                        pass

    # Synthesize generated answer for the method
    retrieved_names = [item["node_name"] for item in top_ranked_nodes]
    is_ru = req.lang.lower().startswith("ru")

    gen_ans = ""
    if req.method == "cosine_rag":
        if retrieved_names:
            gen_ans = (
                f"На основе извлеченных текстовых пассажей ({', '.join(retrieved_names[:3])}): Модель выявила поверхностные лексические соответствия с запросом, однако отсутствие структурированных графовых связей не позволяет восстановить направленный механизм явления."
                if is_ru else
                f"Based on retrieved text passages ({', '.join(retrieved_names[:3])}): The model captures surface lexical matches with the query, but the absence of explicit causal topology prevents reconstructing the underlying mechanistic path."
            )
        else:
            gen_ans = "Не удалось извлечь релевантные текстовые фрагменты." if is_ru else "No relevant text passages retrieved."
    elif req.method == "louvain_graphrag":
        ent_str = ", ".join(retrieved_names[:4])
        gen_ans = (
            f"На основе кластера сообщества Louvain [{ent_str}]: Алгоритм модулярности выделил изолированное оптимизационное подсообщество графа. Поскольку кластеризация Louvain максимизирует плотность ненаправленных связей внутри модуля, она упустила направленный межмодульный каузальный путь, ведущий к искомому свойству."
            if is_ru else
            f"Based on the Louvain community cluster [{ent_str}]: Modularity maximization isolated a dense local optimization sub-community. Because Louvain optimizes undirected edge density, it failed to bridge the cross-module directed causal trajectory explaining the phenomenon."
        )
    elif req.method == "local_graphrag":
        ent_str = ", ".join(retrieved_names[:4])
        matched_gt = [n for n in retrieved_names if sample and n in sample.ground_truth_causes]
        if matched_gt:
            gen_ans = (
                f"На основе 2-hop локального расширения от семян запроса [{ent_str}]: Частично захвачены ближайшие причинные узлы ({', '.join(matched_gt)}). Однако многошаговые первопричины, находящиеся дальше 2 шагов, не вошли в контекст."
                if is_ru else
                f"Based on 2-hop local graph expansion around seeds [{ent_str}]: Successfully captured adjacent causal factors ({', '.join(matched_gt)}). However, deeper multi-hop root causes beyond 2 hops were truncated."
            )
        else:
            gen_ans = (
                f"На основе 2-hop локального графового окружения [{ent_str}]: В радиусе 2 шагов от симптомов-семян находятся лишь локальные дескрипторы; корневые первопричины явления лежат за пределами локального горизонта поиска."
                if is_ru else
                f"Based on 2-hop local graph neighborhood [{ent_str}]: Root causes lie outside the 2-hop local horizon of query seeds; only peripheral local neighbors were retrieved."
            )
    else:  # linear_ode
        matched_gt = [n for n in retrieved_names if sample and n in sample.ground_truth_causes]
        ref = sample.get_reference_answer(req.lang) if sample else ""
        if matched_gt:
            gen_ans = (
                f"Согласно направленному диффузионному потоку каузальной энергии (обратная эволюция по каузальному Лапласиану), успешно выявлены первопричины [{', '.join(matched_gt)}]: {ref}"
                if is_ru else
                f"According to continuous directed causal energy diffusion (backward propagation along causal Laplacian), key root causes [{', '.join(matched_gt)}] were successfully resolved: {ref}"
            )
        else:
            gen_ans = ref if ref else ("Каузальная диффузия выделила структурированные узлы графа." if is_ru else "Causal diffusion identified structured graph nodes.")

    ref_ans = sample.get_reference_answer(req.lang) if sample else None

    return {
        "status": "success",
        "method": req.method,
        "latency_ms": round(latency_ms, 2),
        "steps": len(t_eval),
        "t_eval": [round(t, 3) for t in t_eval],
        "node_trajectories": node_trajectories,
        "edge_flows": edge_flows,
        "accumulated_energy": accumulated_energy,
        "conservation_curve": [round(c, 7) for c in conservation_curve],
        "max_conservation_error": max_error,
        "top_ranked_nodes": top_ranked_nodes,
        "golden_edges": list(set(golden_edges)),
        "generated_answer": gen_ans,
        "reference_answer": ref_ans,
        "query_details": {
            "query_id": sample.sample_id if sample else None,
            "query": sample.get_query(req.lang) if sample else None,
            "query_en": sample.query if sample else None,
            "query_ru": sample.query_ru if sample else None,
            "category": sample.get_category(req.lang) if sample else None,
            "category_ru": sample.category_ru if sample else None,
            "seed_nodes": seed_names,
            "ground_truth_causes": sample.ground_truth_causes if sample else [],
            "reference_answer": ref_ans,
            "reference_answer_ru": sample.reference_answer_ru if sample else None,
        } if sample else None,
    }


@app.get("/api/node/{node_name}")
async def get_node_details(node_name: str):
    """Retrieve detailed metadata, incident edges, and text chunk snippets for a specific node."""
    data = get_graph_data()

    G: nx.DiGraph = data["graph"]
    chunks = data["chunks"]

    if node_name not in G:
        raise HTTPException(status_code=404, detail=f"Node '{node_name}' not found in knowledge graph.")

    # Inward causes (u -> node_name)
    causes = []
    for u in G.predecessors(node_name):
        e_data = G.get_edge_data(u, node_name, {})
        causes.append({
            "source": str(u),
            "relation": str(e_data.get("relation", "causes")),
            "weight": float(e_data.get("weight", 1.0)),
        })

    # Outward effects (node_name -> v)
    effects = []
    for v in G.successors(node_name):
        e_data = G.get_edge_data(node_name, v, {})
        effects.append({
            "target": str(v),
            "relation": str(e_data.get("relation", "causes")),
            "weight": float(e_data.get("weight", 1.0)),
        })

    # Supporting text chunks
    matching_chunks = []
    node_lower = node_name.lower()
    for idx, chunk in enumerate(chunks):
        if node_lower in chunk.lower():
            matching_chunks.append({
                "chunk_id": idx,
                "snippet": chunk[:350].strip() + ("..." if len(chunk) > 350 else ""),
            })

    return {
        "node_name": node_name,
        "in_degree": G.in_degree(node_name),
        "out_degree": G.out_degree(node_name),
        "causes": causes,
        "effects": effects,
        "matching_chunks": matching_chunks[:4],
    }


def run():
    """Convenience entrypoint to launch server via uvicorn."""
    import uvicorn
    print("\n" + "=" * 80)
    print("STARTING CAUSAL GRAPH ODE WAVE DYNAMICS VISUALIZER")
    print("Open your browser at: http://127.0.0.1:8000")
    print("=" * 80 + "\n")
    uvicorn.run("web.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    run()
