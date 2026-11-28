"""Multi-hop RAG & GPU Benchmark Runner on MuSiQue and HotpotQA (Distractor).

Evaluates all five retrieval paradigms implemented in ``causal_rag`` on
established public multi-hop benchmarks rather than only synthetic graphs:
  1. ``bdsaglam/musique`` (answerable validation 2-hop / 3-hop / 4-hop chains
     with 20 candidate paragraphs including adversarial hard distractors).
  2. ``hotpotqa/hotpot_qa`` (distractor validation split: bridge & comparison
     multi-hop questions across 10 candidate paragraphs).
  3. Pooled Multi-Document Knowledge Graph scaling test (~900-1,000 paragraphs)
     comparing CUDA GPU (e.g. RTX 3070) vs CPU inference latency and recall.

``NeuralCausalODE`` is trained purely on a disjoint slice of ``musique[train]``
via ``train_step`` on CUDA (when available), and evaluated zero-leakage on held-out
validation sets against Cosine RAG, Local GraphRAG, Louvain GraphRAG,
Linear Causal ODE, and untrained Neural Graph ODE.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import networkx as nx
import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer

from causal_rag.benchmarks import (
    run_causal_ode_rag,
    run_cosine_rag,
    run_local_graphrag,
    run_louvain_graphrag,
)
from causal_rag.laplacian import compute_directed_laplacian
from causal_rag.neural_ode import NeuralCausalODE, resolve_device, run_neural_ode_rag

_PROPER_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9'-]{2,}(?:\s+[A-Z][a-zA-Z0-9'-]{2,}){0,3})\b")
_STOP_ENTITIES = {
    "the", "this", "that", "these", "those", "there", "their", "after", "before",
    "during", "since", "while", "when", "where", "which", "whose", "whom", "what",
    "from", "into", "about", "between", "under", "over", "also", "some", "many",
    "most", "other", "such", "first", "second", "third", "later", "early", "however",
    "although", "because", "though", "until", "both", "each", "more", "several",
    "american", "british", "english", "french", "german", "italian", "spanish",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "united states", "new york",
}


def _clean_wiki_title(title: str) -> str:
    """Strip Wikipedia parenthetical disambiguation suffixes while keeping short titles safe."""
    cleaned = re.sub(r"\s*\([^)]{1,40}\)\s*$", "", title or "").strip()
    return cleaned if len(cleaned) >= 3 else (title or "").strip()


def _extract_entities(text: str) -> Set[str]:
    """Extract normalized proper-noun phrases from paragraph text without labels."""
    entities: Set[str] = set()
    for match in _PROPER_RE.findall(text or ""):
        norm = match.strip().lower()
        if len(norm) >= 4 and norm not in _STOP_ENTITIES:
            entities.add(norm)
    return entities


def build_paragraph_graph(
    titles: Sequence[str],
    texts: Sequence[str],
    embeddings: np.ndarray,
    enable_entity_overlap: bool = True,
) -> nx.DiGraph:
    """Construct an unsupervised directed knowledge graph over candidate paragraphs.

    Edge semantics (strictly without ground-truth label access):
      - Prerequisite title-mention edge ``j -> i`` (weight ~0.85..1.0): paragraph ``i``
        mentions entity/article title ``j`` inside its text. Under the backward causal
        Laplacian ``L_causal = D_in - A``, activation placed on query-matching node ``i``
        diffuses backward along ``j <- i`` to recover prerequisite context ``j``.
      - Weak reverse reference edge ``i -> j`` (weight ~0.25): captures inverse hop
        chains where the query lands on entity ``j`` rather than mentioning paragraph ``i``.
      - Optional rare shared proper-noun bridge edges (weight 0.15..0.35) when two
        paragraphs share non-trivial capitalized named entities.
    """
    n = len(texts)
    G = nx.DiGraph()
    for idx in range(n):
        G.add_node(idx, title=titles[idx])

    norm_embs = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    sim_matrix = norm_embs @ norm_embs.T

    cleaned_titles = [_clean_wiki_title(t) for t in titles]
    title_patterns: List[Optional[re.Pattern[str]]] = []
    for ct in cleaned_titles:
        if len(ct) < 3:
            title_patterns.append(None)
        elif len(ct) == 3 and ct.isupper():
            title_patterns.append(re.compile(r"\b" + re.escape(ct) + r"\b"))
        else:
            title_patterns.append(re.compile(r"\b" + re.escape(ct) + r"\b", re.IGNORECASE))

    for i in range(n):
        body_i = f"{titles[i]} {texts[i]}"
        for j in range(n):
            if i == j:
                continue
            pat_j = title_patterns[j]
            if pat_j is not None and pat_j.search(body_i):
                cos_ij = float(max(0.0, sim_matrix[i, j]))
                w_prereq = min(1.0, 0.85 + 0.15 * cos_ij)
                w_fwd = min(0.6, 0.25 + 0.15 * cos_ij)
                if G.has_edge(j, i):
                    G[j][i]["weight"] = max(G[j][i]["weight"], w_prereq)
                else:
                    G.add_edge(j, i, weight=w_prereq)
                if G.has_edge(i, j):
                    G[i][j]["weight"] = max(G[i][j]["weight"], w_fwd)
                else:
                    G.add_edge(i, j, weight=w_fwd)

    if enable_entity_overlap and n >= 2:
        para_ents = [_extract_entities(f"{titles[i]}. {texts[i]}") for i in range(n)]
        df: Dict[str, int] = defaultdict(int)
        for ent_set in para_ents:
            for ent in ent_set:
                df[ent] += 1
        max_df = max(3, int(0.20 * n))
        inv_index: Dict[str, List[int]] = defaultdict(list)
        for i, ent_set in enumerate(para_ents):
            for ent in ent_set:
                if 2 <= df[ent] <= max_df:
                    inv_index[ent].append(i)

        shared_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        for nodes in inv_index.values():
            if len(nodes) > 12:
                continue
            for a_idx in range(len(nodes)):
                for b_idx in range(a_idx + 1, len(nodes)):
                    u, v = nodes[a_idx], nodes[b_idx]
                    shared_counts[(u, v)] += 1

        for (u, v), cnt in shared_counts.items():
            cos_uv = float(max(0.0, sim_matrix[u, v]))
            if cnt >= 2 or cos_uv >= 0.35:
                w_ent = min(0.45, 0.15 * cnt + 0.15 * cos_uv)
                for src, dst in ((u, v), (v, u)):
                    if G.has_edge(src, dst):
                        G[src][dst]["weight"] = max(G[src][dst]["weight"], w_ent)
                    else:
                        G.add_edge(src, dst, weight=w_ent)

    # Bound maximum in-degree (<= 2.0) to satisfy Gershgorin RK4 stability while preserving 1^T L = 0^T
    max_in_cap = 2.0
    for dst in range(n):
        in_edges = list(G.in_edges(dst, data=True))
        in_sum = sum(float(d.get("weight", 1.0)) for _, _, d in in_edges)
        if in_sum > max_in_cap:
            scale = max_in_cap / in_sum
            for src, _, d in in_edges:
                G[src][dst]["weight"] = float(d.get("weight", 1.0)) * scale

    return G


def build_initial_impulse(
    node_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    top_seeds: int = 2,
    mode: str = "prop",
) -> Tuple[np.ndarray, List[int]]:
    """Construct L1-normalized seed impulse over top cosine-similar nodes."""
    n = node_embeddings.shape[0]
    norm_n = node_embeddings / (np.linalg.norm(node_embeddings, axis=1, keepdims=True) + 1e-8)
    norm_q = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
    sims = norm_n @ norm_q
    k = min(top_seeds, n)
    top_idx = np.argsort(sims)[::-1][:k].tolist()
    x0 = np.zeros(n, dtype=np.float64)
    if mode == "softmax":
        logits = sims[top_idx] / 0.1
        logits = logits - np.max(logits)
        weights = np.exp(logits)
        x0[top_idx] = weights / max(float(weights.sum()), 1e-8)
    else:
        weights = np.maximum(sims[top_idx], 0.0) + 1e-6
        x0[top_idx] = weights / weights.sum()
    return x0, top_idx


def _prepare_musique_examples(split: str, limit: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Load stratified answerable MuSiQue examples (balanced across 2hop/3hop/4hop)."""
    ds = load_dataset("bdsaglam/musique", split=split)
    buckets: Dict[str, List[Dict[str, Any]]] = {"2hop": [], "3hop": [], "4hop": []}
    for ex in ds:
        if not ex.get("answerable", False):
            continue
        raw_hop = str(ex["id"]).split("__")[0]
        if raw_hop.startswith("2hop"):
            buckets["2hop"].append(ex)
        elif raw_hop.startswith("3hop"):
            buckets["3hop"].append(ex)
        elif raw_hop.startswith("4hop"):
            buckets["4hop"].append(ex)

    rng = np.random.default_rng(seed)
    for key in buckets:
        perm = rng.permutation(len(buckets[key]))
        buckets[key] = [buckets[key][int(idx)] for idx in perm]

    quotas = {"2hop": limit // 2, "3hop": limit // 3, "4hop": limit - (limit // 2) - (limit // 3)}
    selected: List[Dict[str, Any]] = []
    for key, quota in quotas.items():
        selected.extend(buckets[key][:quota])
    return selected


def _prepare_hotpot_examples(limit: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Load balanced bridge + comparison HotpotQA distractor validation examples."""
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    bridge: List[Dict[str, Any]] = []
    comp: List[Dict[str, Any]] = []
    for ex in ds:
        if ex.get("type") == "comparison":
            comp.append(ex)
        else:
            bridge.append(ex)

    rng = np.random.default_rng(seed)
    b_perm = rng.permutation(len(bridge))
    c_perm = rng.permutation(len(comp))
    n_comp = min(limit // 3, len(comp))
    n_bridge = min(limit - n_comp, len(bridge))
    return [bridge[int(i)] for i in b_perm[:n_bridge]] + [comp[int(i)] for i in c_perm[:n_comp]]


def _encode_problem_set(
    problems: List[Dict[str, Any]],
    embedder: SentenceTransformer,
    device: str,
) -> None:
    """Batch-encode all questions and paragraphs for a list of problem dicts on GPU/CPU."""
    all_texts: List[str] = []
    q_spans: List[int] = []
    p_spans: List[Tuple[int, int]] = []
    for prob in problems:
        q_spans.append(len(all_texts))
        all_texts.append(prob["question"])
        start = len(all_texts)
        for title, text in zip(prob["titles"], prob["texts"]):
            all_texts.append(f"{title}: {text}")
        p_spans.append((start, len(all_texts)))

    t0 = time.perf_counter()
    embs = embedder.encode(
        all_texts,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        device=device,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  Encoded {len(all_texts)} texts on '{device}' in {elapsed_ms:.1f} ms")
    embs_np = np.asarray(embs, dtype=np.float32)

    for prob, q_i, (p_s, p_e) in zip(problems, q_spans, p_spans):
        prob["q_emb"] = embs_np[q_i]
        prob["p_embs"] = embs_np[p_s:p_e]
        prob["graph"] = build_paragraph_graph(prob["titles"], prob["texts"], prob["p_embs"])


def _to_musique_problems(raw_examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    problems = []
    for ex in raw_examples:
        paras = ex["paragraphs"]
        titles = [p["title"] for p in paras]
        texts = [p["paragraph_text"] for p in paras]
        gold = {idx for idx, p in enumerate(paras) if p.get("is_supporting")}
        hop_tag = str(ex["id"]).split("__")[0][:4]  # 2hop / 3hop / 4hop
        if not gold:
            continue
        problems.append({
            "id": ex["id"],
            "category": hop_tag,
            "question": ex["question"],
            "answer": ex.get("answer", ""),
            "answer_aliases": ex.get("answer_aliases") or [],
            "titles": titles,
            "texts": texts,
            "gold": gold,
        })
    return problems


def _to_hotpot_problems(raw_examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    problems = []
    for ex in raw_examples:
        titles = ex["context"]["title"]
        texts = [" ".join(sents) for sents in ex["context"]["sentences"]]
        gold_titles = set(ex["supporting_facts"]["title"])
        gold = {idx for idx, t in enumerate(titles) if t in gold_titles}
        if not gold:
            continue
        problems.append({
            "id": ex["id"],
            "category": ex.get("type", "bridge"),
            "question": ex["question"],
            "titles": titles,
            "texts": texts,
            "gold": gold,
        })
    return problems


def train_neural_ode_on_musique(
    train_problems: List[Dict[str, Any]],
    d_model: int,
    device: str,
    epochs: int = 8,
    lr: float = 2e-3,
) -> Tuple[NeuralCausalODE, float]:
    """Train conservative edge-gated NeuralCausalODE on disjoint MuSiQue training graphs."""
    model = NeuralCausalODE(
        d_model=d_model,
        kappa=1.4,
        alpha_source=0.15,
        hidden_dim=32,
        integration_method="rk4",
        t_max=3.5,
        steps=25,
        beta_query_align=1.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    cached_tensors = []
    dev = torch.device(device)
    for prob in train_problems:
        n = len(prob["titles"])
        G = prob["graph"]
        A_dense = nx.to_numpy_array(G, nodelist=range(n), dtype=np.float32)
        d_in = np.sum(A_dense, axis=0)
        L_dense = np.diag(d_in) - A_dense
        d_in_safe = np.where(d_in > 0, d_in, 1.0)
        A_norm_dense = A_dense / d_in_safe[None, :]

        # Confidence-weighted seed impulse matching NeuralCausalODE.solve()
        p_embs = prob["p_embs"]
        q_emb = prob["q_emb"]
        norm_p = p_embs / np.maximum(np.linalg.norm(p_embs, axis=1, keepdims=True), 1e-8)
        sims = norm_p @ (q_emb / max(np.linalg.norm(q_emb), 1e-8))
        seed_idx = np.argsort(sims)[::-1][: min(2, n)].tolist()
        s_logits = sims[seed_idx] / 0.1
        s_logits -= np.max(s_logits)
        s_w = np.exp(s_logits) / np.maximum(np.sum(np.exp(s_logits)), 1e-8)
        s_vector = np.zeros((n, 1), dtype=np.float32)
        for pos_k, s_i in enumerate(seed_idx):
            s_vector[s_i] = float(s_w[pos_k])

        X_feat_t = torch.tensor(p_embs, dtype=torch.float32, device=dev)
        H0_t = torch.tensor(s_vector * p_embs, dtype=torch.float32, device=dev)
        q_t = torch.tensor(q_emb, dtype=torch.float32, device=dev).unsqueeze(0)
        S_q_t = torch.tensor(s_vector * q_emb[None, :], dtype=torch.float32, device=dev)

        pos = sorted(prob["gold"])
        neg = [idx for idx in range(n) if idx not in prob["gold"]]
        if not pos or not neg:
            continue

        cached_tensors.append((
            torch.tensor(L_dense, dtype=torch.float32, device=dev),
            torch.tensor(A_norm_dense, dtype=torch.float32, device=dev),
            H0_t,
            q_t,
            S_q_t,
            X_feat_t,
            pos,
            neg,
        ))

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        losses: List[float] = []
        for L_c, A_norm, H0, q_t, S_q, X_feat, pos, neg in cached_tensors:
            loss = model.train_step(
                L_c=L_c,
                A_norm=A_norm,
                H0=H0,
                q_emb=q_t,
                S_q=S_q,
                positive_indices=pos,
                negative_indices=neg,
                optimizer=optimizer,
                margin=0.50,
                smoothness_reg=0.005,
                node_features=X_feat,
            )
            losses.append(loss)
        if ep == 1 or ep == epochs or ep % 2 == 0:
            print(f"    Epoch {ep:02d}/{epochs:02d} | mean loss = {np.mean(losses):.4f} | device = {device}")
    if device == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.eval()
    return model, train_sec


def _compute_ir_metrics(pred: Sequence[int], gold: Set[int], top_k: int) -> Dict[str, float]:
    ranked = [int(x) for x in pred[:top_k]]
    hits = len(set(ranked) & gold)
    recall = (hits / len(gold)) * 100.0
    precision = (hits / max(1, top_k)) * 100.0
    full_support = 100.0 if gold.issubset(set(ranked)) else 0.0
    mrr = 0.0
    for rank, idx in enumerate(ranked, start=1):
        if idx in gold:
            mrr = 1.0 / rank
            break
    return {
        "recall": recall,
        "precision": precision,
        "full_support": full_support,
        "mrr": mrr,
    }


def _normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_answer(pred).split()
    g_toks = _normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common: Dict[str, int] = defaultdict(int)
    for t in g_toks:
        common[t] += 1
    overlap = 0
    for t in p_toks:
        if common[t] > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _score_qa_answer(pred: str, gold_answers: Sequence[str]) -> Dict[str, float]:
    norm_p = _normalize_answer(pred)
    best_em, best_f1, best_cont = 0.0, 0.0, 0.0
    for g in gold_answers:
        norm_g = _normalize_answer(g)
        if not norm_g:
            continue
        best_em = max(best_em, float(norm_p == norm_g))
        best_f1 = max(best_f1, _token_f1(pred, g))
        best_cont = max(best_cont, float(norm_g in norm_p))
    return {"em": best_em * 100.0, "f1": best_f1 * 100.0, "contains": best_cont * 100.0}


def evaluate_problem_set(
    name: str,
    problems: List[Dict[str, Any]],
    top_k: int,
    trained_neural: NeuralCausalODE,
    untrained_neural: NeuralCausalODE,
    device: str,
    save_topk_for_llm: bool = False,
) -> Dict[str, Any]:
    """Run all 7 retrieval evaluators (including ceteris paribus ablation) over a benchmark set."""
    methods = [
        "Cosine RAG",
        "Local GraphRAG (2-hop)",
        "Louvain GraphRAG",
        "Linear Causal ODE (Prop)",
        "Linear Causal ODE (Softmax)",
        "Neural Graph ODE (Untrained)",
        "Neural Graph ODE (Trained GPU)",
    ]
    per_method: Dict[str, Dict[str, List[float]]] = {
        m: {"recall": [], "precision": [], "full_support": [], "mrr": [], "latency_ms": []}
        for m in methods
    }
    by_category: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    topk_predictions: Dict[str, List[List[int]]] = {m: [] for m in methods}

    # Pre-warm CUDA once to remove cold-start bias from latency statistics
    if problems and device == "cuda":
        p0 = problems[0]
        _, seed0 = build_initial_impulse(p0["p_embs"], p0["q_emb"], top_seeds=2, mode="softmax")
        _ = trained_neural.solve(p0["graph"], p0["p_embs"], p0["q_emb"], seed_indices=seed0, device=device)
        torch.cuda.synchronize()

    for prob in problems:
        G = prob["graph"]
        embs = prob["p_embs"]
        q_emb = prob["q_emb"]
        gold = prob["gold"]
        cat = prob["category"]
        n = len(prob["titles"])
        node_to_id = {idx: idx for idx in range(n)}
        x0_prop, seed_idx = build_initial_impulse(embs, q_emb, top_seeds=2, mode="prop")
        x0_soft, _ = build_initial_impulse(embs, q_emb, top_seeds=2, mode="softmax")
        L_sparse = compute_directed_laplacian(G, sparse=True, nodelist=list(range(n)))

        idx_cos, lat_cos = run_cosine_rag(embs, q_emb, top_k=top_k)
        idx_loc, lat_loc, _ = run_local_graphrag(G, embs, q_emb, seed_indices=seed_idx, node_to_id=node_to_id, top_k=top_k, k_hops=2)
        idx_lou, lat_lou, _ = run_louvain_graphrag(G, embs, q_emb, node_to_id=node_to_id, top_k=top_k)
        idx_lin_p, lat_lin_p, _ = run_causal_ode_rag(L_sparse, x0_prop, kappa=1.4, t_max=4.0, steps=50, top_k=top_k)
        idx_lin_s, lat_lin_s, _ = run_causal_ode_rag(L_sparse, x0_soft, kappa=1.4, t_max=3.5, steps=50, top_k=top_k)
        idx_nu, lat_nu, _, _ = run_neural_ode_rag(
            G, embs, q_emb, node_names=None, top_k=top_k, top_seeds=2, seed_indices=None,
            steps=untrained_neural.steps, neural_model=untrained_neural, device=device,
        )
        idx_nt, lat_nt, _, _ = run_neural_ode_rag(
            G, embs, q_emb, node_names=None, top_k=top_k, top_seeds=2, seed_indices=None,
            steps=trained_neural.steps, neural_model=trained_neural, device=device,
        )

        runs = [
            ("Cosine RAG", idx_cos, lat_cos),
            ("Local GraphRAG (2-hop)", idx_loc, lat_loc),
            ("Louvain GraphRAG", idx_lou, lat_lou),
            ("Linear Causal ODE (Prop)", idx_lin_p, lat_lin_p),
            ("Linear Causal ODE (Softmax)", idx_lin_s, lat_lin_s),
            ("Neural Graph ODE (Untrained)", idx_nu, lat_nu),
            ("Neural Graph ODE (Trained GPU)", idx_nt, lat_nt),
        ]
        for m_name, pred, lat in runs:
            if save_topk_for_llm:
                topk_predictions[m_name].append([int(x) for x in pred[:top_k]])
            stats = _compute_ir_metrics(pred, gold, top_k=top_k)
            for k_stat, val in stats.items():
                per_method[m_name][k_stat].append(val)
            per_method[m_name]["latency_ms"].append(float(lat))
            by_category[cat][f"{m_name}::recall"].append(stats["recall"])
            by_category[cat][f"{m_name}::full"].append(stats["full_support"])

    summary: Dict[str, Any] = {
        "dataset": name,
        "num_questions": len(problems),
        "top_k": top_k,
        "methods": {},
        "categories": {},
        "wilcoxon": {},
    }
    print(f"\n=== {name} (N={len(problems)} questions, Top-{top_k}, device={device}) ===")
    print(f"{'Method':<30} | {'Recall@K':>11} | {'Prec@K':>10} | {'FullSupp@K':>10} | {'MRR':>11} | {'Latency ms':>11}")
    print("-" * 98)
    for m in methods:
        d = per_method[m]
        rec_m, rec_s = float(np.mean(d["recall"])), float(np.std(d["recall"]))
        pre_m, pre_s = float(np.mean(d["precision"])), float(np.std(d["precision"]))
        ful_m = float(np.mean(d["full_support"]))
        mrr_m, mrr_s = float(np.mean(d["mrr"])), float(np.std(d["mrr"]))
        lat_m, lat_s = float(np.mean(d["latency_ms"])), float(np.std(d["latency_ms"]))
        summary["methods"][m] = {
            "recall_mean": rec_m, "recall_std": rec_s,
            "precision_mean": pre_m, "precision_std": pre_s,
            "full_support_pct": ful_m,
            "mrr_mean": mrr_m, "mrr_std": mrr_s,
            "latency_ms_mean": lat_m, "latency_ms_std": lat_s,
        }
        print(
            f"{m:<30} | {rec_m:5.1f}+-{rec_s:4.1f} | {pre_m:4.1f}+-{pre_s:4.1f} | "
            f"{ful_m:9.1f}% | {mrr_m:.3f}+-{mrr_s:.3f} | {lat_m:5.2f}+-{lat_s:4.2f}"
        )

    for m in ("Linear Causal ODE (Softmax)", "Neural Graph ODE (Untrained)", "Neural Graph ODE (Trained GPU)"):
        try:
            _, p_rec = wilcoxon(per_method[m]["recall"], per_method["Cosine RAG"]["recall"])
            _, p_mrr = wilcoxon(per_method[m]["mrr"], per_method["Cosine RAG"]["mrr"])
            summary["wilcoxon"][f"{m}_vs_Cosine"] = {"p_recall": float(p_rec), "p_mrr": float(p_mrr)}
            print(f"  Wilcoxon {m} vs Cosine -> p(Recall)={p_rec:.2e}, p(MRR)={p_mrr:.2e}")
        except Exception:
            pass

    for cat in sorted(by_category):
        summary["categories"][cat] = {}
        line_parts = []
        for m in ("Cosine RAG", "Local GraphRAG (2-hop)", "Linear Causal ODE (Softmax)", "Neural Graph ODE (Trained GPU)"):
            vals = by_category[cat][f"{m}::recall"]
            fulls = by_category[cat][f"{m}::full"]
            summary["categories"][cat][m] = {
                "n": len(vals),
                "recall_mean": float(np.mean(vals)),
                "full_support_pct": float(np.mean(fulls)),
            }
            short = m.replace(" (Softmax)", " ODE").replace(" (2-hop)", "").replace(" Graph ODE (Trained GPU)", " Neural")
            line_parts.append(f"{short}: {np.mean(vals):.1f}% rec ({np.mean(fulls):.1f}% full)")
        print(f"  [{cat}, n={len(vals)}] " + " | ".join(line_parts))

    if save_topk_for_llm:
        summary["_topk_predictions"] = topk_predictions
    return summary


def run_pooled_corpus_gpu_benchmark(
    problems: List[Dict[str, Any]],
    embedder: SentenceTransformer,
    trained_neural: NeuralCausalODE,
    untrained_neural: NeuralCausalODE,
    top_k: int = 8,
    eval_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Pool multiple questions into one large multi-document knowledge graph with fair ceteris paribus ablation."""
    corpus_texts: List[str] = []
    corpus_titles: List[str] = []
    key_to_idx: Dict[Tuple[str, str], int] = {}
    mapped_questions: List[Dict[str, Any]] = []

    for prob in problems:
        gold_global: Set[int] = set()
        for local_i, (title, text) in enumerate(zip(prob["titles"], prob["texts"])):
            k = (title, text)
            if k not in key_to_idx:
                key_to_idx[k] = len(corpus_texts)
                corpus_titles.append(title)
                corpus_texts.append(text)
            if local_i in prob["gold"]:
                gold_global.add(key_to_idx[k])
        mapped_questions.append({
            "question": prob["question"],
            "q_emb": prob["q_emb"],
            "gold": gold_global,
        })

    n_nodes = len(corpus_texts)
    dev_emb = resolve_device("auto")
    combined_inputs = [f"{t}: {x}" for t, x in zip(corpus_titles, corpus_texts)]
    corpus_embs = np.asarray(
        embedder.encode(combined_inputs, batch_size=128, normalize_embeddings=True, show_progress_bar=False, device=dev_emb),
        dtype=np.float32,
    )
    t_g = time.perf_counter()
    G_pool = build_paragraph_graph(corpus_titles, corpus_texts, corpus_embs, enable_entity_overlap=True)
    graph_build_s = time.perf_counter() - t_g
    L_pool_sparse = compute_directed_laplacian(G_pool, sparse=True, nodelist=list(range(n_nodes)))
    node_to_id = {i: i for i in range(n_nodes)}

    eval_subset = mapped_questions if eval_limit is None else mapped_questions[:eval_limit]
    print(
        f"\n=== Pooled Large-Scale Corpus Graph (N={n_nodes} nodes, E={G_pool.number_of_edges()} edges, "
        f"Docs={len(problems)}, Q_eval={len(eval_subset)}, Top-{top_k}) ==="
    )
    print(f"  Graph construction time: {graph_build_s:.2f}s")

    cpu_model = copy.deepcopy(trained_neural).cpu()
    cpu_model.eval()

    results: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    cpu_bench_limit = min(25, len(eval_subset))

    for q_i, mq in enumerate(eval_subset):
        q_emb = mq["q_emb"]
        gold = mq["gold"]
        x0_prop, seed_idx = build_initial_impulse(corpus_embs, q_emb, top_seeds=3, mode="prop")
        x0_soft, _ = build_initial_impulse(corpus_embs, q_emb, top_seeds=3, mode="softmax")

        idx_cos, lat_cos = run_cosine_rag(corpus_embs, q_emb, top_k=top_k)
        idx_loc, lat_loc, _ = run_local_graphrag(G_pool, corpus_embs, q_emb, seed_indices=seed_idx, node_to_id=node_to_id, top_k=top_k, k_hops=2)
        idx_lin_p, lat_lin_p, _ = run_causal_ode_rag(L_pool_sparse, x0_prop, kappa=1.4, t_max=4.0, steps=50, top_k=top_k)
        idx_lin_s, lat_lin_s, _ = run_causal_ode_rag(L_pool_sparse, x0_soft, kappa=1.4, t_max=3.5, steps=50, top_k=top_k)
        pairs = [
            ("Cosine RAG", idx_cos, lat_cos),
            ("Local GraphRAG (2-hop)", idx_loc, lat_loc),
            ("Linear Causal ODE (Prop)", idx_lin_p, lat_lin_p),
            ("Linear Causal ODE (Softmax)", idx_lin_s, lat_lin_s),
        ]
        if torch.cuda.is_available():
            idx_nu, lat_nu, _, _ = run_neural_ode_rag(
                G_pool, corpus_embs, q_emb, node_names=None, top_k=top_k,
                top_seeds=3, seed_indices=None, neural_model=untrained_neural, device="cuda",
            )
            idx_ngpu, lat_ngpu, _, _ = run_neural_ode_rag(
                G_pool, corpus_embs, q_emb, node_names=None, top_k=top_k,
                top_seeds=3, seed_indices=None, neural_model=trained_neural, device="cuda",
            )
            pairs.append(("Neural Graph ODE (Untrained GPU)", idx_nu, lat_nu))
            pairs.append(("Neural Graph ODE (Trained RTX 3070)", idx_ngpu, lat_ngpu))
        if q_i < cpu_bench_limit:
            idx_ncpu, lat_ncpu, _, _ = run_neural_ode_rag(
                G_pool, corpus_embs, q_emb, node_names=None, top_k=top_k,
                top_seeds=3, seed_indices=None, neural_model=cpu_model, device="cpu",
            )
            pairs.append(("Neural Graph ODE (CPU RK4, n=25)", idx_ncpu, lat_ncpu))

        for m_name, pred, lat in pairs:
            st = _compute_ir_metrics(pred, gold, top_k=top_k)
            for ks, vs in st.items():
                results[m_name][ks].append(vs)
            results[m_name]["latency_ms"].append(float(lat))

    pooled_summary: Dict[str, Any] = {
        "nodes": n_nodes,
        "edges": G_pool.number_of_edges(),
        "questions_evaluated": len(eval_subset),
        "top_k": top_k,
        "methods": {},
        "wilcoxon": {},
    }
    print(f"{'Method':<36} | {'Recall@K':>11} | {'FullSupp@K':>10} | {'MRR':>11} | {'Latency ms':>12}")
    print("-" * 92)
    for m_name, d in results.items():
        rec_m, rec_s = float(np.mean(d["recall"])), float(np.std(d["recall"]))
        ful_m = float(np.mean(d["full_support"]))
        mrr_m, mrr_s = float(np.mean(d["mrr"])), float(np.std(d["mrr"]))
        lat_m, lat_s = float(np.mean(d["latency_ms"])), float(np.std(d["latency_ms"]))
        pooled_summary["methods"][m_name] = {
            "recall_mean": rec_m, "recall_std": rec_s,
            "full_support_pct": ful_m,
            "mrr_mean": mrr_m, "mrr_std": mrr_s,
            "latency_ms_mean": lat_m, "latency_ms_std": lat_s,
        }
        print(
            f"{m_name:<36} | {rec_m:5.1f}+-{rec_s:4.1f} | {ful_m:9.1f}% | "
            f"{mrr_m:.3f}+-{mrr_s:.3f} | {lat_m:6.2f}+-{lat_s:4.2f}"
        )

    for m_cmp in ("Linear Causal ODE (Softmax)", "Neural Graph ODE (Untrained GPU)", "Neural Graph ODE (Trained RTX 3070)"):
        if m_cmp in results and len(results[m_cmp]["recall"]) == len(results["Cosine RAG"]["recall"]):
            try:
                _, p_r = wilcoxon(results[m_cmp]["recall"], results["Cosine RAG"]["recall"])
                _, p_m = wilcoxon(results[m_cmp]["mrr"], results["Cosine RAG"]["mrr"])
                pooled_summary["wilcoxon"][f"{m_cmp}_vs_Cosine"] = {"p_recall": float(p_r), "p_mrr": float(p_m)}
                print(f"  Wilcoxon {m_cmp} vs Cosine -> p(Recall)={p_r:.2e}, p(MRR)={p_m:.2e}")
            except Exception:
                pass
    return pooled_summary


def run_e2e_llm_qa(
    problems: List[Dict[str, Any]],
    topk_predictions: Dict[str, List[List[int]]],
    llm_model_id: str,
    n_samples: int = 60,
) -> Dict[str, Any]:
    """Run local End-to-End LLM generation (EM / Token F1 / Contains) on retrieved contexts."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    subset = problems[: min(n_samples, len(problems))]
    target_methods = [
        "Cosine RAG",
        "Local GraphRAG (2-hop)",
        "Linear Causal ODE (Softmax)",
        "Neural Graph ODE (Trained GPU)",
    ]
    print(f"\n=== End-to-End LLM QA Evaluation ({llm_model_id} on {len(subset)} MuSiQue questions) ===")
    tok = AutoTokenizer.from_pretrained(llm_model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        llm_model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    llm.eval()

    report: Dict[str, Any] = {"model": llm_model_id, "num_questions": len(subset), "methods": {}}
    print(f"{'Method':<32} | {'EM (%)':>8} | {'Token F1 (%)':>12} | {'Contains (%)':>12}")
    print("-" * 74)
    for m in target_methods:
        prompts = []
        gold_lists = []
        for idx, prob in enumerate(subset):
            sel_ids = topk_predictions[m][idx]
            ctx = "\n\n".join(f"[{prob['titles'][i]}] {prob['texts'][i]}" for i in sel_ids)
            user_msg = (
                "Read the passages below and answer the question as concisely as possible "
                "(only the exact entity name, date, or short phrase, no explanation).\n\n"
                f"{ctx}\n\nQuestion: {prob['question']}"
            )
            messages = [
                {"role": "system", "content": "You are a precise multi-hop QA assistant. Reply only with the short final answer."},
                {"role": "user", "content": user_msg},
            ]
            prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            gold_lists.append([prob.get("answer", "")] + list(prob.get("answer_aliases") or []))

        ems, f1s, conts = [], [], []
        bs = 12
        for start in range(0, len(prompts), bs):
            batch_p = prompts[start : start + bs]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1800).to(llm.device)
            with torch.no_grad():
                out = llm.generate(**enc, max_new_tokens=24, do_sample=False)
            in_len = enc["input_ids"].shape[1]
            for j in range(len(batch_p)):
                ans_text = tok.decode(out[j, in_len:], skip_special_tokens=True).strip()
                sc = _score_qa_answer(ans_text, gold_lists[start + j])
                ems.append(sc["em"])
                f1s.append(sc["f1"])
                conts.append(sc["contains"])

        report["methods"][m] = {
            "em_pct": float(np.mean(ems)),
            "f1_pct": float(np.mean(f1s)),
            "contains_pct": float(np.mean(conts)),
        }
        print(f"{m:<32} | {np.mean(ems):7.1f}% | {np.mean(f1s):11.1f}% | {np.mean(conts):11.1f}%")

    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description="Run Multi-Hop GPU Benchmarks on MuSiQue & HotpotQA")
    parser.add_argument("--musique-train", type=int, default=120)
    parser.add_argument("--musique-val", type=int, default=300)
    parser.add_argument("--hotpot-val", type=int, default=300)
    parser.add_argument("--pooled-questions", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--embed-model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--e2e-llm-samples", type=int, default=60)
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default="logs/multihop_benchmark_results.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print("=" * 98)
    print(f"MULTI-HOP BENCHMARKS | PyTorch={torch.__version__} | Device={device} ({gpu_name})")
    print("=" * 98)

    embedder = SentenceTransformer(args.embed_model, device=device)
    d_model = int(embedder.get_embedding_dimension())

    print("\n[1/6] Loading & encoding MuSiQue (train split for Neural ODE only)...")
    musique_train_probs = _to_musique_problems(_prepare_musique_examples("train", args.musique_train, seed=101))
    _encode_problem_set(musique_train_probs, embedder, device)

    print("\n[2/6] Training conservative edge-gated NeuralCausalODE via InfoNCE + hard-negative ranking...")
    untrained_neural = NeuralCausalODE(
        d_model=d_model, kappa=1.4, alpha_source=0.15, hidden_dim=32,
        integration_method="rk4", t_max=3.5, steps=25, beta_query_align=1.0,
    ).to(device)
    untrained_neural.eval()

    trained_neural, train_sec = train_neural_ode_on_musique(
        musique_train_probs, d_model=d_model, device=device, epochs=args.epochs, lr=2e-3,
    )
    print(f"  Completed {args.epochs} epochs on {len(musique_train_probs)} graphs in {train_sec:.2f}s ({device})")

    print("\n[3/6] Loading & evaluating held-out MuSiQue validation (2hop/3hop/4hop, 20 paras/q)...")
    musique_val_probs = _to_musique_problems(_prepare_musique_examples("validation", args.musique_val, seed=202))
    _encode_problem_set(musique_val_probs, embedder, device)
    musique_summary = evaluate_problem_set(
        "MuSiQue Validation (2/3/4-hop, 20 paras)",
        musique_val_probs, top_k=5,
        trained_neural=trained_neural, untrained_neural=untrained_neural, device=device,
        save_topk_for_llm=(args.e2e_llm_samples > 0),
    )

    print("\n[4/6] Loading & evaluating HotpotQA Distractor validation (bridge + comparison, 10 paras/q)...")
    hotpot_val_probs = _to_hotpot_problems(_prepare_hotpot_examples(args.hotpot_val, seed=303))
    _encode_problem_set(hotpot_val_probs, embedder, device)
    hotpot_summary = evaluate_problem_set(
        "HotpotQA Distractor Validation (10 paras)",
        hotpot_val_probs, top_k=4,
        trained_neural=trained_neural, untrained_neural=untrained_neural, device=device,
    )

    print("\n[5/6] Running Pooled Multi-Document Corpus Scaling Test (GPU vs CPU + Ablation)...")
    pooled_summary = run_pooled_corpus_gpu_benchmark(
        musique_val_probs[:args.pooled_questions],
        embedder=embedder,
        trained_neural=trained_neural,
        untrained_neural=untrained_neural,
        top_k=8,
    )

    e2e_summary: Dict[str, Any] = {}
    if args.e2e_llm_samples > 0 and "_topk_predictions" in musique_summary:
        topk_preds = musique_summary.pop("_topk_predictions")
        e2e_summary = run_e2e_llm_qa(
            musique_val_probs, topk_predictions=topk_preds,
            llm_model_id=args.llm_model, n_samples=args.e2e_llm_samples,
        )
    else:
        musique_summary.pop("_topk_predictions", None)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "hardware": {"torch": torch.__version__, "device": device, "gpu": gpu_name},
        "embed_model": args.embed_model,
        "train_graphs": len(musique_train_probs),
        "train_epochs": args.epochs,
        "train_seconds": train_sec,
        "musique_validation": musique_summary,
        "hotpotqa_validation": hotpot_summary,
        "pooled_corpus_gpu_vs_cpu": pooled_summary,
        "e2e_llm_qa_musique": e2e_summary,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
