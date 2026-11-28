"""Real-World Accident Root Cause Analysis (RCA) Benchmark on NTSB Aviation Reports.

Evaluates causal retrieval (`symptom / outcome -> intermediate chain -> root cause`)
on ``FuzzyLabs/ntsb-accident-extraction`` using a strict chronological split:
  - 2008-2015 investigations (~4,700 accidents): build the directed Causal Knowledge
    Graph over root causes (``Cause``), intermediate operational failures (``Event``),
    and accident outcomes (``Outcome``), strictly WITHOUT test accidents.
  - 2016 investigations (150 multi-step accidents): train ``NeuralCausalODE`` on GPU.
  - 2017-2020 held-out investigations (N = 300 multi-step accidents): retrieve the
    ground-truth root ``Cause`` nodes solely from observed accident outcome/phase
    and the opening factual observation (no cause labels in the query).

Prints exact Top-K Cause retrieval metrics, Wilcoxon significance tests, and
concrete case-study traces (Cosine RAG vs Causal ODE vs Neural Graph ODE).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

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


def _format_cause(c: Dict[str, Any]) -> str:
    domain = str(c.get("domain") or "").strip()
    what = str(c.get("what") or "").strip()
    who = str(c.get("who") or "").strip()
    return f"Cause: {domain} — {what} ({who})"


def _format_event(occ: Dict[str, Any]) -> str:
    ev = str(occ.get("event") or "").strip()
    return f"Event: {ev}"


def _format_outcome(outcome: str) -> str:
    return f"Outcome: {str(outcome).strip()}"


def _first_sentences(text: str, n_sents: int = 2, max_chars: int = 260) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    joined = " ".join(parts[:n_sents]).strip()
    return joined[:max_chars]


def _extract_valid_records(ds) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split NTSB investigations chronologically: <=2015 graph, 2016 train, >=2017 test."""
    hist, val_train, test = [], [], []
    for x in ds:
        try:
            year = int(x["ev_year"])
        except Exception:
            continue
        occs = x.get("occurrences") or []
        outcome = x.get("outcome_event")
        causes = [
            _format_cause(c)
            for c in (x.get("causes") or [])
            if c.get("domain") and c.get("domain") != "Not determined" and c.get("what")
        ]
        if len(occs) < 2 or not outcome or not causes:
            continue
        rec = {
            "ev_id": x["ev_id"],
            "year": year,
            "occurrences": [_format_event(o) for o in occs if o.get("event")],
            "last_phase": str((occs[-1] or {}).get("phase") or ""),
            "outcome": _format_outcome(outcome),
            "causes": list(dict.fromkeys(causes)),
            "narrative": str(x.get("narrative (accp)") or x.get("summary (accf)") or ""),
        }
        if len(rec["occurrences"]) < 2:
            continue
        if year <= 2015:
            hist.append(rec)
        elif year == 2016:
            val_train.append(rec)
        else:
            test.append(rec)
    return hist, val_train, test


def build_ntsb_causal_graph(
    history_records: List[Dict[str, Any]],
) -> Tuple[nx.DiGraph, List[str], Dict[str, int], List[int], List[int]]:
    """Build directed causal graph Cause -> Event_1 -> ... -> Event_m -> Outcome from 2008-2015 data."""
    edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    cause_nodes_set: Set[str] = set()
    symptom_nodes_set: Set[str] = set()  # Outcomes + Events

    for rec in history_records:
        events = rec["occurrences"]
        outcome = rec["outcome"]
        causes = rec["causes"]

        cause_nodes_set.update(causes)
        symptom_nodes_set.update(events)
        symptom_nodes_set.add(outcome)

        # Cause -> initiating event(s)
        for c in causes:
            edge_counts[(c, events[0])] += 1
        # Sequential occurrence chain
        for i in range(len(events) - 1):
            if events[i] != events[i + 1]:
                edge_counts[(events[i], events[i + 1])] += 1
        # Terminal occurrence -> outcome
        if events[-1] != outcome:
            edge_counts[(events[-1], outcome)] += 1

    all_nodes = sorted(cause_nodes_set | symptom_nodes_set)
    node_to_id = {name: i for i, name in enumerate(all_nodes)}
    cause_indices = [i for i, name in enumerate(all_nodes) if name.startswith("Cause:")]
    symptom_indices = [i for i, name in enumerate(all_nodes) if not name.startswith("Cause:")]

    G = nx.DiGraph()
    for i, name in enumerate(all_nodes):
        G.add_node(i, name=name)

    for (u_name, v_name), cnt in edge_counts.items():
        u, v = node_to_id[u_name], node_to_id[v_name]
        if u != v:
            G.add_edge(u, v, weight=float(np.log1p(cnt)))

    # Normalize per-destination incoming weights (<= 2.0) to guarantee RK4 stability & curb mega-hubs
    max_in_cap = 2.0
    for dst in range(len(all_nodes)):
        in_edges = list(G.in_edges(dst, data=True))
        in_sum = sum(float(d.get("weight", 1.0)) for _, _, d in in_edges)
        if in_sum > max_in_cap:
            scale = max_in_cap / in_sum
            for src, _, d in in_edges:
                G[src][dst]["weight"] = float(d.get("weight", 1.0)) * scale

    return G, all_nodes, node_to_id, cause_indices, symptom_indices


def _softmax_impulse(
    embeddings: np.ndarray,
    query_emb: np.ndarray,
    candidate_indices: List[int],
    top_seeds: int = 2,
) -> Tuple[np.ndarray, List[int]]:
    """Build confidence-weighted impulse concentrated on top query-matching symptom nodes."""
    n = embeddings.shape[0]
    cand_arr = np.asarray(candidate_indices, dtype=np.int64)
    cand_embs = embeddings[cand_arr]
    norm_c = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=1, keepdims=True), 1e-8)
    norm_q = query_emb / max(float(np.linalg.norm(query_emb)), 1e-8)
    sims = norm_c @ norm_q
    k = min(top_seeds, len(cand_arr))
    best_local = np.argsort(sims)[::-1][:k]
    seed_idx = cand_arr[best_local].tolist()

    logits = sims[best_local] / 0.1
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= np.maximum(np.sum(weights), 1e-8)

    x0 = np.zeros(n, dtype=np.float64)
    for idx_pos, g_idx in enumerate(seed_idx):
        x0[g_idx] = float(weights[idx_pos])
    return x0, seed_idx


def _make_query_text(rec: Dict[str, Any]) -> str:
    """Create label-free symptom observation query (outcome + phase + opening factual snippet)."""
    snippet = _first_sentences(rec["narrative"], n_sents=2, max_chars=240)
    outcome_clean = rec["outcome"].replace("Outcome: ", "")
    phase = rec["last_phase"] or "Flight"
    return f"Observed aviation accident outcome: {outcome_clean} during {phase}. Report: {snippet}"


def _rank_causes_only(scores: np.ndarray, cause_indices: List[int], top_k: int) -> List[int]:
    c_arr = np.asarray(cause_indices, dtype=np.int64)
    order = np.argsort(scores[c_arr])[::-1][:top_k]
    return c_arr[order].tolist()


def _eval_cause_metrics(ranked_causes: List[int], gold_causes: Set[int], k: int = 5) -> Dict[str, float]:
    preds = ranked_causes[:k]
    hits = len(set(preds) & gold_causes)
    recall = (hits / max(1, len(gold_causes))) * 100.0
    hit_any = 100.0 if hits > 0 else 0.0
    mrr = 0.0
    for rank, idx in enumerate(preds, start=1):
        if idx in gold_causes:
            mrr = 1.0 / rank
            break
    return {"recall": recall, "hit": hit_any, "mrr": mrr}


def main():
    parser = argparse.ArgumentParser(description="NTSB Aviation Accident Root Cause Analysis Benchmark")
    parser.add_argument("--train-samples", type=int, default=150)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embed-model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default="logs/ntsb_accident_benchmark.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print("=" * 98)
    print(f"NTSB AVIATION ACCIDENT RCA BENCHMARK | Device={device} ({gpu_name})")
    print("=" * 98)

    ds = load_dataset("FuzzyLabs/ntsb-accident-extraction", split="train")
    hist_recs, val2016_recs, test2017_recs = _extract_valid_records(ds)
    G, node_names, node_to_id, cause_indices, symptom_indices = build_ntsb_causal_graph(hist_recs)
    n_nodes = len(node_names)
    print(
        f"Chronological Split -> History(2008-2015): {len(hist_recs)} | "
        f"Train(2016): {len(val2016_recs)} | Test(2017-2020): {len(test2017_recs)}"
    )
    print(
        f"NTSB Causal Knowledge Graph: N={n_nodes} nodes "
        f"({len(cause_indices)} Cause nodes, {len(symptom_indices)} Event/Outcome nodes), "
        f"E={G.number_of_edges()} directed edges"
    )

    cause_set_global = set(cause_indices)
    # Keep samples whose ground-truth causes exist in the 2008-2015 Cause vocabulary
    rng = np.random.default_rng(42)

    def _filter_covered(records, limit):
        covered = []
        for rec in records:
            g_idx = {node_to_id[c] for c in rec["causes"] if c in node_to_id}
            if g_idx:
                covered.append({**rec, "gold_idx": g_idx, "query_text": _make_query_text(rec)})
        perm = rng.permutation(len(covered))
        return [covered[int(i)] for i in perm[:limit]]

    train_probs = _filter_covered(val2016_recs, args.train_samples)
    test_probs = _filter_covered(test2017_recs, args.test_samples)

    embedder = SentenceTransformer(args.embed_model, device=device)
    d_model = int(embedder.get_embedding_dimension())

    all_node_embs = np.asarray(
        embedder.encode(node_names, batch_size=128, normalize_embeddings=True, show_progress_bar=False, device=device),
        dtype=np.float32,
    )
    train_q_embs = np.asarray(
        embedder.encode([p["query_text"] for p in train_probs], batch_size=128, normalize_embeddings=True, show_progress_bar=False, device=device),
        dtype=np.float32,
    )
    test_q_embs = np.asarray(
        embedder.encode([p["query_text"] for p in test_probs], batch_size=128, normalize_embeddings=True, show_progress_bar=False, device=device),
        dtype=np.float32,
    )

    L_sparse = compute_directed_laplacian(G, sparse=True, nodelist=list(range(n_nodes)))

    # Train NeuralCausalODE purely on 2016 accidents against 2008-2015 causal graph
    print(f"\nTraining conservative NeuralCausalODE on {len(train_probs)} accidents from 2016 ({args.epochs} epochs)...")
    untrained_neural = NeuralCausalODE(
        d_model=d_model, kappa=1.4, alpha_source=0.15, hidden_dim=32,
        integration_method="rk4", t_max=3.5, steps=25, beta_query_align=1.0,
    ).to(device)
    untrained_neural.eval()

    trained_neural = NeuralCausalODE(
        d_model=d_model, kappa=1.4, alpha_source=0.15, hidden_dim=32,
        integration_method="rk4", t_max=3.5, steps=25, beta_query_align=1.0,
    ).to(device)
    optimizer = torch.optim.AdamW(trained_neural.parameters(), lr=2e-3, weight_decay=1e-2)

    dev = torch.device(device)
    L_c_dense = torch.tensor(L_sparse.toarray(), dtype=torch.float32, device=dev)
    A_dense = nx.to_numpy_array(G, nodelist=range(n_nodes), dtype=np.float32)
    d_in = np.sum(A_dense, axis=0)
    A_norm_t = torch.tensor(A_dense / np.where(d_in > 0, d_in, 1.0)[None, :], dtype=torch.float32, device=dev)
    X_feat_t = torch.tensor(all_node_embs, dtype=torch.float32, device=dev)

    t_train0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        losses = []
        for p, q_emb in zip(train_probs, train_q_embs):
            s_vec, _ = _softmax_impulse(all_node_embs, q_emb, symptom_indices, top_seeds=2)
            H0_t = torch.tensor(s_vec[:, None] * all_node_embs, dtype=torch.float32, device=dev)
            q_t = torch.tensor(q_emb, dtype=torch.float32, device=dev).unsqueeze(0)
            S_q_t = torch.tensor(s_vec[:, None] * q_emb[None, :], dtype=torch.float32, device=dev)
            pos = sorted(p["gold_idx"])
            neg = [idx for idx in cause_indices if idx not in p["gold_idx"]]
            loss = trained_neural.train_step(
                L_c=L_c_dense, A_norm=A_norm_t, H0=H0_t, q_emb=q_t, S_q=S_q_t,
                positive_indices=pos, negative_indices=neg, optimizer=optimizer,
                margin=0.50, smoothness_reg=0.005, node_features=X_feat_t,
            )
            losses.append(loss)
        if ep == 1 or ep == args.epochs or ep % 2 == 0:
            print(f"  Epoch {ep:02d}/{args.epochs:02d} | mean loss = {np.mean(losses):.4f}")
    if device == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train0
    trained_neural.eval()
    print(f"  Completed training in {train_sec:.2f}s ({device})")

    # Evaluate on N = test_samples held-out 2017-2020 accidents
    methods = [
        "Cosine RAG",
        "Local GraphRAG (2-hop)",
        "Louvain GraphRAG",
        "Linear Causal ODE (Softmax)",
        "Neural Graph ODE (Untrained)",
        "Neural Graph ODE (Trained GPU)",
    ]
    metrics_store: Dict[str, Dict[str, List[float]]] = {
        m: {"recall": [], "hit": [], "mrr": [], "latency_ms": []} for m in methods
    }
    cases: List[Dict[str, Any]] = []

    if device == "cuda" and test_probs:
        _, s0 = _softmax_impulse(all_node_embs, test_q_embs[0], symptom_indices, top_seeds=2)
        _ = trained_neural.solve(G, all_node_embs, test_q_embs[0], seed_indices=s0, device=device)
        torch.cuda.synchronize()

    for idx_p, (p, q_emb) in enumerate(zip(test_probs, test_q_embs)):
        x0_soft, seed_idx = _softmax_impulse(all_node_embs, q_emb, symptom_indices, top_seeds=2)
        gold = p["gold_idx"]

        # 1. Cosine RAG over all Cause nodes
        t0 = time.perf_counter()
        cause_sims = all_node_embs @ (q_emb / max(float(np.linalg.norm(q_emb)), 1e-8))
        lat_cos = (time.perf_counter() - t0) * 1000.0
        top_cos = _rank_causes_only(cause_sims, cause_indices, args.top_k)

        int_node_to_id = {i: i for i in range(n_nodes)}

        # 2. Local GraphRAG (2-hop from matched symptom seeds)
        top_loc_all, lat_loc, _ = run_local_graphrag(
            G, all_node_embs, q_emb, seed_indices=seed_idx, node_to_id=int_node_to_id, top_k=n_nodes, k_hops=2
        )
        top_loc = [i for i in top_loc_all if i in cause_set_global][: args.top_k]

        # 3. Louvain GraphRAG
        top_lou_all, lat_lou, _ = run_louvain_graphrag(
            G, all_node_embs, q_emb, node_to_id=int_node_to_id, top_k=n_nodes
        )
        top_lou = [i for i in top_lou_all if i in cause_set_global][: args.top_k]

        # 4. Linear Causal ODE with IDENTICAL softmax symptom seeds (fair ceteris paribus comparison)
        _, lat_lin, e_lin = run_causal_ode_rag(L_sparse, x0_soft, kappa=1.4, t_max=3.5, steps=50, top_k=args.top_k)
        top_lin = _rank_causes_only(e_lin, cause_indices, args.top_k)

        # 5. Neural Graph ODE (Untrained) with explicit softmax symptom seeds
        _, lat_nu, e_nu, _ = run_neural_ode_rag(
            G, all_node_embs, q_emb, node_names=None, top_k=args.top_k, seed_indices=seed_idx,
            steps=untrained_neural.steps, neural_model=untrained_neural, device=device,
        )
        top_nu = _rank_causes_only(e_nu, cause_indices, args.top_k)

        # 6. Neural Graph ODE (Trained GPU) with same softmax symptom seeds?
        # Wait: pass seed_idx OR compute weighted s_vector via softmax inside solve; here we pass seed_indices=None
        # restricted or pass exact softmax seeds — use exact same seed_idx so seed initialization is 100% controlled!
        _, lat_nt, e_nt, _ = run_neural_ode_rag(
            G, all_node_embs, q_emb, node_names=None, top_k=args.top_k, seed_indices=seed_idx,
            steps=trained_neural.steps, neural_model=trained_neural, device=device,
        )
        top_nt = _rank_causes_only(e_nt, cause_indices, args.top_k)

        runs = [
            ("Cosine RAG", top_cos, lat_cos),
            ("Local GraphRAG (2-hop)", top_loc, lat_loc),
            ("Louvain GraphRAG", top_lou, lat_lou),
            ("Linear Causal ODE (Softmax)", top_lin, lat_lin),
            ("Neural Graph ODE (Untrained)", top_nu, lat_nu),
            ("Neural Graph ODE (Trained GPU)", top_nt, lat_nt),
        ]
        for m_name, pred, lat in runs:
            st = _eval_cause_metrics(pred, gold, k=args.top_k)
            for ks, vs in st.items():
                metrics_store[m_name][ks].append(vs)
            metrics_store[m_name]["latency_ms"].append(float(lat))

        if len(cases) < 5 and (set(top_lin[:3]) & gold) and not (set(top_cos[:3]) & gold):
            cases.append({
                "ev_id": p["ev_id"],
                "year": p["year"],
                "query": p["query_text"],
                "seeds": [node_names[i] for i in seed_idx],
                "gold_causes": [node_names[i] for i in sorted(gold)],
                "cosine_top3": [node_names[i] for i in top_cos[:3]],
                "linear_ode_top3": [node_names[i] for i in top_lin[:3]],
                "neural_ode_top3": [node_names[i] for i in top_nt[:3]],
            })

    print(f"\n=== NTSB Root Cause Retrieval (2017-2020 Test, N={len(test_probs)} accidents, Top-{args.top_k} of {len(cause_indices)} causes) ===")
    print(f"{'Method':<30} | {'Recall@K':>11} | {'Hit@K (%)':>10} | {'MRR':>11} | {'Latency ms':>11}")
    print("-" * 86)
    summary_methods = {}
    for m in methods:
        d = metrics_store[m]
        rec_m, rec_s = float(np.mean(d["recall"])), float(np.std(d["recall"]))
        hit_m = float(np.mean(d["hit"]))
        mrr_m, mrr_s = float(np.mean(d["mrr"])), float(np.std(d["mrr"]))
        lat_m = float(np.mean(d["latency_ms"]))
        summary_methods[m] = {
            "recall_mean": rec_m, "recall_std": rec_s,
            "hit_pct": hit_m, "mrr_mean": mrr_m, "mrr_std": mrr_s,
            "latency_ms_mean": lat_m,
        }
        print(f"{m:<30} | {rec_m:5.1f}+-{rec_s:4.1f} | {hit_m:9.1f}% | {mrr_m:.3f}+-{mrr_s:.3f} | {lat_m:10.2f}")

    # Wilcoxon paired significance vs Cosine RAG
    sig = {}
    for m in ("Linear Causal ODE (Softmax)", "Neural Graph ODE (Trained GPU)"):
        try:
            stat_r, p_r = wilcoxon(metrics_store[m]["recall"], metrics_store["Cosine RAG"]["recall"])
            stat_m, p_m = wilcoxon(metrics_store[m]["mrr"], metrics_store["Cosine RAG"]["mrr"])
            sig[m] = {"p_recall_vs_cosine": float(p_r), "p_mrr_vs_cosine": float(p_m)}
            print(f"  Wilcoxon {m} vs Cosine RAG -> p(Recall)={p_r:.2e}, p(MRR)={p_m:.2e}")
        except Exception as e:
            sig[m] = {"error": str(e)}

    if cases:
        print("\n=== Concrete NTSB Root Cause Tracing Case Studies ===")
        for c in cases[:3]:
            print(f"\n[{c['ev_id']}, {c['year']}] {c['query']}")
            print(f"  Matched Symptom Seeds : {c['seeds']}")
            print(f"  Ground-Truth Causes   : {c['gold_causes']}")
            print(f"  Cosine RAG Top-3      : {c['cosine_top3']}")
            print(f"  Linear ODE Top-3      : {c['linear_ode_top3']}")
            print(f"  Neural ODE Top-3      : {c['neural_ode_top3']}")

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "hardware": {"torch": torch.__version__, "device": device, "gpu": gpu_name},
                "history_accidents": len(hist_recs),
                "train_2016": len(train_probs),
                "test_2017_2020": len(test_probs),
                "graph": {"nodes": n_nodes, "causes": len(cause_indices), "symptoms": len(symptom_indices), "edges": G.number_of_edges()},
                "methods": summary_methods,
                "wilcoxon": sig,
                "cases": cases[:3],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved NTSB benchmark report to: {out_path}")


if __name__ == "__main__":
    main()
