"""Quickstart demonstration of Causal Graph ODE RAG using precomputed cache."""

from pathlib import Path
from causal_rag import CausalGraphRAG


def main():
    cache_file = Path("causal_rag_transformer_cache.pkl")
    if not cache_file.exists():
        print(f"Cache file {cache_file} not found. Please ensure it is present in the workspace.")
        return

    print("=" * 70)
    print("CAUSAL GRAPH ODE RAG: 5-LINE DEMO ON TRANSFORMER ARCHITECTURE")
    print("=" * 70)

    # 1. Initialize from cache
    rag = CausalGraphRAG.from_cache(cache_file)
    print(f"Knowledge Graph loaded: {rag.num_nodes} entities, {rag.graph.number_of_edges()} causal relations.")

    # 2. Query target concept (Symptom/Architecture result)
    target_node = "Transformer base model"
    query_emb = rag.node_embeddings[rag.node_to_id[target_node]]

    # 3. Solve Cauchy ODE problem via Krylov subspace continuous diffusion
    print(f"\nRunning backward causal diffusion from symptom: '{target_node}'...")
    solution = rag.query(query_emb, top_seeds=3, temperature=0.1)

    # 4. Display ranked root causes by accumulated causal energy
    print("\nTop Root Causes Ranked by Accumulated Causal Energy int_0^T x_i(t) dt:")
    for rank, (name, energy, _) in enumerate(solution.top_nodes(6), 1):
        print(f"  {rank}. {name:<40} | Energy: {energy:.4f}")

    # 5. Extract structured context for LLM prompt augmentation
    print("\nExtracted Causal Subgraph Context for Prompt:")
    context = rag.build_context(solution, top_k=6, max_edges=6)
    print(context)
    print("=" * 70)


if __name__ == "__main__":
    main()
