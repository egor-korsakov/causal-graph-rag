"""Benchmark demonstration: Causal Graph ODE RAG vs Louvain GraphRAG vs Cosine RAG."""

from causal_rag.benchmarks import (
    generate_synthetic_benchmark_graph,
    evaluate_retrieval_benchmarks,
)


def main():
    print("=" * 80)
    print("BENCHMARK: CAUSAL GRAPH ODE vs MICROSOFT LOUVAIN GRAPHRAG vs COSINE RAG")
    print("=" * 80)

    print("Generating synthetic industrial cascade network:")
    print("  - Total nodes: N = 1000")
    print("  - Ground-truth causal degradation chain: length = 7 (C_0 -> C_1 -> ... -> C_6)")
    print("  - Semantic distractors: 100 nodes with artificial cosine similarity to query")
    print("  - Target query: Symptom C_6 ('Plant shutdown / Fire')")
    print("  - True root cause: C_0 ('Microcontroller clock glitch', 0 semantic overlap)")

    data = generate_synthetic_benchmark_graph(
        n_nodes=1000,
        chain_length=7,
        num_distractors=100,
        p_random=0.0035,
        d_emb=32,
        seed=101,
    )

    print("\nRunning benchmarks (averaging over 10 runs)...")
    results = evaluate_retrieval_benchmarks(
        benchmark_data=data,
        top_k=15,
        kappa=1.5,
        num_runs=10,
        include_local_graphrag=True,
    )

    print("\n" + "=" * 80)
    print(f"{'Method':<26} | {'Latency (ms)':<14} | {'Root Cause Rank':<16} | {'Recall@15':<10} | {'Causal SNR':<10}")
    print("-" * 80)
    for res in results:
        rank_str = f"#{res.root_cause_rank} / 1000" if res.root_cause_rank else "Not retrieved"
        recall_str = f"{res.recall_at_k * 100:.1f}%"
        density_str = f"{res.causal_density:.1f}%"
        print(f"{res.method_name:<26} | {res.latency_ms:>10.3f} ms | {rank_str:<16} | {recall_str:<10} | {density_str:<10}")
    print("=" * 80)


if __name__ == "__main__":
    main()
