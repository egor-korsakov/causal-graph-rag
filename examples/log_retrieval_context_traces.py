"""Executable Script: Log Retrieval Context, Causal Relations, and Chunks across Methods and Hyperparameters.

Runs systematic evaluation of retrieval paradigms (Cosine RAG, Louvain GraphRAG,
Local GraphRAG, Linear Causal ODE) across queries and hyperparameter grids,
logging the exact causal graph relations and text chunks injected into the LLM context.

Outputs:
- logs/context_traces/context_traces.json
- logs/context_traces/context_traces.jsonl
- logs/context_traces/context_retrieval_report.md
- logs/context_traces/context_inspector.html
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
from causal_rag.context_logger import ContextTraceLogger
from causal_rag.dataset import get_transformer_causal_dataset
from causal_rag.dataset_evaluator import DatasetEvaluator


def main():
    print("=" * 80)
    print("LOGGING RETRIEVAL CONTEXT TRACES ACROSS METHODS & HYPERPARAMETERS")
    print("=" * 80)

    cache_path = "causal_rag_transformer_cache.pkl"
    if not Path(cache_path).is_file():
        print(f"Error: Cache file '{cache_path}' not found.")
        return

    evaluator = DatasetEvaluator.from_cache(cache_path)
    dataset = get_transformer_causal_dataset()
    logger = ContextTraceLogger(log_dir="logs/context_traces")

    print(f"Loaded graph with {len(evaluator.node_names)} nodes, {len(evaluator.chunks)} text chunks.")
    print(f"Loaded benchmark dataset with {len(dataset)} causal queries.")

    # 1. Primary Benchmark Run (top_k=6, standard hyperparameters)
    print("\n>>> Running primary benchmark evaluation (top_k=6, kappa=1.4, k_hops=2)...")
    primary_report = evaluator.evaluate_dataset(
        dataset=dataset,
        top_k=6,
        include_neural=False,
        k_hops=2,
        logger=logger,
    )
    print(primary_report.to_markdown_table())

    # 2. Hyperparameter Sweeps across K in [4, 8] and kappa in [1.0, 2.0]
    print("\n>>> Running hyperparameter sweep (top_k in [4, 8], kappa in [1.0, 2.0], hops in [1, 2])...")
    sweep_reports = evaluator.evaluate_hyperparameter_sweep(
        dataset=dataset,
        top_k_grid=[4, 8],
        kappa_grid=[1.0, 2.0],
        k_hops_grid=[1, 2],
        logger=logger,
        include_neural=False,
    )
    print(f"Completed {len(sweep_reports)} hyperparameter sweep configurations.")

    # 3. Export all trace artifacts (both English and Russian)
    print(f"\n>>> Total recorded context traces: {len(logger.traces)}")
    json_path = logger.save_json("context_traces.json")
    jsonl_path = logger.save_jsonl("context_traces.jsonl")
    md_en_path = logger.export_markdown_report("context_retrieval_report.md", lang="en")
    md_ru_path = logger.export_markdown_report("context_retrieval_report_ru.md", lang="ru")
    html_en_path = logger.export_html_inspection_dashboard("context_inspector.html", lang="en")
    html_ru_path = logger.export_html_inspection_dashboard("context_inspector_ru.html", lang="ru")

    print("\n" + "=" * 80)
    print("ARTIFACTS SAVED SUCCESSFULLY:")
    print(f"  1. Structured JSON:         {json_path}")
    print(f"  2. JSON-Lines Stream:       {jsonl_path}")
    print(f"  3. Markdown Audit Doc (EN): {md_en_path}")
    print(f"  4. Markdown Audit Doc (RU): {md_ru_path}")
    print(f"  5. Interactive Dashboard:   {html_en_path}")
    print(f"  6. Interactive Dash (RU):   {html_ru_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
