"""Causal Graph ODE RAG: Continuous Causal Diffusion on Directed Knowledge Graphs.

A modular Python framework for root cause analysis and context filtering in Retrieval-Augmented
Generation via continuous-time Laplacian dynamics and Krylov subspace solvers.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from .benchmarks import (
    BenchmarkResult,
    evaluate_retrieval_benchmarks,
    generate_synthetic_benchmark_graph,
    run_causal_ode_rag,
    run_cosine_rag,
    run_local_graphrag,
    run_louvain_graphrag,
)
from .dataset import (
    CausalBenchmarkSample,
    get_transformer_causal_dataset,
)
from .dataset_evaluator import (
    DatasetEvaluationReport,
    DatasetEvaluator,
    MethodEvaluationSummary,
)
from .context_logger import (
    CausalRelationLog,
    ContextTraceLogger,
    RetrievalContextTrace,
    TextChunkLog,
    format_llm_context_prompt,
)
from .localization import (
    LocalizationManager,
    get_bundle,
    i18n,
    t,
)
from .neural_ode import (
    NeuralCausalODE,
    NeuralODESolution,
    run_neural_ode_rag,
)
from .extractor import (
    CausalExtractor,
    CausalTriple,
    EntityResolver,
    build_causal_graph,
    clean_json_string,
    normalize_entity_name,
)
from .laplacian import (
    CausalLaplacian,
    analyze_harmonic_modes,
    compute_directed_laplacian,
    compute_spectrum,
    verify_conservation_property,
)
from .ode_solver import (
    ODESolution,
    compute_causal_energy,
    compute_initial_impulse,
    extract_causal_subgraph_context,
    solve_cauchy_ode,
)
from .parser import (
    ContextualChunker,
    ParsedDocument,
    PDFParser,
    create_contextual_chunks,
    create_sliding_window_chunks,
    extract_full_text_without_references,
)
from .evaluator import (
    RagasJudge,
    RAGASEvaluationResult,
    compare_rag_paradigms_with_judge,
    format_evaluation_summary_table,
)

_VISUALIZER_EXPORTS = (
    "generate_all_paper_figures",
    "plot_diffusion_dynamics",
    "plot_laplacian_spectrum",
    "plot_ragas_evaluation_radar",
    "plot_retrieval_benchmark_comparison",
    "save_figure_bundle",
)


def __getattr__(name: str) -> Any:
    """Lazily expose visualization helpers so `import causal_rag` works without `[viz]`."""
    if name in _VISUALIZER_EXPORTS:
        from . import visualizer

        return getattr(visualizer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))

__version__ = "0.1.0"
__all__ = [
    # Top-level API
    "CausalGraphRAG",
    # Parser & Chunking
    "ParsedDocument",
    "PDFParser",
    "ContextualChunker",
    "create_contextual_chunks",
    "extract_full_text_without_references",
    "create_sliding_window_chunks",
    # Extractor
    "CausalExtractor",
    "CausalTriple",
    "EntityResolver",
    "build_causal_graph",
    "normalize_entity_name",
    "clean_json_string",
    # Laplacian
    "CausalLaplacian",
    "compute_directed_laplacian",
    "verify_conservation_property",
    "compute_spectrum",
    "analyze_harmonic_modes",
    # ODE Solver (Analytical & Neural)
    "ODESolution",
    "solve_cauchy_ode",
    "compute_causal_energy",
    "compute_initial_impulse",
    "extract_causal_subgraph_context",
    "NeuralCausalODE",
    "NeuralODESolution",
    "run_neural_ode_rag",
    # Benchmarks
    "BenchmarkResult",
    "generate_synthetic_benchmark_graph",
    "evaluate_retrieval_benchmarks",
    "run_cosine_rag",
    "run_local_graphrag",
    "run_louvain_graphrag",
    "run_causal_ode_rag",
    # Dataset & Benchmark Evaluation
    "CausalBenchmarkSample",
    "get_transformer_causal_dataset",
    "DatasetEvaluator",
    "DatasetEvaluationReport",
    "MethodEvaluationSummary",
    # Context Logging & Auditing
    "CausalRelationLog",
    "TextChunkLog",
    "RetrievalContextTrace",
    "ContextTraceLogger",
    "format_llm_context_prompt",
    # Evaluator & RAGAS
    "RagasJudge",
    "RAGASEvaluationResult",
    "compare_rag_paradigms_with_judge",
    "format_evaluation_summary_table",
    # Localization & i18n
    "LocalizationManager",
    "i18n",
    "t",
    "get_bundle",
    # Visualizer & Paper Figures
    "generate_all_paper_figures",
    "plot_diffusion_dynamics",
    "plot_retrieval_benchmark_comparison",
    "plot_ragas_evaluation_radar",
    "plot_laplacian_spectrum",
    "save_figure_bundle",
]


class CausalGraphRAG:
    """High-level facade for Causal Graph ODE Retrieval-Augmented Generation."""

    def __init__(
        self,
        graph: nx.DiGraph,
        node_embeddings: Optional[np.ndarray] = None,
        node_names: Optional[List[str]] = None,
        encoder: Optional[Callable[[Union[str, List[str]]], np.ndarray]] = None,
        raw_triples: Optional[List[Any]] = None,
        entity_map: Optional[Dict[str, str]] = None,
        kappa: float = 1.4,
        t_max: float = 4.0,
        steps: int = 100,
    ) -> None:
        self.graph = graph
        self.node_names = node_names if node_names is not None else list(graph.nodes())
        self.node_to_id = {node: i for i, node in enumerate(self.node_names)}
        self.num_nodes = len(self.node_names)
        self.node_embeddings = node_embeddings
        self.encoder = encoder
        self.raw_triples = raw_triples or []
        self.entity_map = entity_map or {}
        self.kappa = kappa
        self.t_max = t_max
        self.steps = steps

        # Construct Laplacian operator
        self.laplacian = CausalLaplacian(graph, nodelist=self.node_names)

    @classmethod
    def from_cache(
        cls,
        cache_path: Union[str, Path],
        kappa: float = 1.4,
        t_max: float = 4.0,
        steps: int = 100,
    ) -> "CausalGraphRAG":
        """Instantiate CausalGraphRAG from a precomputed pickle cache file."""
        path = Path(cache_path)
        if not path.is_file():
            raise FileNotFoundError(f"Cache file not found at {path.resolve()}")

        with open(path, "rb") as f:
            cache = pickle.load(f)

        return cls(
            graph=cache["G_paper"],
            node_embeddings=cache.get("node_embeddings"),
            node_names=cache.get("node_list"),
            raw_triples=cache.get("raw_triples"),
            entity_map=cache.get("entity_map"),
            kappa=kappa,
            t_max=t_max,
            steps=steps,
        )

    @classmethod
    def from_pdf(
        cls,
        pdf_path: Union[str, Path],
        engine: str = "auto",
        chunking_mode: str = "contextual",
        output_dir: Optional[Union[str, Path]] = None,
        save_artifacts: bool = True,
        tier: str = "standard",
        extractor: Optional[CausalExtractor] = None,
        entity_resolver: Optional[EntityResolver] = None,
        encoder: Optional[Callable[[Union[str, List[str]]], np.ndarray]] = None,
        kappa: float = 1.4,
        t_max: float = 4.0,
        steps: int = 100,
        delay: float = 0.3,
        target_chunk_size: int = 220,
        max_chunk_size: int = 350,
        window_size: int = 220,
        overlap: int = 60,
    ) -> "CausalGraphRAG":
        """Universally parse an arbitrary PDF (via MinerU 4.0 or PyMuPDF) and build CausalGraphRAG.

        Parameters
        ----------
        pdf_path : str or Path
            Path to the PDF document.
        engine : str, default='auto'
            Parser engine ('auto', 'mineru' for MinerU 4.0, or 'pymupdf').
        chunking_mode : str, default='contextual'
            Chunking algorithm: 'contextual' (hierarchy breadcrumbs) or 'sliding_window'.
        output_dir : str or Path, optional
            Output folder to persist parsed markdown and figures for defect inspection.
        save_artifacts : bool, default=True
            Whether to save parsed artifacts for visual inspection.
        tier : str, default='standard'
            MinerU 4.0 quality tier.
        extractor : CausalExtractor, optional
            Custom LLM causal extractor.
        entity_resolver : EntityResolver, optional
            Custom entity resolver.
        encoder : Callable, optional
            Custom embedding function.
        kappa : float, default=1.4
            Causal conduction coefficient.
        t_max : float, default=4.0
            Time integration horizon.
        steps : int, default=100
            Time steps.
        delay : float, default=0.3
            Inter-chunk LLM query delay.
        target_chunk_size : int, default=220
            Target words per chunk in contextual mode.
        max_chunk_size : int, default=350
            Maximum words per chunk in contextual mode.
        window_size : int, default=220
            Sliding window size in words (used if chunking_mode='sliding_window').
        overlap : int, default=60
            Chunk overlap in words (used if chunking_mode='sliding_window').

        Returns
        -------
        CausalGraphRAG
            Fully initialized RAG ready for causal queries.
        """
        parser = PDFParser(
            engine=engine,  # type: ignore
            chunking_mode=chunking_mode,  # type: ignore
            output_dir=output_dir,
            save_artifacts=save_artifacts,
            target_chunk_size=target_chunk_size,
            max_chunk_size=max_chunk_size,
            tier=tier,
            window_size=window_size,
            overlap=overlap,
        )
        parsed_doc = parser.parse_document(pdf_path, output_dir=output_dir)
        chunks = parsed_doc.chunks

        ext = extractor or CausalExtractor()
        raw_triples = ext.extract_from_chunks(chunks, delay=delay)

        resolver = entity_resolver or EntityResolver(encoder=encoder)  # type: ignore
        resolved_triples, entity_map = resolver.resolve(raw_triples)

        graph = build_causal_graph(resolved_triples, entity_map)
        node_names = list(graph.nodes())

        # Generate node embeddings if encoder available
        node_embeddings = None
        if encoder is not None and node_names:
            node_embeddings = encoder(node_names)

        instance = cls(
            graph=graph,
            node_embeddings=node_embeddings,
            node_names=node_names,
            encoder=encoder,
            raw_triples=[t.to_dict() for t in raw_triples],
            entity_map=entity_map,
            kappa=kappa,
            t_max=t_max,
            steps=steps,
        )
        instance.parsed_document = parsed_doc
        return instance

    def query(
        self,
        query: Union[str, np.ndarray],
        top_seeds: int = 3,
        temperature: float = 0.1,
        filter_fn: Optional[Callable[[int, float], bool]] = None,
    ) -> ODESolution:
        """Run backward causal diffusion from query concepts to root causes.

        Parameters
        ----------
        query : Union[str, np.ndarray]
            Text query or precomputed query embedding vector.
        top_seeds : int, default=3
            Number of initial symptom seeds to activate.
        temperature : float, default=0.1
            Softmax temperature for distribution across seeds.
        filter_fn : Callable[[int, float], bool], optional
            Filter for seeds.

        Returns
        -------
        ODESolution
            Full diffusion trajectory and causal energy ranking.
        """
        if isinstance(query, str):
            if self.encoder is None:
                raise ValueError("An encoder function is required when passing text query.")
            query_emb = self.encoder(query)
            if query_emb.ndim > 1:
                query_emb = query_emb.squeeze(0)
            query_norm = np.linalg.norm(query_emb)
            if query_norm > 0:
                query_emb = query_emb / query_norm
        else:
            query_emb = np.asarray(query, dtype=np.float64)
            query_norm = np.linalg.norm(query_emb)
            if query_norm > 0:
                query_emb = query_emb / query_norm

        if self.node_embeddings is None:
            raise ValueError("node_embeddings must be available for semantic query matching.")

        # 1. Compute initial impulse
        x0, seed_indices = compute_initial_impulse(
            query_embedding=query_emb,
            node_embeddings=self.node_embeddings,
            top_seeds=top_seeds,
            temperature=temperature,
            filter_fn=filter_fn,
        )

        # 2. Solve Cauchy ODE problem using sparse Krylov solver
        solution = solve_cauchy_ode(
            L=self.laplacian.sparse,
            x0=x0,
            kappa=self.kappa,
            t_max=self.t_max,
            steps=self.steps,
            use_krylov=True,
            node_names=self.node_names,
        )
        solution.seed_indices = seed_indices  # Attach seeds for context building

        return solution

    def query_neural(
        self,
        query: Union[str, np.ndarray],
        top_seeds: int = 3,
        alpha_source: float = 0.4,
        steps: Optional[int] = None,
        integration_method: str = "rk4",
        device: str = "auto",
    ) -> NeuralODESolution:
        """Run continuous Neural Graph ODE diffusion with GRAND++ source anchor.

        Parameters
        ----------
        query : Union[str, np.ndarray]
            Text query or precomputed query embedding vector.
        top_seeds : int, default=3
            Number of initial symptom seeds to activate.
        alpha_source : float, default=0.4
            Strength of GRAND++ query source anchor.
        steps : int, optional
            Number of time integration points.
        integration_method : str, default='rk4'
            ODE integration algorithm ('rk4', 'dopri5', 'euler').

        Returns
        -------
        NeuralODESolution
            Continuous neural trajectory and causal energy ranking.
        """
        if isinstance(query, str):
            if self.encoder is None:
                raise ValueError("An encoder function is required when passing text query.")
            query_emb = self.encoder(query)
            if query_emb.ndim > 1:
                query_emb = query_emb.squeeze(0)
            query_norm = np.linalg.norm(query_emb)
            if query_norm > 0:
                query_emb = query_emb / query_norm
        else:
            query_emb = np.asarray(query, dtype=np.float64)
            query_norm = np.linalg.norm(query_emb)
            if query_norm > 0:
                query_emb = query_emb / query_norm

        if self.node_embeddings is None:
            raise ValueError("node_embeddings must be available for neural query matching.")

        _, _, _, solution = run_neural_ode_rag(
            graph=self.graph,
            node_embeddings=self.node_embeddings,
            query_embedding=query_emb,
            node_names=self.node_names,
            top_k=len(self.node_names),
            kappa=self.kappa,
            alpha_source=alpha_source,
            top_seeds=top_seeds,
            steps=steps or self.steps,
            integration_method=integration_method,
            device=device,
        )
        return solution

    def build_context(
        self,
        solution: Union[ODESolution, NeuralODESolution],
        top_k: int = 7,
        max_edges: int = 7,
        include_seeds: bool = True,
    ) -> str:
        """Format retrieved causal triples as a structured prompt context."""
        top_indices = [idx for _, _, idx in solution.top_nodes(top_k)]
        seeds = getattr(solution, "seed_indices", None) if include_seeds else None
        return extract_causal_subgraph_context(
            top_node_indices=top_indices,
            node_names=self.node_names,
            graph_or_triples=self.graph if self.graph.number_of_edges() > 0 else self.raw_triples,
            max_edges=max_edges,
            entity_map=self.entity_map,
            seed_indices=seeds,
        )
