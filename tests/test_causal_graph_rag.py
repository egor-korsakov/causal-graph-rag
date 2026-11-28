"""Unit tests for the high-level CausalGraphRAG facade and lazy exports."""

import pickle
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

import fitz
import networkx as nx
import numpy as np

import causal_rag
from causal_rag import CausalGraphRAG, CausalTriple


def _build_chain_embeddings() -> Tuple[nx.DiGraph, List[str], np.ndarray]:
    """Create a 4-node directed chain plus an isolated semantic distractor."""
    nodes = ["Root Cause", "Mechanism", "Symptom", "Distractor"]
    graph = nx.DiGraph()
    graph.add_edge("Root Cause", "Mechanism", weight=0.95, relation="causes")
    graph.add_edge("Mechanism", "Symptom", weight=0.95, relation="leads_to")
    graph.add_node("Distractor")

    embeddings = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],  # Root Cause (orthogonal to symptom query)
            [0.0, 1.0, 0.2, 0.0],  # Mechanism
            [1.0, 0.0, 0.0, 0.0],  # Symptom (matches query)
            [0.9, 0.0, 0.0, 0.4],  # Isolated Distractor (high cosine, no causal path)
        ],
        dtype=np.float64,
    )
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return graph, nodes, embeddings


class _StubExtractor:
    """Deterministic offline extractor returning fixed causal triples."""

    def extract_from_chunks(self, chunks, delay: float = 0.0):
        assert len(chunks) > 0
        return [
            CausalTriple(
                cause="Root Cause",
                effect="Mechanism",
                relation="causes",
                weight=0.95,
            ),
            CausalTriple(
                cause="Mechanism",
                effect="Symptom",
                relation="leads_to",
                weight=0.95,
            ),
        ]


def _stub_encoder(texts):
    mapping = {
        "Why did the symptom occur?": np.array([1.0, 0.0, 0.0, 0.0]),
        "Root Cause": np.array([0.0, 0.0, 1.0, 0.0]),
        "Mechanism": np.array([0.0, 1.0, 0.2, 0.0]),
        "Symptom": np.array([1.0, 0.0, 0.0, 0.0]),
    }
    if isinstance(texts, str):
        vec = mapping.get(texts, np.array([0.0, 0.0, 0.0, 1.0]))
        return vec / np.linalg.norm(vec)
    arr = np.vstack([mapping.get(t, np.array([0.0, 0.0, 0.0, 1.0])) for t in texts])
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class TestCausalGraphRAGFacade(unittest.TestCase):
    """Test suite covering CausalGraphRAG initialization, querying, context building, and lazy exports."""

    def test_query_conservation_and_distractor_isolation(self):
        """Verify linear backward diffusion concentrates mass on causal chain and isolates distractors."""
        graph, nodes, embeddings = _build_chain_embeddings()
        rag = CausalGraphRAG(
            graph=graph,
            node_embeddings=embeddings,
            node_names=nodes,
            encoder=_stub_encoder,
            t_max=4.0,
            steps=60,
        )

        sol = rag.query("Why did the symptom occur?", top_seeds=1, temperature=0.1)
        self.assertLess(sol.max_conservation_error, 1e-10)

        distractor_idx = rag.node_to_id["Distractor"]
        root_idx = rag.node_to_id["Root Cause"]
        self.assertAlmostEqual(float(sol.energy[distractor_idx]), 0.0, places=12)
        self.assertGreater(float(sol.energy[root_idx]), 0.0)

        context = rag.build_context(sol, top_k=4, max_edges=4)
        self.assertIn("Root Cause", context)
        self.assertIn("Mechanism", context)
        self.assertIn("Symptom", context)

    def test_query_neural_returns_solution(self):
        """Verify Neural Graph ODE path returns a valid NeuralODESolution."""
        graph, nodes, embeddings = _build_chain_embeddings()
        rag = CausalGraphRAG(
            graph=graph,
            node_embeddings=embeddings,
            node_names=nodes,
            encoder=_stub_encoder,
            t_max=1.0,
            steps=10,
        )
        sol = rag.query_neural(np.array([1.0, 0.0, 0.0, 0.0]), top_seeds=1, steps=10)
        self.assertEqual(sol.num_nodes, 4)
        top = sol.top_nodes(4)
        self.assertEqual(len(top), 4)
        self.assertGreater(top[0][1], 0.0)

    def test_validation_errors(self):
        """Verify explicit ValueErrors and FileNotFoundError for invalid inputs."""
        graph, nodes, embeddings = _build_chain_embeddings()

        rag_no_encoder = CausalGraphRAG(graph=graph, node_embeddings=embeddings, node_names=nodes)
        with self.assertRaises(ValueError):
            rag_no_encoder.query("text query without encoder")
        with self.assertRaises(ValueError):
            rag_no_encoder.query_neural("text query without encoder")

        rag_no_embs = CausalGraphRAG(graph=graph, node_embeddings=None, node_names=nodes)
        with self.assertRaises(ValueError):
            rag_no_embs.query(np.array([1.0, 0.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            rag_no_embs.query_neural(np.array([1.0, 0.0, 0.0, 0.0]))

        with self.assertRaises(FileNotFoundError):
            CausalGraphRAG.from_cache("nonexistent_cache_12345.pkl")

    def test_from_cache_roundtrip(self):
        """Verify loading CausalGraphRAG from a serialized pickle cache."""
        graph, nodes, embeddings = _build_chain_embeddings()
        payload = {
            "G_paper": graph,
            "node_list": nodes,
            "node_embeddings": embeddings,
            "raw_triples": [{"cause": "Root Cause", "effect": "Mechanism", "relation": "causes"}],
            "entity_map": {"root cause": "Root Cause"},
        }

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "test_cache.pkl"
            with open(cache_path, "wb") as f:
                pickle.dump(payload, f)

            rag = CausalGraphRAG.from_cache(cache_path)
            self.assertEqual(rag.num_nodes, 4)
            sol = rag.query(np.array([1.0, 0.0, 0.0, 0.0]), top_seeds=1)
            self.assertLess(sol.max_conservation_error, 1e-10)

    def test_from_pdf_offline_pipeline(self):
        """Verify end-to-end from_pdf orchestration with PyMuPDF and stubbed extractor/encoder."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "synthetic.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text(
                (50, 72),
                "Root Cause Analysis Overview\n"
                "Root Cause leads to Mechanism, which causes Symptom under heavy load in distributed systems. "
                "When traffic spikes unexpectedly across multiple nodes, queue backpressure builds up slowly, "
                "causing thread starvation and timeout propagation across upstream gateways until the entire "
                "request pipeline stalls and triggers observable service degradation alerts for operators.\n",
            )
            doc.save(str(pdf_path))
            doc.close()

            rag = CausalGraphRAG.from_pdf(
                pdf_path=pdf_path,
                engine="pymupdf",
                output_dir=tmp_path / "parsed",
                save_artifacts=False,
                extractor=_StubExtractor(),  # type: ignore[arg-type]
                encoder=_stub_encoder,
                delay=0.0,
                steps=25,
            )
            self.assertEqual(rag.num_nodes, 3)
            sol = rag.query("Why did the symptom occur?", top_seeds=1)
            self.assertLess(sol.max_conservation_error, 1e-10)
            self.assertIn("Root Cause", [name for name, _, _ in sol.top_nodes(3)])

    def test_lazy_visualizer_exports(self):
        """Verify lazy __getattr__ and __dir__ compatibility for visualizer symbols."""
        for name in (
            "generate_all_paper_figures",
            "plot_diffusion_dynamics",
            "plot_laplacian_spectrum",
            "plot_ragas_evaluation_radar",
            "plot_retrieval_benchmark_comparison",
            "save_figure_bundle",
        ):
            self.assertIn(name, causal_rag.__all__)
            self.assertIn(name, dir(causal_rag))
            self.assertTrue(callable(getattr(causal_rag, name)))

        with self.assertRaises(AttributeError):
            _ = getattr(causal_rag, "nonexistent_attribute_xyz")


if __name__ == "__main__":
    unittest.main()
