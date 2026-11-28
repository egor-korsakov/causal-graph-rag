"""Unit tests for PDF text parser, chunking, and LLM extraction utilities."""

import unittest
import networkx as nx

from causal_rag.parser import create_sliding_window_chunks
from causal_rag.extractor import (
    CausalTriple,
    clean_json_string,
    normalize_entity_name,
    EntityResolver,
    build_causal_graph,
)


class TestParserAndExtractor(unittest.TestCase):
    """Test suite for text chunking, JSON cleaning, entity resolution, and graph construction."""

    def test_sliding_window_chunking(self):
        """Verify window sizes, overlaps, and strides for text chunking."""
        words = [f"word{i}" for i in range(100)]
        text = " ".join(words)

        chunks = create_sliding_window_chunks(text, window_size=30, overlap=10, min_tail_size=10)
        self.assertGreater(len(chunks), 1)

        # Check first chunk length
        first_chunk_words = chunks[0].split()
        self.assertEqual(len(first_chunk_words), 30)

        # Check overlap between first and second chunk
        second_chunk_words = chunks[1].split()
        shared_words = set(first_chunk_words).intersection(second_chunk_words)
        self.assertEqual(len(shared_words), 10)

    def test_chunking_invalid_parameters(self):
        """Verify ValueError on invalid chunking window or overlap."""
        with self.assertRaises(ValueError):
            create_sliding_window_chunks("hello world", window_size=10, overlap=10)
        with self.assertRaises(ValueError):
            create_sliding_window_chunks("hello world", window_size=-5, overlap=0)

    def test_clean_json_string(self):
        """Verify JSON parsing and extraction from markdown codeblocks and text."""
        raw_markdown = """Here is the result:
```json
{
  "relations": [
    {"cause": "A", "effect": "B", "weight": 0.9}
  ]
}
```
Hope this helps!"""
        cleaned = clean_json_string(raw_markdown)
        self.assertTrue(cleaned.startswith("{"))
        self.assertTrue(cleaned.endswith("}"))
        self.assertIn('"relations"', cleaned)

        # Test empty input
        self.assertEqual(clean_json_string(""), "")

    def test_normalize_entity_name(self):
        """Verify punctuation removal and canonical whitespace normalization."""
        raw = "  'Self-Attention Mechanism,'  "
        clean = normalize_entity_name(raw)
        self.assertEqual(clean, "Self-Attention Mechanism")

    def test_entity_resolver_and_graph_builder(self):
        """Verify synonym resolution and directed graph construction."""
        triples = [
            CausalTriple(cause="Multi-Head Attention", effect="Transformer Model", weight=0.95),
            CausalTriple(cause="Multi-Head Attention Mechanism", effect="Transformer Model", weight=0.90),
            CausalTriple(cause="Positional Encoding", effect="Transformer Model", weight=0.85),
        ]

        resolver = EntityResolver(threshold=0.5)
        resolved_triples, entity_map = resolver.resolve(triples)

        # Should merge Multi-Head Attention Mechanism with Multi-Head Attention
        graph = build_causal_graph(resolved_triples, entity_map)
        self.assertIsInstance(graph, nx.DiGraph)
        self.assertTrue(graph.has_edge("Multi-Head Attention", "Transformer Model"))
        self.assertEqual(graph["Multi-Head Attention"]["Transformer Model"]["weight"], 0.95)

    def test_pdf_parser_engines(self):
        """Verify universal PDFParser with PyMuPDF and MinerU 4.0 inside an isolated temp dir."""
        import tempfile
        import fitz
        from pathlib import Path
        from causal_rag.parser import PDFParser

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_pdf = tmp_path / "test_mineru_temp.pdf"
            out_pymupdf = tmp_path / "out_pymupdf"
            out_mineru = tmp_path / "out_mineru"

            doc = fitz.open()
            page = doc.new_page()
            page.insert_text(
                (50, 72),
                "Self-Attention mechanism is the primary cause of speedup.\n"
                "This leads to parallel execution across all positions.\n\n"
                "References\n[1] Vaswani et al. 2017."
            )
            doc.save(str(test_pdf))
            doc.close()

            # 1. Test PyMuPDF engine
            parser_pymupdf = PDFParser(
                engine="pymupdf",
                output_dir=out_pymupdf,
                save_artifacts=False,
                window_size=50,
                overlap=10,
            )
            text_pymupdf = parser_pymupdf.extract_text(test_pdf)
            self.assertIn("Self-Attention mechanism", text_pymupdf)
            self.assertNotIn("Vaswani et al", text_pymupdf)  # References truncated

            # 2. Test MinerU 4.0 engine
            parser_mineru = PDFParser(
                engine="mineru",
                tier="standard",
                output_dir=out_mineru,
                save_artifacts=False,
                window_size=50,
                overlap=10,
            )
            chunks_mineru = parser_mineru.parse(test_pdf)
            self.assertGreater(len(chunks_mineru), 0)
            self.assertIn("Self-Attention", chunks_mineru[0])
            self.assertNotIn("Vaswani", chunks_mineru[0])

    def test_contextual_chunking_hierarchy_and_breadcrumbs(self):
        """Verify markdown section hierarchy tracking, breadcrumbs, and atomic table preservation."""
        from causal_rag.parser import create_contextual_chunks, ContextualChunker

        markdown_doc = r"""# Transformer Architecture
In this paper, we propose the Transformer.

## 3 Model Architecture
The Transformer follows an overall encoder-decoder architecture.

### 3.1 Encoder and Decoder Stacks
The encoder is composed of a stack of N = 6 identical layers.
Each layer has two sub-layers: multi-head self-attention and position-wise feed-forward.

| Layer | Parameters | FLOPs |
| :--- | :--- | :--- |
| Attention | 10M | 20M |
| FFN | 15M | 30M |

### 3.2 Attention Mechanism
An attention function can be described as mapping a query and a set of key-value pairs to an output.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Multi-head attention allows the model to jointly attend to information from different representation subspaces.
"""
        chunks = create_contextual_chunks(markdown_doc, target_chunk_size=70, max_chunk_size=120)
        self.assertGreater(len(chunks), 1)

        # First chunk should have top-level context
        self.assertIn("[Context: Transformer Architecture", chunks[0])

        # Find chunk for subsection 3.1
        chunk_31 = next((c for c in chunks if "Encoder and Decoder Stacks" in c), None)
        self.assertIsNotNone(chunk_31)
        self.assertIn("[Context: Transformer Architecture > 3 Model Architecture > 3.1 Encoder and Decoder Stacks]", chunk_31)

        # Verify table is preserved atomically inside chunk_31
        self.assertIn("| Layer | Parameters | FLOPs |", chunk_31)

        # Find chunk for subsection 3.2
        chunk_32 = next((c for c in chunks if "Attention Mechanism" in c or "Attention}(Q" in c), None)
        self.assertIsNotNone(chunk_32)
        self.assertIn("3.2 Attention Mechanism", chunk_32)
        self.assertIn(r"\text{Attention}(Q, K, V)", chunk_32)

        # Test ContextualChunker class
        chunker = ContextualChunker(target_chunk_size=50)
        c_list = chunker.chunk(markdown_doc, doc_title="MyPaper")
        self.assertIn("[Context: MyPaper", c_list[0])

    def test_artifact_preservation_and_inspection(self):
        """Verify that parsed markdown and images are persisted to disk for defect inspection."""
        import fitz
        import tempfile
        import shutil
        from pathlib import Path
        from causal_rag.parser import PDFParser, ParsedDocument

        temp_dir = Path(tempfile.mkdtemp())
        test_pdf = temp_dir / "sample_doc.pdf"
        out_artifacts = temp_dir / "parsed_artifacts"

        try:
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((50, 72), "Root cause is mechanical fatigue.\nEffect is bearing seizure.")
            doc.save(str(test_pdf))
            doc.close()

            parser = PDFParser(engine="pymupdf", output_dir=out_artifacts, save_artifacts=True)
            parsed_doc = parser.parse_document(test_pdf)

            self.assertIsInstance(parsed_doc, ParsedDocument)
            self.assertGreater(len(parsed_doc.chunks), 0)
            self.assertTrue(out_artifacts.exists())
            self.assertTrue((out_artifacts / "markdown.md").exists())
            content = (out_artifacts / "markdown.md").read_text(encoding="utf-8")
            self.assertIn("mechanical fatigue", content)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

