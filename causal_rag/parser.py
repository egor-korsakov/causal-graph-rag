"""Universal PDF parsing and contextual chunking module for Causal Graph RAG.

This module provides universal parsing for arbitrary technical and scientific PDFs,
supporting MinerU 4.0 (SOTA layout-aware markdown, tables, and LaTeX formula extraction)
with an automatic PyMuPDF (fitz) fallback.
Includes:
1. Automatic artifact saving (markdown, figures, and middle-json) for defect inspection.
2. Contextual / Structure-Aware Chunking preserving document hierarchy breadcrumbs,
   preventing causal assertion fractures across tables, formulas, and boundaries.
3. Legacy sliding-window boundary-crossing chunking for baseline compatibility.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

ParserEngine = Literal["auto", "mineru", "pymupdf", "fitz"]
ChunkingMode = Literal["contextual", "sliding_window"]

DEFAULT_STOP_PATTERNS: Sequence[str] = (
    r"^#*\s*references\b",
    r"^#*\s*bibliography\b",
    r"^#*\s*список литературы\b",
    r"^#*\s*литература\b",
)


@dataclass
class ParsedDocument:
    """Rich container storing parsed document text, contextual chunks, and inspection artifacts."""

    full_text: str
    chunks: List[str]
    output_dir: Optional[Path] = None
    images: List[Path] = field(default_factory=list)
    markdown_path: Optional[Path] = None
    engine_used: str = "mineru"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert document metadata to dictionary."""
        return {
            "num_chunks": len(self.chunks),
            "output_dir": str(self.output_dir) if self.output_dir else None,
            "num_images": len(self.images),
            "markdown_path": str(self.markdown_path) if self.markdown_path else None,
            "engine_used": self.engine_used,
            "metadata": self.metadata,
        }


def _truncate_at_references(text: str, patterns: Sequence[str]) -> str:
    """Truncate text at the first occurrence of a bibliography/references section heading."""
    compiled = [re.compile(pat, re.IGNORECASE) for pat in patterns]
    lines = text.split("\n")
    clean_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped and any(p.match(stripped) for p in compiled):
            break
        clean_lines.append(line)

    return "\n".join(clean_lines).strip()


def extract_text_mineru(
    pdf_path: Union[str, Path],
    stop_patterns: Optional[Sequence[str]] = None,
    tier: str = "standard",
    ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
    image_analysis: bool = True,
    output_dir: Optional[Union[str, Path]] = None,
    save_artifacts: bool = False,
) -> tuple[str, Optional[Path], List[Path]]:
    """Extract structured layout-aware markdown text using MinerU 4.0.

    Parameters
    ----------
    pdf_path : str or Path
        Path to target PDF document.
    stop_patterns : Sequence[str], optional
        Regex patterns matching references or bibliography headings.
    tier : str, default='standard'
        MinerU 4.0 tier ('standard', 'basic', 'flash', 'advanced').
    ocr_mode : Literal['auto', 'txt', 'ocr'], default='auto'
        OCR extraction mode.
    image_analysis : bool, default=True
        Whether to perform layout visual analysis.
    output_dir : str or Path, optional
        Directory where markdown and extracted images will be persisted for defect inspection.
    save_artifacts : bool, default=False
        Whether to automatically save artifacts even if output_dir is not explicitly given.

    Returns
    -------
    tuple[str, Optional[Path], List[Path]]
        Tuple of (clean_markdown_text, output_directory, list_of_image_paths).
    """
    import mineru

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF document not found: {path.resolve()}")

    parse_result = mineru.parse(
        str(path),
        tier=tier,
        ocr_mode=ocr_mode,
        image_analysis=image_analysis,
    )

    markdown_text = (
        parse_result.markdown()
        if callable(parse_result.markdown)
        else str(parse_result.markdown)
    )

    patterns = stop_patterns if stop_patterns is not None else DEFAULT_STOP_PATTERNS
    clean_markdown = _truncate_at_references(markdown_text, patterns)

    # Persist artifacts if requested
    persisted_dir: Optional[Path] = None
    persisted_images: List[Path] = []

    if save_artifacts or output_dir is not None:
        target_dir = Path(output_dir) if output_dir is not None else Path("parsed_output") / path.stem
        target_dir.mkdir(parents=True, exist_ok=True)
        persisted_dir = target_dir

        try:
            from mineru.parser.writer import FileBasedDataWriter

            writer = FileBasedDataWriter(str(target_dir))
            parse_result.save(writer)
        except Exception:
            # Fallback direct saving
            (target_dir / "markdown.md").write_text(clean_markdown, encoding="utf-8")

        # Gather saved images
        img_dir = target_dir / "images"
        if img_dir.is_dir():
            persisted_images = [
                p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            ]

    return clean_markdown, persisted_dir, persisted_images


def extract_text_pymupdf(
    pdf_path: Union[str, Path],
    stop_patterns: Optional[Sequence[str]] = None,
    min_paragraph_length: int = 20,
    output_dir: Optional[Union[str, Path]] = None,
    save_artifacts: bool = False,
) -> tuple[str, Optional[Path], List[Path]]:
    """Extract connected text using PyMuPDF (fitz) without references.

    Parameters
    ----------
    pdf_path : str or Path
        Path to the PDF file.
    stop_patterns : Sequence[str], optional
        Regex patterns marking the start of references or bibliography.
    min_paragraph_length : int, default=20
        Minimum character length of paragraphs to retain.
    output_dir : str or Path, optional
        Target directory to save markdown and extracted page images.
    save_artifacts : bool, default=False
        Whether to save artifacts to disk.

    Returns
    -------
    tuple[str, Optional[Path], List[Path]]
        Tuple of (clean_text, output_dir, list_of_image_paths).
    """
    import fitz

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF document not found: {path.resolve()}")

    patterns = stop_patterns if stop_patterns is not None else DEFAULT_STOP_PATTERNS
    compiled_patterns = [re.compile(pat, re.IGNORECASE) for pat in patterns]

    full_text_parts: List[str] = []
    doc = fitz.open(str(path))
    persisted_dir: Optional[Path] = None
    persisted_images: List[Path] = []

    if save_artifacts or output_dir is not None:
        target_dir = Path(output_dir) if output_dir is not None else Path("parsed_output") / path.stem
        target_dir.mkdir(parents=True, exist_ok=True)
        persisted_dir = target_dir

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text")

            # Remove soft linebreaks inside sentences
            cleaned_text = re.sub(r"\n(?=[a-zа-я])", " ", page_text)
            cleaned_text = re.sub(r"arXiv:\S+", "", cleaned_text)

            lines = cleaned_text.split("\n")
            doc_body_lines: List[str] = []
            stop_found = False

            for line in lines:
                stripped = line.strip()
                if stripped and any(pat.match(stripped) for pat in compiled_patterns):
                    stop_found = True
                    break
                doc_body_lines.append(line)

            page_body = " ".join(" ".join(doc_body_lines).split())
            if len(page_body) >= min_paragraph_length:
                full_text_parts.append(page_body)

            # Extract embedded images if artifacts enabled
            if persisted_dir is not None:
                img_dir = persisted_dir / "images"
                for img_idx, img_info in enumerate(page.get_images(full=True)):
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        img_bytes = base_image["image"]
                        img_ext = base_image["ext"]
                        img_dir.mkdir(parents=True, exist_ok=True)
                        img_file = img_dir / f"page_{page_num + 1}_img_{img_idx + 1}.{img_ext}"
                        img_file.write_bytes(img_bytes)
                        persisted_images.append(img_file)
                    except Exception:
                        pass

            if stop_found:
                break
    finally:
        doc.close()

    full_text = "\n\n".join(full_text_parts)

    if persisted_dir is not None:
        (persisted_dir / "markdown.md").write_text(full_text, encoding="utf-8")

    return full_text, persisted_dir, persisted_images


def extract_full_text_without_references(
    pdf_path: Union[str, Path],
    stop_patterns: Optional[Sequence[str]] = None,
    engine: ParserEngine = "auto",
    tier: str = "standard",
    ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
    image_analysis: bool = True,
    min_paragraph_length: int = 20,
    output_dir: Optional[Union[str, Path]] = None,
    save_artifacts: bool = False,
) -> tuple[str, str, Optional[Path], List[Path]]:
    """Universally extract clean document text from any arbitrary PDF without references.

    Supports MinerU 4.0 as SOTA document layout engine, with PyMuPDF fallback.

    Parameters
    ----------
    pdf_path : str or Path
        Path to the PDF file.
    stop_patterns : Sequence[str], optional
        Regex patterns marking bibliography headings.
    engine : ParserEngine, default='auto'
        Engine: 'auto', 'mineru', or 'pymupdf' / 'fitz'.
    tier : str, default='standard'
        MinerU 4.0 processing tier.
    ocr_mode : Literal['auto', 'txt', 'ocr'], default='auto'
        MinerU OCR mode.
    image_analysis : bool, default=True
        MinerU image analysis toggle.
    min_paragraph_length : int, default=20
        PyMuPDF paragraph filtering threshold.
    output_dir : str or Path, optional
        Target directory to preserve markdown and images for inspection.
    save_artifacts : bool, default=False
        Whether to save parsed artifacts.

    Returns
    -------
    tuple[str, str, Optional[Path], List[Path]]
        Tuple of (clean_text, engine_used, output_dir, images_list).
    """
    selected_engine = engine.lower()
    if selected_engine == "auto":
        env_engine = os.getenv("PDF_PARSER_ENGINE", "").lower()
        if env_engine in ("mineru", "pymupdf", "fitz"):
            selected_engine = env_engine

    if selected_engine in ("mineru", "auto"):
        try:
            text, out_d, imgs = extract_text_mineru(
                pdf_path=pdf_path,
                stop_patterns=stop_patterns,
                tier=tier,
                ocr_mode=ocr_mode,
                image_analysis=image_analysis,
                output_dir=output_dir,
                save_artifacts=save_artifacts,
            )
            return text, "mineru", out_d, imgs
        except Exception as e:
            if selected_engine == "mineru":
                raise RuntimeError(f"MinerU 4.0 parsing failed for {pdf_path}: {e}") from e
            # Log fallback to PyMuPDF
            text, out_d, imgs = extract_text_pymupdf(
                pdf_path=pdf_path,
                stop_patterns=stop_patterns,
                min_paragraph_length=min_paragraph_length,
                output_dir=output_dir,
                save_artifacts=save_artifacts,
            )
            return text, "pymupdf", out_d, imgs

    text, out_d, imgs = extract_text_pymupdf(
        pdf_path=pdf_path,
        stop_patterns=stop_patterns,
        min_paragraph_length=min_paragraph_length,
        output_dir=output_dir,
        save_artifacts=save_artifacts,
    )
    return text, "pymupdf", out_d, imgs


def create_contextual_chunks(
    markdown_text: str,
    target_chunk_size: int = 220,
    max_chunk_size: int = 350,
    min_chunk_size: int = 40,
    doc_title: Optional[str] = None,
) -> List[str]:
    """Segment markdown text into contextual chunks with section breadcrumbs.

    Contextual chunking maintains the structural hierarchy of the document (headers,
    sections, subsections). Each chunk is prefixed with contextual breadcrumbs
    `[Context: Document > Section > Subsection]`, anchoring the text semantically
    for LLM causal extraction and embedding models without slicing tables, formulas,
    or sentences in half.

    Parameters
    ----------
    markdown_text : str
        Clean markdown text (e.g., from MinerU 4.0).
    target_chunk_size : int, default=220
        Target word count per chunk.
    max_chunk_size : int, default=350
        Maximum allowed word count before paragraph-level splitting occurs.
    min_chunk_size : int, default=40
        Minimum word count required for trailing sub-chunks.
    doc_title : str, optional
        Global document title to anchor top-level breadcrumbs.

    Returns
    -------
    List[str]
        List of contextual, structure-preserved text chunks.
    """
    if not markdown_text or not markdown_text.strip():
        return []

    lines = markdown_text.split("\n")
    header_regex = re.compile(r"^(#{1,6})\s+(.+)$")

    # Stack of (header_level, header_title)
    headers_stack: List[tuple[int, str]] = []
    if doc_title:
        headers_stack.append((0, doc_title.strip()))

    chunks: List[str] = []

    def get_breadcrumb() -> str:
        if not headers_stack:
            return "Document Body"
        return " > ".join([title for _, title in headers_stack])

    # Group lines into semantic blocks (headers, tables, math, paragraphs)
    blocks: List[tuple[str, str]] = []  # List of (block_type, content)
    curr_lines: List[str] = []
    in_code_block = False
    in_math_block = False
    in_table_block = False

    def flush_curr_lines(block_type: str = "paragraph"):
        nonlocal curr_lines
        if curr_lines:
            text = "\n".join(curr_lines).strip()
            if text:
                blocks.append((block_type, text))
            curr_lines = []

    for line in lines:
        stripped = line.strip()

        # Check code fence
        if stripped.startswith("```"):
            if in_code_block:
                curr_lines.append(line)
                flush_curr_lines("code")
                in_code_block = False
                continue
            else:
                flush_curr_lines()
                in_code_block = True
                curr_lines.append(line)
                continue

        if in_code_block:
            curr_lines.append(line)
            continue

        # Check math fence ($$ or \[)
        if stripped.startswith("$$") or stripped.startswith("\\["):
            if in_math_block:
                curr_lines.append(line)
                flush_curr_lines("math")
                in_math_block = False
                continue
            else:
                flush_curr_lines()
                in_math_block = True
                curr_lines.append(line)
                continue

        if in_math_block:
            curr_lines.append(line)
            continue

        # Check table line
        if stripped.startswith("|") and stripped.endswith("|"):
            if not in_table_block:
                flush_curr_lines()
                in_table_block = True
            curr_lines.append(line)
            continue
        elif in_table_block:
            flush_curr_lines("table")
            in_table_block = False

        # Check heading
        h_match = header_regex.match(stripped)
        if h_match:
            flush_curr_lines()
            blocks.append(("heading", stripped))
            continue

        # Empty line separates paragraphs
        if not stripped:
            flush_curr_lines()
            continue

        curr_lines.append(line)

    flush_curr_lines()

    # Process blocks with breadcrumbs
    current_chunk_units: List[str] = []
    current_word_count = 0

    def finalize_chunk():
        nonlocal current_chunk_units, current_word_count
        if current_chunk_units:
            content = "\n\n".join(current_chunk_units).strip()
            breadcrumb = get_breadcrumb()
            formatted_chunk = f"[Context: {breadcrumb}]\n\n{content}"
            chunks.append(formatted_chunk)
            current_chunk_units = []
            current_word_count = 0

    for b_type, b_content in blocks:
        if b_type == "heading":
            # If changing sections and content was accumulated, finalize it under previous section's breadcrumb
            if current_chunk_units:
                finalize_chunk()

            # Update header stack
            h_match = header_regex.match(b_content)
            if h_match:
                level = len(h_match.group(1))
                title = h_match.group(2).strip()
                while headers_stack and headers_stack[-1][0] >= level:
                    headers_stack.pop()
                headers_stack.append((level, title))
            continue

        unit_words = len(b_content.split())

        # If adding this unit exceeds target size and we already have content
        if current_word_count + unit_words > target_chunk_size and current_chunk_units:
            finalize_chunk()

        # If unit itself is larger than max_chunk_size and is regular text, split by sentences
        if unit_words > max_chunk_size and b_type == "paragraph":
            sentences = re.split(r"(?<=[.!?])\s+", b_content)
            sub_sent_units: List[str] = []
            sub_words = 0

            for sent in sentences:
                sent_w = len(sent.split())
                if sub_words + sent_w > target_chunk_size and sub_sent_units:
                    content = " ".join(sub_sent_units).strip()
                    breadcrumb = get_breadcrumb()
                    chunks.append(f"[Context: {breadcrumb}]\n\n{content}")
                    sub_sent_units = []
                    sub_words = 0
                sub_sent_units.append(sent)
                sub_words += sent_w

            if sub_sent_units:
                content = " ".join(sub_sent_units).strip()
                breadcrumb = get_breadcrumb()
                chunks.append(f"[Context: {breadcrumb}]\n\n{content}")
            continue

        current_chunk_units.append(b_content)
        current_word_count += unit_words

    finalize_chunk()
    return chunks


class ContextualChunker:
    """Class wrapper for hierarchical contextual chunking."""

    def __init__(
        self,
        target_chunk_size: int = 220,
        max_chunk_size: int = 350,
        min_chunk_size: int = 40,
        doc_title: Optional[str] = None,
    ) -> None:
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.doc_title = doc_title

    def chunk(self, text: str, doc_title: Optional[str] = None) -> List[str]:
        """Produce contextual chunks with section breadcrumbs."""
        title = doc_title or self.doc_title
        return create_contextual_chunks(
            markdown_text=text,
            target_chunk_size=self.target_chunk_size,
            max_chunk_size=self.max_chunk_size,
            min_chunk_size=self.min_chunk_size,
            doc_title=title,
        )


def create_sliding_window_chunks(
    text: str,
    window_size: int = 220,
    overlap: int = 60,
    min_tail_size: int = 40,
) -> List[str]:
    """Split text into overlapping chunks to avoid causal boundary loss.

    Under sliding-window chunking, two consecutive chunks share `overlap` words.
    Any inter-sentence causal relation u -> v spanning fewer than `overlap` words
    is guaranteed to be contained entirely within at least one chunk.

    Parameters
    ----------
    text : str
        Clean input text.
    window_size : int, default=220
        Window size measured in word tokens (~200-250 words is optimal for LLM extraction).
    overlap : int, default=60
        Number of overlapping words between consecutive chunks.
    min_tail_size : int, default=40
        Minimum word count required for the trailing chunk to be preserved.

    Returns
    -------
    List[str]
        List of overlapping text chunks.
    """
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if overlap >= window_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly less than window_size ({window_size})"
        )
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")

    words = text.split()
    if not words:
        return []

    stride = window_size - overlap
    chunks: List[str] = []

    for i in range(0, len(words), stride):
        chunk_words = words[i : i + window_size]
        if len(chunk_words) >= min_tail_size or not chunks:
            chunks.append(" ".join(chunk_words))
        if i + window_size >= len(words):
            break

    return chunks


class PDFParser:
    """Universal high-level document parser converting arbitrary PDFs into structured causal chunks."""

    def __init__(
        self,
        engine: ParserEngine = "auto",
        chunking_mode: ChunkingMode = "contextual",
        output_dir: Optional[Union[str, Path]] = None,
        save_artifacts: bool = True,
        target_chunk_size: int = 220,
        max_chunk_size: int = 350,
        window_size: int = 220,
        overlap: int = 60,
        min_tail_size: int = 40,
        stop_patterns: Optional[Sequence[str]] = None,
        tier: str = "standard",
        ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
        image_analysis: bool = True,
    ) -> None:
        """Initialize PDFParser.

        Parameters
        ----------
        engine : ParserEngine, default='auto'
            Parsing engine: 'auto', 'mineru' (MinerU 4.0), or 'pymupdf'.
        chunking_mode : ChunkingMode, default='contextual'
            Chunking algorithm: 'contextual' (hierarchy breadcrumbs) or 'sliding_window'.
        output_dir : str or Path, optional
            Directory to persist markdown and images for defect inspection.
        save_artifacts : bool, default=True
            Whether to save parsed artifacts for visual inspection.
        target_chunk_size : int, default=220
            Target words per chunk in contextual mode.
        max_chunk_size : int, default=350
            Maximum words per chunk in contextual mode.
        window_size : int, default=220
            Sliding window size in words.
        overlap : int, default=60
            Sliding window overlap in words.
        min_tail_size : int, default=40
            Minimum trailing chunk words.
        stop_patterns : Sequence[str], optional
            Regex patterns for bibliography cut-off.
        tier : str, default='standard'
            MinerU 4.0 tier.
        ocr_mode : Literal['auto', 'txt', 'ocr'], default='auto'
            OCR strategy.
        image_analysis : bool, default=True
            Visual layout analysis toggle.
        """
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        env_engine = os.getenv("PDF_PARSER_ENGINE")
        self.engine = engine if engine != "auto" or not env_engine else env_engine  # type: ignore
        self.chunking_mode = os.getenv("CHUNKING_MODE", chunking_mode)  # type: ignore
        self.output_dir = output_dir or os.getenv("PARSER_OUTPUT_DIR")
        self.save_artifacts = save_artifacts
        self.target_chunk_size = int(os.getenv("PARSER_TARGET_CHUNK_SIZE", target_chunk_size))
        self.max_chunk_size = int(os.getenv("PARSER_MAX_CHUNK_SIZE", max_chunk_size))
        self.window_size = int(os.getenv("PARSER_WINDOW_SIZE", window_size))
        self.overlap = int(os.getenv("PARSER_OVERLAP", overlap))
        self.min_tail_size = int(os.getenv("PARSER_MIN_TAIL_SIZE", min_tail_size))
        self.stop_patterns = stop_patterns
        self.tier = tier
        self.ocr_mode = ocr_mode
        self.image_analysis = image_analysis

    def extract_text(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> str:
        """Extract continuous text or markdown body from a PDF document."""
        out_d = output_dir or self.output_dir
        text, _, _, _ = extract_full_text_without_references(
            pdf_path=pdf_path,
            stop_patterns=self.stop_patterns,
            engine=self.engine,
            tier=self.tier,
            ocr_mode=self.ocr_mode,
            image_analysis=self.image_analysis,
            output_dir=out_d,
            save_artifacts=self.save_artifacts,
        )
        return text

    def parse_document(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        doc_title: Optional[str] = None,
    ) -> ParsedDocument:
        """Parse PDF document and return rich ParsedDocument with artifacts and chunks."""
        path = Path(pdf_path)
        out_d = output_dir or self.output_dir
        title = doc_title or path.stem

        full_text, engine_used, actual_out_dir, images = extract_full_text_without_references(
            pdf_path=path,
            stop_patterns=self.stop_patterns,
            engine=self.engine,
            tier=self.tier,
            ocr_mode=self.ocr_mode,
            image_analysis=self.image_analysis,
            output_dir=out_d,
            save_artifacts=self.save_artifacts,
        )

        if self.chunking_mode == "contextual":
            chunks = create_contextual_chunks(
                markdown_text=full_text,
                target_chunk_size=self.target_chunk_size,
                max_chunk_size=self.max_chunk_size,
                min_chunk_size=self.min_tail_size,
                doc_title=title,
            )
        else:
            chunks = create_sliding_window_chunks(
                text=full_text,
                window_size=self.window_size,
                overlap=self.overlap,
                min_tail_size=self.min_tail_size,
            )

        md_path = (actual_out_dir / "markdown.md") if actual_out_dir else None

        return ParsedDocument(
            full_text=full_text,
            chunks=chunks,
            output_dir=actual_out_dir,
            images=images,
            markdown_path=md_path,
            engine_used=engine_used,
            metadata={"pdf_path": str(path.resolve()), "chunking_mode": self.chunking_mode},
        )

    def parse(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> List[str]:
        """Extract text and segment it into structured chunks using configured chunking mode."""
        doc = self.parse_document(pdf_path, output_dir=output_dir)
        return doc.chunks
