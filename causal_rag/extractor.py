"""LLM-based Causal Relation Extraction and Entity Resolution module.

This module extracts directed cause-effect triples from textual chunks using
an OpenAI-compatible LLM endpoint (Ollama, vLLM, OpenAI, etc.), resolves synonymous
entities via embedding clustering, and constructs a directed causal graph.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np


DEFAULT_EXTRACTION_PROMPT = """You are a leading AI researcher and causal inference specialist.
Your task is to extract a directed causal knowledge graph from the given text passage.
For every mechanism, design choice, or concept, identify what direct effect, consequence,
advantage, or outcome it leads to.

IMPORTANT RULES:
1. Use complete canonical concept names (e.g., use 'Multi-Head Attention mechanism', not 'attention mech').
2. When the text explains architectural or causal components (e.g., 'Transformer uses self-attention'),
   explicitly capture the relation:
   cause: 'Self-Attention mechanism', effect: 'Transformer architecture', relation: 'is foundational component of', weight: 0.95
3. Assign a causal confidence weight between 0.1 and 1.0 (default 0.9).
4. Return ONLY a valid JSON object matching this schema:
{
  "relations": [
    {
      "cause": "full name of cause/component",
      "effect": "full name of effect/result",
      "weight": 0.9,
      "relation": "enables/causes/improves"
    }
  ]
}
"""


@dataclass
class CausalTriple:
    """Represents a directed causal relation: cause -> effect."""

    cause: str
    effect: str
    relation: str = "causes / leads to"
    weight: float = 0.9

    def to_dict(self) -> Dict[str, Any]:
        """Convert triple to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CausalTriple":
        """Instantiate a CausalTriple from a dictionary."""
        return cls(
            cause=str(data.get("cause", "")).strip(),
            effect=str(data.get("effect", "")).strip(),
            relation=str(data.get("relation", "causes / leads to")).strip(),
            weight=float(data.get("weight", 0.9)),
        )


def clean_json_string(text: str) -> str:
    """Extract and clean raw JSON content from LLM markdown output.

    Parameters
    ----------
    text : str
        Raw string output from LLM which might contain markdown codeblocks or prose.

    Returns
    -------
    str
        Extracted JSON substring or empty string if no valid JSON structure found.
    """
    if not text:
        return ""

    # Strip code block fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip("`").strip()

    # Search for matching outer curly brackets or square brackets
    obj_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if obj_match:
        return obj_match.group(0)

    arr_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if arr_match:
        return arr_match.group(0)

    return cleaned


def normalize_entity_name(name: str) -> str:
    """Normalize entity text by stripping punctuation and extraneous whitespace.

    Parameters
    ----------
    name : str
        Raw entity name.

    Returns
    -------
    str
        Cleaned canonical entity name.
    """
    name = re.sub(r"[\.\,\;\'\"]", "", name)
    return " ".join(name.split())


class EntityResolver:
    """Resolves and merges synonymous entity labels using semantic similarity."""

    def __init__(
        self,
        encoder: Optional[Callable[[List[str]], np.ndarray]] = None,
        threshold: float = 0.72,
        device: str = "auto",
    ) -> None:
        """Initialize EntityResolver.

        Parameters
        ----------
        encoder : Callable[[List[str]], np.ndarray], optional
            Embedding function mapping a list of strings to normalized 2D numpy array.
            If None, attempts to load SentenceTransformer('all-MiniLM-L6-v2') or falls back
            to lexical token-overlap similarity.
        threshold : float, default=0.72
            Cosine similarity threshold above which two entities are clustered.
        device : str, default='auto'
            Compute device ('auto', 'cuda', or 'cpu') for SentenceTransformer.
        """
        self.encoder = encoder
        self.threshold = threshold
        self.device = device
        self._sentence_transformer = None

    def _get_encoder(self) -> Callable[[List[str]], np.ndarray]:
        if self.encoder is not None:
            return self.encoder

        try:
            from sentence_transformers import SentenceTransformer

            if self._sentence_transformer is None:
                target_dev = self.device
                if target_dev == "auto":
                    try:
                        import torch
                        target_dev = "cuda" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        target_dev = "cpu"
                self._sentence_transformer = SentenceTransformer("all-MiniLM-L6-v2", device=target_dev)
            return lambda texts: self._sentence_transformer.encode(
                texts, normalize_embeddings=True
            )
        except ImportError:
            # Fallback encoder using character n-gram / token frequency vectors
            return self._fallback_ngram_encoder

    @staticmethod
    def _fallback_ngram_encoder(texts: List[str]) -> np.ndarray:
        """Fallback character/word bag-of-tokens representation for environments without PyTorch."""
        token_sets = [set(re.findall(r"\w+", t.lower())) for t in texts]
        all_vocab = sorted(list(set().union(*token_sets))) if token_sets else []
        vocab_map = {word: i for i, word in enumerate(all_vocab)}
        dim = max(len(all_vocab), 1)

        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t_set in enumerate(token_sets):
            for word in t_set:
                vecs[i, vocab_map[word]] = 1.0
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
        return vecs

    def resolve(
        self,
        triples: Sequence[Union[CausalTriple, Dict[str, Any]]],
        threshold: Optional[float] = None,
    ) -> Tuple[List[CausalTriple], Dict[str, str]]:
        """Cluster synonyms and rewrite triples with canonical entity names.

        Parameters
        ----------
        triples : Sequence[Union[CausalTriple, Dict[str, Any]]]
            Collection of raw causal triples.
        threshold : float, optional
            Cosine similarity threshold. Defaults to self.threshold.

        Returns
        -------
        resolved_triples : List[CausalTriple]
            Triples with entity names mapped to canonical representations.
        entity_map : Dict[str, str]
            Mapping from original entity name to canonical entity name.
        """
        thresh = threshold if threshold is not None else self.threshold

        # 1. Base string normalization
        normalized_data: List[CausalTriple] = []
        for t in triples:
            if isinstance(t, CausalTriple):
                c = normalize_entity_name(t.cause)
                e = normalize_entity_name(t.effect)
                rel = t.relation
                w = float(t.weight)
            else:
                c = normalize_entity_name(t.get("cause", ""))
                e = normalize_entity_name(t.get("effect", ""))
                rel = t.get("relation", "causes / leads to")
                w = float(t.get("weight", 0.9))

            if c and e and c.lower() != e.lower():
                normalized_data.append(
                    CausalTriple(cause=c, effect=e, relation=rel, weight=w)
                )

        if not normalized_data:
            return [], {}

        unique_entities = sorted(
            list(
                set([t.cause for t in normalized_data] + [t.effect for t in normalized_data])
            )
        )

        encoder_fn = self._get_encoder()
        embeddings = encoder_fn(unique_entities)

        entity_map: Dict[str, str] = {name: name for name in unique_entities}

        num_entities = len(unique_entities)
        for i in range(num_entities):
            for j in range(i + 1, num_entities):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim > thresh:
                    # Prefer shorter, more canonical name as representative
                    name_i = unique_entities[i]
                    name_j = unique_entities[j]
                    canonical = name_i if len(name_i) <= len(name_j) else name_j

                    root_i = entity_map[name_i]
                    root_j = entity_map[name_j]
                    chosen = canonical if len(canonical) <= min(len(root_i), len(root_j)) else (
                        root_i if len(root_i) <= len(root_j) else root_j
                    )

                    entity_map[name_i] = chosen
                    entity_map[name_j] = chosen
                    entity_map[root_i] = chosen
                    entity_map[root_j] = chosen

        # Update entity map paths (flatten pointers)
        for k in list(entity_map.keys()):
            curr = entity_map[k]
            while curr in entity_map and entity_map[curr] != curr:
                curr = entity_map[curr]
            entity_map[k] = curr

        # Build resolved triples
        resolved_triples: List[CausalTriple] = []
        for t in normalized_data:
            canon_c = entity_map.get(t.cause, t.cause)
            canon_e = entity_map.get(t.effect, t.effect)
            if canon_c.lower() != canon_e.lower():
                resolved_triples.append(
                    CausalTriple(
                        cause=canon_c,
                        effect=canon_e,
                        relation=t.relation,
                        weight=t.weight,
                    )
                )

        return resolved_triples, entity_map


def build_causal_graph(
    triples: Sequence[Union[CausalTriple, Dict[str, Any]]],
    entity_map: Optional[Dict[str, str]] = None,
) -> nx.DiGraph:
    """Construct a directed NetworkX graph (DiGraph) from causal triples.

    Parameters
    ----------
    triples : Sequence[Union[CausalTriple, Dict[str, Any]]]
        Collection of causal triples.
    entity_map : Dict[str, str], optional
        Optional synonym mapping table.

    Returns
    -------
    nx.DiGraph
        Directed graph where edge (u -> v) indicates that u causes v,
        weighted by the causal influence strength.
    """
    graph = nx.DiGraph()
    map_lookup = entity_map or {}

    for t in triples:
        if isinstance(t, CausalTriple):
            src = map_lookup.get(t.cause, t.cause)
            dst = map_lookup.get(t.effect, t.effect)
            w = float(t.weight)
            rel = t.relation
        else:
            raw_c = normalize_entity_name(t.get("cause", ""))
            raw_e = normalize_entity_name(t.get("effect", ""))
            src = map_lookup.get(raw_c, raw_c)
            dst = map_lookup.get(raw_e, raw_e)
            w = float(t.get("weight", 0.9))
            rel = t.get("relation", "causes / leads to")

        if src and dst and src != dst:
            if graph.has_edge(src, dst):
                # Keep maximum confidence weight if duplicate edge
                old_weight = graph[src][dst].get("weight", 0.0)
                graph[src][dst]["weight"] = max(old_weight, w)
            else:
                graph.add_edge(src, dst, weight=w, relation=rel)

    return graph


class CausalExtractor:
    """Extracts causal relations from chunks using an LLM API endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system_prompt: str = DEFAULT_EXTRACTION_PROMPT,
        timeout: Optional[float] = None,
    ) -> None:
        """Initialize CausalExtractor.

        Parameters
        ----------
        api_key : str, optional
            API key for the OpenAI-compatible service (defaults to LLM_API_KEY env var).
        base_url : str, optional
            Endpoint base URL (defaults to LLM_BASE_URL env var or https://ollama.com/v1).
        model : str, optional
            LLM model identifier (defaults to LLM_MODEL env var or gemma4:31b).
        temperature : float, optional
            Sampling temperature (defaults to LLM_TEMPERATURE env var or 0.0).
        system_prompt : str
            Prompt instructing the LLM on causal extraction.
        timeout : float, optional
            HTTP request timeout in seconds (defaults to LLM_TIMEOUT env var or 60.0).
        """
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        self.api_key = api_key or os.getenv("LLM_API_KEY") or "EMPTY"
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://ollama.com/v1")
        self.model = model or os.getenv("LLM_MODEL", "gemma4:31b")
        self.temperature = float(
            temperature if temperature is not None else os.getenv("LLM_TEMPERATURE", 0.0)
        )
        self.system_prompt = system_prompt
        self.timeout = float(
            timeout if timeout is not None else os.getenv("LLM_TIMEOUT", 60.0)
        )
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        return self._client

    def extract_from_chunk(self, chunk: str) -> List[CausalTriple]:
        """Extract causal triples from a single text chunk.

        Parameters
        ----------
        chunk : str
            Input text passage.

        Returns
        -------
        List[CausalTriple]
            Extracted causal triples.
        """
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Text passage:\n{chunk}"},
            ],
            temperature=self.temperature,
        )

        content = response.choices[0].message.content or ""
        cleaned_json = clean_json_string(content)
        if not cleaned_json:
            return []

        try:
            parsed = json.loads(cleaned_json)
        except json.JSONDecodeError:
            return []

        raw_triples: List[Dict[str, Any]] = []
        if isinstance(parsed, dict):
            raw_triples = parsed.get("relations", [])
        elif isinstance(parsed, list):
            raw_triples = parsed

        triples: List[CausalTriple] = []
        for item in raw_triples:
            if isinstance(item, dict) and "cause" in item and "effect" in item:
                triples.append(CausalTriple.from_dict(item))

        return triples

    def extract_from_chunks(
        self,
        chunks: Sequence[str],
        delay: float = 0.3,
        on_chunk_complete: Optional[Callable[[int, int, List[CausalTriple]], None]] = None,
    ) -> List[CausalTriple]:
        """Extract causal triples from a sequence of chunks.

        Parameters
        ----------
        chunks : Sequence[str]
            List of text chunks.
        delay : float, default=0.3
            Sleep delay between requests in seconds to respect rate limits.
        on_chunk_complete : Callable[[int, int, List[CausalTriple]], None], optional
            Callback function invoked after each chunk: (index, total, extracted_triples).

        Returns
        -------
        List[CausalTriple]
            Aggregated list of all extracted causal triples.
        """
        all_triples: List[CausalTriple] = []
        total = len(chunks)

        for i, chunk in enumerate(chunks):
            try:
                triples = self.extract_from_chunk(chunk)
                all_triples.extend(triples)
            except Exception as e:
                triples = []
                # Log or pass error silently to continue pipeline
                print(f"[Warning] Error extracting chunk {i+1}/{total}: {e}")

            if on_chunk_complete is not None:
                on_chunk_complete(i + 1, total, triples)

            if delay > 0 and i < total - 1:
                time.sleep(delay)

        return all_triples
