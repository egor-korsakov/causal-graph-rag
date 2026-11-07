"""Retrieval Context and Causal Relation Logger for LLM Prompt Auditing.

This module provides systematic logging, tracing, and visualization of the exact
context (causal knowledge graph edges, text chunks, and hyperparameter configurations)
passed into the LLM prompt for each retrieval paradigm.

Supports:
- Structured JSON and JSONL persistent logs.
- Publication-grade Markdown audit reports.
- Interactive HTML dashboards for visual inspection and thesis defense.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import re

from .localization import i18n


def localize_badge(badge: str, lang: str = "en") -> str:
    """Translate UI badges to target language using formal academic terminology."""
    if not lang or not lang.lower().startswith("ru"):
        return badge
    mapping = {
        "GROUND TRUTH CAUSAL PATH": "ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ",
        "GOLDEN CAUSAL PATH": "ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ",
        "HIGH CAUSAL FLOW": "ВЫСОКИЙ КАУЗАЛЬНЫЙ ПОТОК",
        "HIGH INFORMATIVENESS": "ВЫСОКИЙ КАУЗАЛЬНЫЙ ПОТОК",
        "MODERATE FLOW": "УМЕРЕННЫЙ ПОТОК",
        "MODERATE": "УМЕРЕННЫЙ ПОТОК",
        "CONTEXTUAL PASSAGE": "ФОНОВЫЙ КОНТЕКСТ",
        "CONTEXTUAL": "ФОНОВЫЙ КОНТЕКСТ",
        "2-HOP LOCAL NEIGHBORHOOD": "ЛОКАЛЬНОЕ СОСЕДСТВО (2-HOP)",
        "LOCAL NEIGHBORHOOD": "ЛОКАЛЬНОЕ СОСЕДСТВО (2-HOP)",
        "LOUVAIN COMMUNITY CLUSTER": "КЛАСТЕР СООБЩЕСТВА LOUVAIN",
        "LOUVAIN CLUSTER": "КЛАСТЕР СООБЩЕСТВА LOUVAIN",
        "PRIMARY EVIDENCE PASSAGE": "КЛЮЧЕВОЙ ДОКАЗАТЕЛЬНЫЙ ФРАГМЕНТ",
        "PRIMARY EVIDENCE": "КЛЮЧЕВОЙ ДОКАЗАТЕЛЬНЫЙ ФРАГМЕНТ",
        "PRIMARY CAUSAL EVIDENCE": "КЛЮЧЕВОЙ ДОКАЗАТЕЛЬНЫЙ ФРАГМЕНТ",
        "HIGH RELEVANCE": "ВЫСОКАЯ РЕЛЕВАНТНОСТЬ",
        "TEXT PASSAGE": "ТЕКСТОВЫЙ ПАССАЖ",
        "PERIPHERAL": "ПЕРИФЕРИЙНЫЙ",
    }
    for en_b, ru_b in mapping.items():
        if en_b in badge:
            return badge.replace(en_b, ru_b)
    return badge


@dataclass
class CausalRelationLog:
    """Directed causal knowledge graph edge passed into context."""

    source: str
    relation: str
    target: str
    weight: float = 1.0
    informativeness_score: float = 0.0
    causal_flow: float = 0.0
    is_on_causal_path: bool = False
    badge: str = "● CONTEXTUAL PASSAGE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_string(self) -> str:
        return (
            f"[{self.source}] --({self.relation})--> [{self.target}] "
            f"(weight: {self.weight:.2f}, score: {self.informativeness_score:.2f}, "
            f"flow: {self.causal_flow:.2f}, {self.badge})"
        )


@dataclass
class TextChunkLog:
    """Document text chunk passed into context."""

    chunk_id: int
    text_snippet: str
    full_text: Optional[str] = None
    matched_entities: List[str] = field(default_factory=list)
    informativeness_score: float = 0.0
    causal_density: float = 0.0
    query_similarity: float = 0.0
    cause_coverage: float = 0.0
    badge: str = "● CONTEXTUAL PASSAGE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalContextTrace:
    """Complete trace of a single retrieval execution for a given query, method, and hyperparameter set."""

    trace_id: str
    timestamp: str
    sample_id: str
    query: str
    category: str
    method_name: str
    hyperparameters: Dict[str, Any]
    retrieved_entities: List[str]
    retrieved_relations: List[CausalRelationLog]
    retrieved_chunks: List[TextChunkLog]
    full_llm_context: str
    metrics: Dict[str, float]
    reference_answer: Optional[str] = None
    generated_answer: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "sample_id": self.sample_id,
            "query": self.query,
            "category": self.category,
            "method_name": self.method_name,
            "hyperparameters": self.hyperparameters,
            "retrieved_entities": self.retrieved_entities,
            "retrieved_relations": [r.to_dict() for r in self.retrieved_relations],
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "full_llm_context": self.full_llm_context,
            "metrics": self.metrics,
            "reference_answer": self.reference_answer,
            "generated_answer": self.generated_answer,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalContextTrace":
        relations = [
            CausalRelationLog(**r) if isinstance(r, dict) else r
            for r in data.get("retrieved_relations", [])
        ]
        chunks = [
            TextChunkLog(**c) if isinstance(c, dict) else c
            for c in data.get("retrieved_chunks", [])
        ]
        return cls(
            trace_id=data["trace_id"],
            timestamp=data.get("timestamp", ""),
            sample_id=data.get("sample_id", ""),
            query=data.get("query", ""),
            category=data.get("category", ""),
            method_name=data.get("method_name", ""),
            hyperparameters=data.get("hyperparameters", {}),
            retrieved_entities=data.get("retrieved_entities", []),
            retrieved_relations=relations,
            retrieved_chunks=chunks,
            full_llm_context=data.get("full_llm_context", ""),
            metrics=data.get("metrics", {}),
            reference_answer=data.get("reference_answer"),
            generated_answer=data.get("generated_answer"),
        )


def format_llm_context_prompt(
    relations: Sequence[CausalRelationLog],
    chunks: Sequence[TextChunkLog],
    include_header: bool = True,
    method_name: Optional[str] = None,
    lang: str = "en",
) -> str:
    """Assemble structured LLM context from causal relations and supporting text chunks.

    Sorts relations and text passages in descending order of causal informativeness score,
    explicitly labeling high-yield causal evidence vs. peripheral context.
    Supports bilingual formatting in English and Russian via resx localization.
    """
    sections: List[str] = []

    if include_header:
        sections.append(i18n.t("PROMPT_HEADER", lang))

    # Sort relations and chunks by informativeness score descending
    sorted_relations = sorted(relations, key=lambda r: getattr(r, "informativeness_score", 0.0), reverse=True)
    sorted_chunks = sorted(chunks, key=lambda c: getattr(c, "informativeness_score", 0.0), reverse=True)

    # 1. Causal Relations section
    if sorted_relations:
        sections.append(i18n.t("PROMPT_RELATIONS_HEADER", lang))
        for r in sorted_relations:
            b_str = localize_badge(r.badge, lang)
            score_lbl = "Оценка" if lang.startswith("ru") else "Score"
            flow_lbl = "Поток" if lang.startswith("ru") else "Flow"
            sections.append(
                f"- [{b_str} | {score_lbl}: {r.informativeness_score:.2f} | {flow_lbl}: {r.causal_flow:.2f}] "
                f"[{r.source}] --({r.relation})--> [{r.target}]"
            )
    else:
        if method_name and "Cosine" in method_name:
            sections.append(i18n.t("PROMPT_RELATIONS_NONE_COSINE", lang))
        else:
            sections.append(i18n.t("PROMPT_RELATIONS_NONE", lang))

    sections.append("")

    # 2. Document Chunks section
    if sorted_chunks:
        sections.append(i18n.t("PROMPT_CHUNKS_HEADER", lang))
        for c in sorted_chunks:
            entities_str = ", ".join(c.matched_entities) if c.matched_entities else ("Общие" if lang.startswith("ru") else "General")
            snippet = c.text_snippet.strip().replace("\n", " ")
            b_str = localize_badge(c.badge, lang)
            if lang.startswith("ru"):
                header_line = (
                    f"[Фрагмент #{c.chunk_id} | Оценка: {c.informativeness_score:.2f} | {b_str} | "
                    f"Плотность: {c.causal_density:.2f} | Сходство: {c.query_similarity:.2f} | Сопоставлено: {entities_str}]"
                )
            else:
                header_line = (
                    f"[Chunk #{c.chunk_id} | Score: {c.informativeness_score:.2f} | {b_str} | "
                    f"Density: {c.causal_density:.2f} | Sim: {c.query_similarity:.2f} | Matched: {entities_str}]"
                )
            sections.append(header_line)
            sections.append(f'"{snippet}"')
            sections.append("")
    else:
        sections.append(i18n.t("PROMPT_CHUNKS_NONE", lang))

    return "\n".join(sections).strip()



class ContextTraceLogger:
    """Manages collection, persistence, and reporting of LLM context retrieval traces."""

    def __init__(self, log_dir: Union[str, Path] = "logs/context_traces") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.traces: List[RetrievalContextTrace] = []

    def log_trace(self, trace: RetrievalContextTrace) -> None:
        """Append a retrieval trace to the active log."""
        self.traces.append(trace)

    def clear(self) -> None:
        """Clear all in-memory traces."""
        self.traces.clear()

    def save_json(self, filename: str = "context_traces.json") -> Path:
        """Save all traces to a pretty-printed JSON file."""
        out_path = self.log_dir / filename
        data = [t.to_dict() for t in self.traces]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return out_path

    def save_jsonl(self, filename: str = "context_traces.jsonl") -> Path:
        """Append traces to a JSON-Lines file."""
        out_path = self.log_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            for t in self.traces:
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        return out_path

    def export_markdown_report(self, filename: str = "context_retrieval_report.md", lang: str = "en") -> Path:
        """Export an extensive Markdown inspection report of all traces in chosen language."""
        out_path = self.log_dir / filename
        title = i18n.t("REPORT_TITLE", lang)
        total_traces_label = i18n.t("TOTAL_TRACES", lang)
        gen_label = i18n.t("GENERATED_TIME", lang)
        intro = i18n.t("REPORT_INTRO", lang)

        glossary_title = i18n.t("GLOSSARY_TITLE", lang)
        lines = [
            f"# {title}",
            "",
            f"**{total_traces_label}:** {len(self.traces)}  ",
            f"**{gen_label}:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
            "",
            intro,
            "",
            f"> ### 📖 {glossary_title}",
            f"> - **{i18n.t('GLOSSARY_GROUND_TRUTH_TITLE', lang)}**: {i18n.t('GLOSSARY_GROUND_TRUTH_DESC', lang)}",
            f"> - **{i18n.t('GLOSSARY_CAUSAL_FLOW_TITLE', lang)}**: {i18n.t('GLOSSARY_CAUSAL_FLOW_DESC', lang)}",
            f"> - **{i18n.t('GLOSSARY_INFORMATIVENESS_TITLE', lang)}**: {i18n.t('GLOSSARY_INFORMATIVENESS_DESC', lang)}",
            f"> - **{i18n.t('GLOSSARY_LOUVAIN_TITLE', lang)}**: {i18n.t('GLOSSARY_LOUVAIN_DESC', lang)}",
            f"> - **{i18n.t('GLOSSARY_LOCAL_TITLE', lang)}**: {i18n.t('GLOSSARY_LOCAL_DESC', lang)}",
            "",
            "---",
            "",
        ]

        # Group traces by sample_id
        grouped: Dict[str, List[RetrievalContextTrace]] = {}
        for t in self.traces:
            grouped.setdefault(t.sample_id, []).append(t)

        for sample_id, traces in grouped.items():
            first = traces[0]
            lines.append(f"## Query {sample_id}: \"{first.query}\"")
            cat_label = "Категория" if lang.startswith("ru") else "Category"
            lines.append(f"**{cat_label}:** {first.category}  ")
            if first.reference_answer:
                lines.append(f"**{i18n.t('EXPECTED_ANSWER', lang)}:**")
                lines.append(f"> 🎯 {first.reference_answer}")
            lines.append("")

            for t in traces:
                params_str = ", ".join(f"{k}={v}" for k, v in t.hyperparameters.items())
                r_val = t.metrics.get("recall", 0.0) * 100
                p_val = t.metrics.get("precision", 0.0) * 100
                mrr_val = t.metrics.get("mrr", 0.0)
                lat_val = t.metrics.get("latency_ms", 0.0)

                method_label = i18n.t("METHOD_LABEL", lang)
                metrics_label = i18n.t("METRICS_LABEL", lang)
                lines.append(f"### {method_label}: `{t.method_name}` ({params_str})")
                lines.append(
                    f"**{metrics_label}:** Recall: **{r_val:.1f}%** | Precision: **{p_val:.1f}%** | "
                    f"MRR: **{mrr_val:.3f}** | Latency: **{lat_val:.2f} ms**"
                )
                lines.append("")

                if t.generated_answer:
                    lines.append(f"**{i18n.t('GENERATED_ANSWER', lang)}:**")
                    lines.append(f"> 🤖 {t.generated_answer}")
                    lines.append("")

                lines.append(f"**{i18n.t('RETRIEVED_ENTITIES', lang)}**")
                none_txt = "_Нет_" if lang.startswith("ru") else "_None_"
                lines.append(", ".join(f"`{e}`" for e in t.retrieved_entities) if t.retrieved_entities else none_txt)
                lines.append("")

                rel_header = i18n.t("RETRIEVED_RELATIONS_COUNT", lang, count=len(t.retrieved_relations))
                lines.append(f"**{rel_header}**")
                if t.retrieved_relations:
                    for rel in t.retrieved_relations:
                        b_str = localize_badge(getattr(rel, "badge", "● CONTEXTUAL PASSAGE"), lang)
                        sc_str = getattr(rel, "informativeness_score", 0.0)
                        fl_str = getattr(rel, "causal_flow", 0.0)
                        score_lbl = "Оценка" if lang.startswith("ru") else "Score"
                        flow_lbl = "Поток" if lang.startswith("ru") else "Flow"
                        lines.append(
                            f"- **[{b_str}]** ({score_lbl}: {sc_str:.2f}, {flow_lbl}: {fl_str:.2f}) "
                            f"`[{rel.source}]` --({rel.relation})--> `[{rel.target}]` (weight={rel.weight:.2f})"
                        )
                else:
                    if "Cosine" in t.method_name:
                        lines.append(f"- _{i18n.t('PROMPT_RELATIONS_NONE_COSINE', lang)}._")
                    else:
                        lines.append(f"- _{i18n.t('NONE_CONNECTED', lang)}_")
                lines.append("")

                chk_header = i18n.t("RETRIEVED_CHUNKS_COUNT", lang, count=len(t.retrieved_chunks))
                lines.append(f"**{chk_header}**")
                if t.retrieved_chunks:
                    for chk in t.retrieved_chunks:
                        entities = ", ".join(chk.matched_entities) if chk.matched_entities else ("Нет" if lang.startswith("ru") else "None")
                        b_str = localize_badge(getattr(chk, "badge", "● CONTEXTUAL PASSAGE"), lang)
                        sc_str = getattr(chk, "informativeness_score", 0.0)
                        dens_str = getattr(chk, "causal_density", 0.0)
                        sim_str = getattr(chk, "query_similarity", 0.0)
                        snip = chk.text_snippet.replace("\n", " ").strip()
                        prefix = "Фрагмент" if lang.startswith("ru") else "Chunk"
                        score_lbl = "Оценка" if lang.startswith("ru") else "Score"
                        dens_lbl = "Плотность" if lang.startswith("ru") else "Density"
                        sim_lbl = "Сходство" if lang.startswith("ru") else "Sim"
                        ent_lbl = "Сущности" if lang.startswith("ru") else "Entities"
                        lines.append(
                            f"- **{prefix} #{chk.chunk_id}** [**{b_str}** | {score_lbl}: {sc_str:.2f} | "
                            f"{dens_lbl}: {dens_str:.2f} | {sim_lbl}: {sim_str:.2f}] ({ent_lbl}: _{entities}_):"
                        )
                        lines.append(f"  > \"{snip}\"")
                else:
                    lines.append(f"- _{i18n.t('NONE_CHUNKS_MAPPED', lang)}_")
                lines.append("")

                view_context_label = i18n.t("VIEW_EXACT_CONTEXT", lang)
                lines.append(f"<details><summary><b>{view_context_label}</b></summary>")
                lines.append("")
                lines.append("```text")
                lines.append(t.full_llm_context)
                lines.append("```")
                lines.append("</details>")
                lines.append("")
                lines.append("---")
                lines.append("")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return out_path

    def export_html_inspection_dashboard(self, filename: str = "context_inspector.html", lang: str = "en") -> Path:
        """Export an interactive self-contained HTML inspection dashboard with bilingual switching."""
        out_path = self.log_dir / filename
        traces_json = json.dumps([t.to_dict() for t in self.traces], ensure_ascii=False)
        init_lang = "ru" if lang.lower().startswith("ru") else "en"

        html_content = f"""<!DOCTYPE html>
<html lang="{init_lang}">
<head>
    <meta charset="UTF-8">
    <title>Causal Graph RAG - Retrieval Context Inspector</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 24px;
            background: #f8fafc;
            color: #1e293b;
        }}
        .header {{
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 2px solid #e2e8f0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .header h1 {{ margin: 0 0 8px 0; color: #0f172a; font-size: 24px; }}
        .header p {{ margin: 0; color: #64748b; font-size: 14px; }}
        .lang-switch {{
            display: flex;
            background: #e2e8f0;
            padding: 2px;
            border-radius: 8px;
        }}
        .lang-btn {{
            padding: 6px 14px;
            border-radius: 6px;
            border: none;
            cursor: pointer;
            font-size: 12px;
            font-weight: bold;
            background: transparent;
            color: #64748b;
            transition: all 0.15s ease;
        }}
        .lang-btn.active {{
            background: #0284c7;
            color: #ffffff;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .filters {{
            display: flex;
            gap: 16px;
            margin-bottom: 24px;
            background: #ffffff;
            padding: 16px;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }}
        .filter-group {{
            display: flex;
            flex-direction: column;
            gap: 6px;
        }}
        .filter-group label {{ font-size: 12px; font-weight: bold; color: #475569; text-transform: uppercase; }}
        select, input {{
            padding: 8px 12px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            font-size: 14px;
            background: #fff;
        }}
        .traces-container {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(580px, 1fr));
            gap: 20px;
        }}
        .trace-card {{
            background: #ffffff;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.06);
            border: 1px solid #e2e8f0;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }}
        .trace-badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge-ode {{ background: #dcfce7; color: #15803d; }}
        .badge-cosine {{ background: #ffedd5; color: #c2410c; }}
        .badge-graphrag {{ background: #fee2e2; color: #b91c1c; }}
        .badge-local {{ background: #e0f2fe; color: #0369a1; }}
        .badge-golden {{ background: #fef3c7; color: #b45309; border: 1px solid #f59e0b; }}
        .badge-high {{ background: #dbeafe; color: #1d4ed8; border: 1px solid #3b82f6; }}
        .badge-moderate {{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }}
        .badge-distractor {{ background: #f8fafc; color: #94a3b8; border: 1px solid #e2e8f0; }}
        .badge-chunk-primary {{ background: #dcfce7; color: #15803d; border: 1px solid #22c55e; }}
        .metrics-bar {{
            display: flex;
            gap: 12px;
            background: #f1f5f9;
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 13px;
        }}
        .metric-item {{ display: flex; flex-direction: column; }}
        .metric-label {{ font-size: 10px; color: #64748b; text-transform: uppercase; }}
        .metric-val {{ font-weight: bold; color: #0f172a; }}
        .section-title {{
            font-size: 13px;
            font-weight: 700;
            color: #334155;
            margin-top: 8px;
            border-bottom: 1px solid #f1f5f9;
            padding-bottom: 4px;
        }}
        .entity-tag {{
            display: inline-block;
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 4px;
            padding: 2px 6px;
            font-size: 12px;
            margin: 2px;
        }}
        .relation-item {{
            font-size: 12px;
            background: #f8fafc;
            padding: 6px 8px;
            border-radius: 4px;
            border-left: 3px solid #3b82f6;
            margin-bottom: 6px;
            font-family: monospace;
        }}
        .chunk-item {{
            font-size: 12px;
            background: #fefce8;
            border: 1px solid #fef08a;
            border-radius: 4px;
            padding: 8px;
            margin-bottom: 6px;
            line-height: 1.4;
        }}
        pre.raw-context {{
            background: #0f172a;
            color: #f8fafc;
            padding: 10px;
            border-radius: 6px;
            font-size: 11px;
            overflow-x: auto;
            max-height: 180px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1 id="hdrTitle">Causal Graph RAG - LLM Context Retrieval Inspector</h1>
            <p id="hdrSubtitle">Interactive verification dashboard of graph relations and text chunks supplied to the LLM context.</p>
        </div>
        <div class="lang-switch">
            <button id="btnEn" class="lang-btn" onclick="setLanguage('en')">EN</button>
            <button id="btnRu" class="lang-btn" onclick="setLanguage('ru')">RU</button>
        </div>
    </div>

    <details id="methodologyDetails" style="margin-bottom: 20px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 18px;">
        <summary style="font-weight: 700; cursor: pointer; color: #0f172a; font-size: 14px;" id="lblMethodologyTitle">📖 Academic Methodology &amp; Metric Definitions</summary>
        <div id="methodologyBody" style="margin-top: 12px; font-size: 12px; color: #334155; line-height: 1.65;"></div>
    </details>

    <div class="filters">
        <div class="filter-group">
            <label id="lblQueryFilter">Query Filter</label>
            <select id="querySelect" onchange="filterTraces()">
                <option value="ALL">All Queries</option>
            </select>
        </div>
        <div class="filter-group">
            <label id="lblMethodFilter">Method Filter</label>
            <select id="methodSelect" onchange="filterTraces()">
                <option value="ALL">All Methods</option>
            </select>
        </div>
        <div class="filter-group">
            <label id="lblSearchFilter">Text Search</label>
            <input type="text" id="searchInput" placeholder="Search entities / text..." oninput="filterTraces()">
        </div>
    </div>

    <div class="traces-container" id="tracesContainer"></div>

    <script>
        const traces = {traces_json};
        let currentLang = "{init_lang}";

        const i18nDict = {{
            en: {{
                title: "Causal Graph RAG - LLM Context Retrieval Inspector",
                subtitle: "Interactive verification dashboard of graph relations and text chunks supplied to the LLM context.",
                methodologyTitle: "📖 Academic Methodology & Metric Definitions",
                methodologyHtml: `
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px;">
                        <div>
                            <b>★ Ground Truth Causal Path:</b> Gold-standard causal trajectory connecting fundamental architectural causes to observed symptoms verified against the paper.
                        </div>
                        <div>
                            <b>▲ High Causal Flow:</b> Dynamic flux of informational potential along edge (u, v) under continuous heat diffusion: <code>Flow = sqrt(x_u * x_v) * w_uv</code>.
                        </div>
                        <div>
                            <b>○ Louvain Community Cluster:</b> Subgraph grouped by Newman-Girvan modularity optimization ($Q$). Groups dense topical clusters (e.g. optimizer hyperparameters) based on word co-occurrence rather than directed causal chains.
                        </div>
                        <div>
                            <b>▲ 2-Hop Local Neighborhood:</b> Ego-network induced by query seed entities and immediate 1- and 2-step graph neighbors.
                        </div>
                    </div>
                `,
                expectedAnswer: "Ground Truth Reference Answer",
                generatedAnswer: "Generated LLM Response",
                allQueries: "All Queries",
                allMethods: "All Methods",
                queryFilter: "Query Filter",
                methodFilter: "Method Filter",
                searchPlaceholder: "Search entities / text...",
                searchFilter: "Text Search",
                noMatches: "No matching traces found.",
                recall: "Recall",
                precision: "Precision",
                mrr: "MRR",
                latency: "Latency",
                retrievedEntities: "Retrieved Entities",
                retrievedRelations: "Causal Knowledge Graph Edges",
                supportingChunks: "Supporting Text Chunks",
                viewPrompt: "View Full Prompt Injected into LLM",
                noneCosine: "None (Naive Cosine RAG operates strictly on unstructured text passages)",
                noneEdges: "No causal graph edges in top-k subgraph",
                noChunks: "No mapped text chunks",
                chunkLabel: "Chunk",
                scoreLabel: "Score",
                flowLabel: "Flow",
                simLabel: "Sim",
                densityLabel: "Density",
                entitiesLabel: "Entities",
                generalLabel: "General",
                goldenBadge: "★ GROUND TRUTH CAUSAL PATH",
                highBadge: "▲ HIGH CAUSAL FLOW",
                contextBadge: "● CONTEXTUAL PASSAGE"
            }},
            ru: {{
                title: "Causal Graph RAG - Инспектор контекста извлечения",
                subtitle: "Интерактивная панель верификации связей графа и текстовых чанков, переданных в контекст LLM.",
                methodologyTitle: "📖 Академическая методология и описание терминов",
                methodologyHtml: `
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px;">
                        <div>
                            <b>★ Эталонная каузальная связь:</b> Верифицированная в исходной статье причинно-следственная траектория от фундаментальной причины к наблюдаемому симптому.
                        </div>
                        <div>
                            <b>▲ Высокий каузальный поток:</b> Динамический поток информационного потенциала вдоль ребра (u, v) при обратной тепловой диффузии: <code>Flow = sqrt(x_u * x_v) * w_uv</code>.
                        </div>
                        <div>
                            <b>○ Кластер сообщества Louvain:</b> Подграф, выделенный максимизацией модулярности Ньюмана-Гирвана ($Q$). Объединяет плотные терминологические острова (например, оптимизация и гиперпараметры), не отслеживая направленные межмодульные цепочки причинности.
                        </div>
                        <div>
                            <b>▲ Локальное соседство (2-hop):</b> Эгоцентрический подграф начальных сущностей и их смежных графовых соседей на расстоянии 1–2 шагов.
                        </div>
                    </div>
                `,
                expectedAnswer: "Ожидаемый эталонный ответ (Ground Truth)",
                generatedAnswer: "Фактический ответ модели (LLM Response)",
                allQueries: "Все запросы",
                allMethods: "Все методы",
                queryFilter: "Фильтр запроса",
                methodFilter: "Фильтр метода",
                searchPlaceholder: "Поиск по сущностям / тексту...",
                searchFilter: "Текстовый поиск",
                noMatches: "Совпадающих трассировок не найдено.",
                recall: "Полнота (Recall)",
                precision: "Точность (Precision)",
                mrr: "MRR",
                latency: "Задержка",
                retrievedEntities: "Извлечённые сущности",
                retrievedRelations: "Рёбра причинно-следственного графа",
                supportingChunks: "Доказательные текстовые чанки",
                viewPrompt: "Показать полный контекст, переданный в LLM",
                noneCosine: "Нет (Naive Cosine RAG работает исключительно с неструктурированными текстовыми чанками)",
                noneEdges: "Нет рёбер графа знаний в топ-k подграфе",
                noChunks: "Нет сопоставленных текстовых чанков",
                chunkLabel: "Фрагмент",
                scoreLabel: "Оценка",
                flowLabel: "Поток",
                simLabel: "Сходство",
                densityLabel: "Плотность",
                entitiesLabel: "Сущности",
                generalLabel: "Общие",
                goldenBadge: "★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ",
                highBadge: "▲ ВЫСОКИЙ КАУЗАЛЬНЫЙ ПОТОК",
                contextBadge: "● ФОНОВЫЙ КОНТЕКСТ"
            }}
        }};

        function localizeBadgeJs(badge) {{
            if (currentLang !== "ru") return badge;
            if (badge.includes("GROUND TRUTH") || badge.includes("GOLDEN")) return "★ ЭТАЛОННАЯ КАУЗАЛЬНАЯ СВЯЗЬ";
            if (badge.includes("HIGH CAUSAL") || badge.includes("HIGH INFORMATIVENESS")) return "▲ ВЫСОКИЙ КАУЗАЛЬНЫЙ ПОТОК";
            if (badge.includes("MODERATE")) return "● УМЕРЕННЫЙ ПОТОК";
            if (badge.includes("PRIMARY")) return "★ КЛЮЧЕВОЙ ДОКАЗАТЕЛЬНЫЙ ФРАГМЕНТ";
            if (badge.includes("LOUVAIN")) return "○ КЛАСТЕР СООБЩЕСТВА LOUVAIN";
            if (badge.includes("LOCAL") || badge.includes("2-HOP")) return "▲ ЛОКАЛЬНОЕ СОСЕДСТВО (2-HOP)";
            if (badge.includes("CONTEXT")) return "● ФОНОВЫЙ КОНТЕКСТ";
            if (badge.includes("PASSAGE")) return "● ТЕКСТОВЫЙ ПАССАЖ";
            return badge;
        }}

        function setLanguage(lang) {{
            currentLang = lang;
            document.getElementById("btnEn").className = "lang-btn" + (lang === "en" ? " active" : "");
            document.getElementById("btnRu").className = "lang-btn" + (lang === "ru" ? " active" : "");
            
            const d = i18nDict[lang];
            document.getElementById("hdrTitle").textContent = d.title;
            document.getElementById("hdrSubtitle").textContent = d.subtitle;
            document.getElementById("lblMethodologyTitle").textContent = d.methodologyTitle;
            document.getElementById("methodologyBody").innerHTML = d.methodologyHtml;
            document.getElementById("lblQueryFilter").textContent = d.queryFilter;
            document.getElementById("lblMethodFilter").textContent = d.methodFilter;
            document.getElementById("lblSearchFilter").textContent = d.searchFilter;
            document.getElementById("searchInput").placeholder = d.searchPlaceholder;

            filterTraces();
        }}

        // Populate query filter
        const querySelect = document.getElementById("querySelect");
        const methodSelect = document.getElementById("methodSelect");
        const uniqueQueries = [...new Set(traces.map(t => t.sample_id + ": " + t.query.substring(0, 45) + "..."))];
        uniqueQueries.forEach(q => {{
            const opt = document.createElement("option");
            opt.value = q.split(":")[0];
            opt.textContent = q;
            querySelect.appendChild(opt);
        }});

        const uniqueMethods = [...new Set(traces.map(t => t.method_name))];
        uniqueMethods.forEach(m => {{
            const opt = document.createElement("option");
            opt.value = m;
            opt.textContent = m;
            methodSelect.appendChild(opt);
        }});

        function getMethodBadgeClass(m) {{
            if (m.includes("ODE")) return "badge-ode";
            if (m.includes("Cosine")) return "badge-cosine";
            if (m.includes("Local")) return "badge-local";
            return "badge-graphrag";
        }}

        function renderTraces(data) {{
            const container = document.getElementById("tracesContainer");
            container.innerHTML = "";
            const d = i18nDict[currentLang];

            if (data.length === 0) {{
                container.innerHTML = `<p>${{d.noMatches}}</p>`;
                return;
            }}

            data.forEach(t => {{
                const card = document.createElement("div");
                card.className = "trace-card";

                const badgeClass = getMethodBadgeClass(t.method_name);
                const paramsStr = Object.entries(t.hyperparameters).map(([k, v]) => `${{k}}=${{v}}`).join(", ");
                const entitiesHtml = t.retrieved_entities.map(e => `<span class="entity-tag">${{e}}</span>`).join("");
                
                const relationsHtml = t.retrieved_relations.length > 0
                    ? t.retrieved_relations.map(r => {{
                        let rBadgeClass = 'badge-moderate';
                        if (r.badge && (r.badge.includes('GROUND TRUTH') || r.badge.includes('GOLDEN'))) {{
                            rBadgeClass = 'badge-golden';
                        }} else if (r.badge && (r.badge.includes('HIGH') || r.badge.includes('FLOW'))) {{
                            rBadgeClass = 'badge-high';
                        }} else if (r.badge && r.badge.includes('LOUVAIN')) {{
                            rBadgeClass = 'badge-graphrag';
                        }} else if (r.badge && (r.badge.includes('LOCAL') || r.badge.includes('2-HOP'))) {{
                            rBadgeClass = 'badge-local';
                        }}
                        const bLabel = localizeBadgeJs(r.badge || 'REL');
                        return `<div class="relation-item">
                            <div style="margin-bottom: 3px;">
                                <span class="trace-badge ${{rBadgeClass}}" style="font-size:10px;margin-right:6px;">${{bLabel}}</span>
                                <span style="font-size:11px;color:#64748b;">${{d.scoreLabel}}: ${{Number(r.informativeness_score || 0).toFixed(2)}} | ${{d.flowLabel}}: ${{Number(r.causal_flow || 0).toFixed(2)}}</span>
                            </div>
                            <div><b>[${{r.source}}]</b> &rarr; <i>${{r.relation}}</i> &rarr; <b>[${{r.target}}]</b></div>
                        </div>`;
                    }}).join("")
                    : (t.method_name.includes("Cosine")
                        ? `<div style='font-size:12px;color:#64748b;font-style:italic;'>${{d.noneCosine}}</div>`
                        : `<div style='font-size:12px;color:#94a3b8;'>${{d.noneEdges}}</div>`);

                const chunksHtml = t.retrieved_chunks.length > 0
                    ? t.retrieved_chunks.map(c => {{
                        const cBadgeClass = (c.badge && c.badge.includes('PRIMARY')) ? 'badge-chunk-primary' : ((c.badge && c.badge.includes('HIGH')) ? 'badge-high' : 'badge-moderate');
                        const bLabel = localizeBadgeJs(c.badge || 'CHUNK');
                        const entStr = c.matched_entities.join(', ') || d.generalLabel;
                        return `
                        <div class="chunk-item">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                                <div>
                                    <span class="trace-badge ${{cBadgeClass}}" style="font-size:10px;margin-right:6px;">${{bLabel}}</span>
                                    <span style="font-weight:bold;">${{d.chunkLabel}} #${{c.chunk_id}}</span>
                                    <span style="font-size:11px;color:#475569;margin-left:6px;">${{d.scoreLabel}}: ${{Number(c.informativeness_score || 0).toFixed(2)}} (${{d.simLabel}}: ${{Number(c.query_similarity || 0).toFixed(2)}}, ${{d.densityLabel}}: ${{Number(c.causal_density || 0).toFixed(2)}})</span>
                                </div>
                                <span style="font-size:10px;color:#64748b;">${{d.entitiesLabel}}: ${{entStr}}</span>
                            </div>
                            <div style="color:#1e293b;">"${{c.text_snippet.substring(0, 220)}}..."</div>
                        </div>
                    `}}).join("")
                    : `<div style='font-size:12px;color:#94a3b8;'>${{d.noChunks}}</div>`;

                const answersHtml = (t.reference_answer || t.generated_answer) ? `
                    <div style="margin: 10px 0; display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                        <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 6px; padding: 10px;">
                            <div style="font-size: 11px; font-weight: 700; color: #166534; margin-bottom: 4px;">🎯 ${{d.expectedAnswer}}</div>
                            <div style="font-size: 12px; color: #14532d; line-height: 1.45;">${{t.reference_answer || 'N/A'}}</div>
                        </div>
                        <div style="background: #eff6ff; border: 1px solid #93c5fd; border-radius: 6px; padding: 10px;">
                            <div style="font-size: 11px; font-weight: 700; color: #1e40af; margin-bottom: 4px;">🤖 ${{d.generatedAnswer}}</div>
                            <div style="font-size: 12px; color: #1e3a8a; line-height: 1.45;">${{t.generated_answer || 'N/A'}}</div>
                        </div>
                    </div>
                ` : '';

                card.innerHTML = `
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span class="trace-badge ${{badgeClass}}">${{t.method_name}}</span>
                        <span style="font-size:11px;color:#94a3b8;">${{t.sample_id}} | ${{paramsStr}}</span>
                    </div>
                    <div style="font-size:14px;font-weight:600;color:#0f172a;">${{t.query}}</div>
                    <div class="metrics-bar">
                        <div class="metric-item"><span class="metric-label">${{d.recall}}</span><span class="metric-val">${{(t.metrics.recall * 100).toFixed(1)}}%</span></div>
                        <div class="metric-item"><span class="metric-label">${{d.precision}}</span><span class="metric-val">${{(t.metrics.precision * 100).toFixed(1)}}%</span></div>
                        <div class="metric-item"><span class="metric-label">${{d.mrr}}</span><span class="metric-val">${{t.metrics.mrr.toFixed(3)}}</span></div>
                        <div class="metric-item"><span class="metric-label">${{d.latency}}</span><span class="metric-val">${{t.metrics.latency_ms.toFixed(2)}} ms</span></div>
                    </div>
                    ${{answersHtml}}
                    <div class="section-title">${{d.retrievedEntities}} (${{t.retrieved_entities.length}})</div>
                    <div>${{entitiesHtml}}</div>
                    <div class="section-title">${{d.retrievedRelations}} (${{t.retrieved_relations.length}})</div>
                    <div>${{relationsHtml}}</div>
                    <div class="section-title">${{d.supportingChunks}} (${{t.retrieved_chunks.length}})</div>
                    <div>${{chunksHtml}}</div>
                    <details>
                        <summary style="font-size:11px;cursor:pointer;color:#3b82f6;margin-top:6px;">${{d.viewPrompt}}</summary>
                        <pre class="raw-context">${{t.full_llm_context}}</pre>
                    </details>
                `;
                container.appendChild(card);
            }});
        }}

        function filterTraces() {{
            const qVal = document.getElementById("querySelect").value;
            const mVal = document.getElementById("methodSelect").value;
            const sVal = document.getElementById("searchInput").value.toLowerCase();

            const filtered = traces.filter(t => {{
                if (qVal !== "ALL" && t.sample_id !== qVal) return false;
                if (mVal !== "ALL" && t.method_name !== mVal) return false;
                if (sVal) {{
                    const matchQ = t.query.toLowerCase().includes(sVal);
                    const matchE = t.retrieved_entities.some(e => e.toLowerCase().includes(sVal));
                    const matchC = t.retrieved_chunks.some(c => c.text_snippet.toLowerCase().includes(sVal));
                    if (!matchQ && !matchE && !matchC) return false;
                }}
                return true;
            }});

            renderTraces(filtered);
        }}

        // Initialize language
        setLanguage(currentLang);
    </script>
</body>
</html>
"""
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return out_path

