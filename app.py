"""AI-Powered Policy Compliance Assessment System (RAG) — Streamlit Dashboard."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import List

import streamlit as st

from config import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_GEMINI_MODELS,
    load_config,
)
from src.compliance_engine import ComplianceAssessmentEngine, build_gemini_llm
from src.exceptions import (
    APIKeyError,
    ComplianceSystemError,
    GeminiAPIError,
    MissingDocumentsError,
)
from src.pdf_processor import process_uploaded_pdfs
from src.schemas import AssessmentResult, ComplianceStatus
from src.ui_styles import CUSTOM_CSS, get_evidence_color, get_verdict_style
from src.vector_store import (
    PolicyVectorStore,
    build_gemini_embeddings,
    classify_gemini_error,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PolicyGuard RAG — Policy Compliance Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

cfg = load_config()


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    st.session_state.setdefault("api_key_input", "")
    st.session_state.setdefault("latest_result", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("situation_text", "")
    st.session_state.setdefault("library_flash", None)


_init_session_state()


def _resolve_api_key() -> str:
    """Resolve Gemini API key from sidebar session input or environment (.env)."""
    session_key = (st.session_state.get("api_key_input") or "").strip()
    if session_key:
        return session_key
    return cfg.get_env_api_key()


def _get_vector_store(api_key: str, embedding_model: str) -> PolicyVectorStore:
    """Return a PolicyVectorStore instance bound to Gemini embeddings when key exists."""
    embeddings = None
    if api_key:
        embeddings = build_gemini_embeddings(
            api_key=api_key,
            embedding_model=embedding_model,
        )
    return PolicyVectorStore(
        index_dir=cfg.faiss_dir,
        manifest_path=cfg.manifest_path,
        embeddings=embeddings,
    )


def _format_markdown_report(result: AssessmentResult) -> str:
    """Generate a clean downloadable Markdown compliance report."""
    lines = [
        "# Policy Compliance Assessment Report",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Verdict:** **{result.status.value}**",
        f"- **Model:** `{result.model_name}`",
        f"- **Evidence Indicator:** **{result.evidence.level.value}** "
        f"({result.evidence.score}/100 heuristic index — *not a guaranteed probability*)",
        "",
        "## Evaluated Situation / Question",
        result.query,
        "",
        "## Explanation",
        result.explanation,
        "",
        "## Supporting Policy References",
    ]

    if result.supporting_references:
        for i, ref in enumerate(result.supporting_references, start=1):
            badge = "Verified in Source" if ref.verified_in_source else "Unverified Quote"
            lines.extend(
                [
                    f"{i}. **{ref.document_name}** — Page {ref.page_number or 'N/A'} "
                    f"(`{ref.chunk_id}`) [{badge}]",
                    f"   > {ref.excerpt}",
                ]
            )
            if ref.relevance_note:
                lines.append(f"   - *Relevance:* {ref.relevance_note}")
    else:
        lines.append("- No direct supporting references were cited.")

    lines.extend(["", "## Recommendations"])
    if result.recommendations:
        for rec in result.recommendations:
            lines.append(f"- {rec}")
    else:
        lines.append("- None provided.")

    if result.missing_context_notes:
        lines.extend(["", "## Missing Context / Follow-up Notes"])
        for note in result.missing_context_notes:
            lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "---",
            f"*{result.disclaimer}*",
        ]
    )
    return "\n".join(lines)


def _render_result(result: AssessmentResult) -> None:
    """Render the full structured compliance assessment result card."""
    css_class, icon = get_verdict_style(result.status.value)
    st.markdown(
        f"""
        <div class="verdict-card {css_class}">
            <div class="verdict-label">Compliance Determination</div>
            <div class="verdict-title">{icon} {html.escape(result.status.value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Evidence Strength Indicator (explicitly non-probabilistic)
    bar_color = get_evidence_color(result.evidence.level.value)
    st.markdown(
        f"""
        <div class="evidence-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <span class="kpi-label">Evidence Indicator (Not a Guaranteed Probability)</span>
                    <div style="font-size:1.15rem; font-weight:700; margin-top:0.1rem;">
                        {html.escape(result.evidence.level.value)} Basis &middot; {result.evidence.score}/100
                    </div>
                </div>
                <div style="font-size:0.84rem; opacity:0.85;">
                    Retrieval Alignment: <b>{result.evidence.retrieval_alignment:.2f}</b> &nbsp;|&nbsp;
                    Verified Quotes: <b>{int(round(result.evidence.citation_verification_rate * 100))}%</b> &nbsp;|&nbsp;
                    Coverage: <b>{html.escape(result.evidence.model_coverage_signal)}</b>
                </div>
            </div>
            <div class="evidence-bar-bg">
                <div class="evidence-bar-fill" style="width:{result.evidence.score}%; background:{bar_color};"></div>
            </div>
            <div class="evidence-disclaimer">{html.escape(result.evidence.summary_note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_exp, col_rec = st.columns([1.25, 1])

    with col_exp:
        st.subheader("Explanation")
        st.write(result.explanation)

        if result.missing_context_notes:
            st.markdown("#### Missing Context / Open Questions")
            for note in result.missing_context_notes:
                st.warning(note)

    with col_rec:
        st.subheader("Recommendations")
        if result.recommendations:
            for rec in result.recommendations:
                st.markdown(f"- {rec}")
            st.info("No specific remediation actions were returned.")

        st.markdown("#### Export Report")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Markdown",
                data=_format_markdown_report(result),
                file_name=f"compliance_assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download JSON",
                data=result.model_dump_json(indent=2),
                file_name=f"compliance_assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
            )

    st.subheader("Supporting Policy References")
    if result.supporting_references:
        for ref in result.supporting_references:
            badge_cls = "badge-verified" if ref.verified_in_source else "badge-unverified"
            badge_txt = (
                "✓ Verified in source" if ref.verified_in_source else "⚠ Verify manually"
            )
            page_txt = f"Page {ref.page_number}" if ref.page_number else "Page N/A"
            rel_html = (
                f"<div style='font-size:0.86rem; opacity:0.86; margin-top:0.35rem;'>"
                f"<b>Relevance:</b> {html.escape(ref.relevance_note)}</div>"
                if ref.relevance_note
                else ""
            )
            st.markdown(
                f"""
                <div class="ref-card">
                    <div class="ref-header">
                        <span>📄 {html.escape(ref.document_name)} &middot; {page_txt} &middot; <code>{html.escape(ref.chunk_id)}</code></span>
                        <span class="badge {badge_cls}">{badge_txt}</span>
                    </div>
                    <div class="ref-quote">&ldquo;{html.escape(ref.excerpt)}&rdquo;</div>
                    {rel_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "No verbatim policy citations were listed. Review the retrieved sections below directly."
        )

    with st.expander(f"Inspect Retrieved Policy Sections ({len(result.retrieved_chunks)} chunks)"):
        for ch in result.retrieved_chunks:
            st.markdown(
                f"**{ch.document_name}** — Page {ch.page_number} | "
                f"`{ch.chunk_id}` | Relative Similarity Indicator: `{ch.similarity_indicator:.3f}` "
                f"(L2 distance: `{ch.distance:.3f}`)"
            )
            st.text_area(
                label=f"Chunk {ch.chunk_id}",
                value=ch.content,
                height=120,
                disabled=True,
                label_visibility="collapsed",
                key=f"ret_{ch.chunk_id}_{id(result)}",
            )

    st.caption(result.disclaimer)


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    env_key_present = bool(cfg.get_env_api_key())
    if env_key_present:
        st.success("API key loaded from environment (`.env`).")
    else:
        st.info("Enter your Gemini API key below or set `GOOGLE_API_KEY` in `.env`.")

    st.text_input(
        "Gemini API Key (session override)",
        type="password",
        key="api_key_input",
        placeholder="Paste key (stored in memory only)",
        help="Never hardcoded or saved to disk. Overrides GOOGLE_API_KEY for this session.",
    )

    model_options = list(dict.fromkeys([cfg.gemini_model, *DEFAULT_GEMINI_MODELS]))
    selected_model = st.selectbox("Gemini Model", model_options, index=0)

    emb_options = list(dict.fromkeys([cfg.embedding_model, *DEFAULT_EMBEDDING_MODELS]))
    selected_embedding = st.selectbox("Embedding Model", emb_options, index=0)

    st.markdown("---")
    st.markdown("### Retrieval & Chunking")
    top_k = st.slider("Top-K Policy Sections", min_value=2, max_value=10, value=cfg.top_k)
    chunk_size = st.slider(
        "Chunk Size (characters)", min_value=400, max_value=2000, value=cfg.chunk_size, step=100
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (characters)",
        min_value=50,
        max_value=min(400, chunk_size - 50),
        value=min(cfg.chunk_overlap, min(400, chunk_size - 50)),
        step=25,
    )
    temperature = st.slider(
        "Model Temperature", min_value=0.0, max_value=0.5, value=cfg.temperature, step=0.05
    )

    st.markdown("---")
    st.markdown("### Scope Note")
    st.caption(
        "PolicyGuard RAG assists compliance review by grounding Gemini analysis in your "
        "uploaded PDFs via FAISS semantic search. It does not provide legal advice."
    )


# ---------------------------------------------------------------------------
# Hero Banner & Live KPIs
# ---------------------------------------------------------------------------
api_key = _resolve_api_key()
store = PolicyVectorStore(
    index_dir=cfg.faiss_dir,
    manifest_path=cfg.manifest_path,
    embeddings=None,
)
indexed_docs = store.indexed_documents

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">Retrieval-Augmented Generation &middot; Gemini + FAISS</div>
        <div class="hero-title">PolicyGuard RAG — Policy Compliance Dashboard</div>
        <p class="hero-subtitle">
            Upload organizational or regulatory policy PDFs, index them semantically in FAISS,
            and evaluate situations or compliance questions with citation-grounded Gemini analysis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Indexed Policies</div>'
        f'<div class="kpi-value">{len(indexed_docs)} PDF(s)</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Searchable Chunks</div>'
        f'<div class="kpi-value">{store.total_chunks}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    key_status = "Configured" if api_key else "Missing"
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Gemini API Key</div>'
        f'<div class="kpi-value">{key_status}</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Session Checks</div>'
        f'<div class="kpi-value">{len(st.session_state["history"])}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")


# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_assess, tab_library, tab_history = st.tabs(
    ["⚖️ Compliance Assessment", "📚 Policy Library (Upload & Index)", "🕘 Assessment History"]
)

# ---- TAB 1: COMPLIANCE ASSESSMENT ----
with tab_assess:
    if not indexed_docs:
        st.warning(
            "No policy PDFs are currently indexed. Go to the **Policy Library** tab to upload "
            "and index at least one policy PDF before running an assessment."
        )

    doc_names = [d["filename"] for d in indexed_docs]
    selected_docs: List[str] = []
    if doc_names:
        selected_docs = st.multiselect(
            "Filter by specific policy documents (leave empty to search all indexed PDFs)",
            options=doc_names,
            default=[],
        )

    st.text_area(
        "Describe a situation, operational action, or compliance question",
        key="situation_text",
        height=130,
        placeholder=(
            "Example: An employee shared a customer spreadsheet with an external vendor "
            "via personal email without encryption or manager approval. Is this compliant?"
        ),
    )

    sample_col1, sample_col2, sample_col3, _ = st.columns([1.2, 1.2, 1.2, 1.4])
    if sample_col1.button("Sample: Data Sharing", use_container_width=True):
        st.session_state["situation_text"] = (
            "An employee emailed unencrypted customer records to an external contractor "
            "using a personal email account."
        )
        st.rerun()
    if sample_col2.button("Sample: Access Control", use_container_width=True):
        st.session_state["situation_text"] = (
            "All remote staff authenticate using SSO with multi-factor authentication enabled "
            "and sessions lock after 15 minutes of inactivity."
        )
        st.rerun()
    if sample_col3.button("Sample: Policy Gap", use_container_width=True):
        st.session_state["situation_text"] = (
            "Can our engineering team deploy an experimental autonomous AI agent in production "
            "without prior security review?"
        )
        st.rerun()

    run_btn = st.button("🔍 Assess Compliance", type="primary", use_container_width=False)

    if run_btn:
        query = (st.session_state.get("situation_text") or "").strip()
        if not query:
            st.error("Please enter a situation or compliance question before running the assessment.")
        elif not indexed_docs:
            st.error("No policy documents are indexed yet. Upload PDFs in the **Policy Library** tab.")
        elif not api_key:
            st.error("Gemini API key is missing. Set `GOOGLE_API_KEY` in `.env` or enter it in the sidebar.")
        else:
            try:
                with st.spinner("Searching relevant policy sections and analyzing with Gemini..."):
                    active_store = _get_vector_store(api_key, selected_embedding)
                    retrieved = active_store.similarity_search(
                        query=query,
                        top_k=top_k,
                        document_filter=selected_docs or None,
                    )
                    llm = build_gemini_llm(
                        api_key=api_key,
                        model_name=selected_model,
                        temperature=temperature,
                    )
                    engine = ComplianceAssessmentEngine(llm=llm, model_name=selected_model)
                    result = engine.assess(query=query, retrieved_chunks=retrieved)

                st.session_state["latest_result"] = result
                st.session_state["history"].insert(
                    0,
                    {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "result": result,
                    },
                )
            except (APIKeyError, MissingDocumentsError, GeminiAPIError, ComplianceSystemError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(str(classify_gemini_error(exc)))

    if st.session_state.get("latest_result") is not None:
        st.markdown("---")
        _render_result(st.session_state["latest_result"])


# ---- TAB 2: POLICY LIBRARY ----
with tab_library:
    st.subheader("Upload & Index Policy PDF Documents")
    st.write(
        "Upload one or more text-based policy PDFs. Each document is validated, parsed with PyPDF, "
        "split into overlapping chunks, embedded via Gemini, and stored locally in FAISS."
    )

    flash = st.session_state.pop("library_flash", None)
    if flash:
        level, message = flash
        if level == "success":
            st.success(message)
        elif level == "info":
            st.info(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.error(message)

    uploaded_files = st.file_uploader(
        "Select policy PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {cfg.max_file_size_mb} MB per file. Duplicate PDFs are skipped automatically.",
    )

    col_idx, col_clr = st.columns([1.4, 1])
    index_btn = col_idx.button("📥 Extract, Chunk & Index in FAISS", type="primary", use_container_width=True)
    clear_btn = col_clr.button(
        "🗑️ Clear Policy Knowledge Base",
        disabled=not indexed_docs,
        use_container_width=True,
    )

    if index_btn:
        if not uploaded_files:
            st.warning("Please choose at least one PDF file to index.")
        elif not api_key:
            st.error(
                "Gemini API key is required to generate embeddings. "
                "Add `GOOGLE_API_KEY` to `.env` or enter it in the sidebar."
            )
        else:
            file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
            with st.spinner("Validating, extracting, chunking, and embedding policy PDFs..."):
                chunks, summaries, skipped, errors = process_uploaded_pdfs(
                    files=file_payloads,
                    existing_hashes=store.existing_hashes,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    max_file_size_mb=cfg.max_file_size_mb,
                )

                for msg in skipped:
                    st.info(msg)
                for err in errors:
                    st.error(f"PDF Error: {err}")

                if chunks:
                    try:
                        active_store = _get_vector_store(api_key, selected_embedding)
                        added_count = active_store.add_documents(
                            chunks=chunks,
                            summaries=summaries,
                            embedding_model=selected_embedding,
                        )
                        notes = skipped + [f"PDF Error: {e}" for e in errors]
                        detail = f" ({'; '.join(notes)})" if notes else ""
                        st.session_state["library_flash"] = (
                            "success",
                            f"Successfully indexed **{len(summaries)}** document(s) "
                            f"(**{added_count}** searchable chunks) in FAISS.{detail}",
                        )
                        st.rerun()
                    except (APIKeyError, GeminiAPIError, ComplianceSystemError) as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(str(classify_gemini_error(exc)))
                elif not errors and not skipped:
                    st.warning("No new readable content was extracted from the uploaded files.")

    if clear_btn:
        store.clear()
        st.session_state["latest_result"] = None
        st.session_state["library_flash"] = (
            "success",
            "Policy knowledge base and FAISS index have been cleared.",
        )
        st.rerun()

    st.markdown("---")
    st.subheader("Currently Indexed Policies")
    if indexed_docs:
        st.dataframe(
            [
                {
                    "Document": d["filename"],
                    "Pages": d["page_count"],
                    "Characters": f"{d['char_count']:,}",
                    "Chunks": d["chunk_count"],
                    "SHA-256 (short)": d["sha256"][:12],
                }
                for d in indexed_docs
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Your policy library is currently empty.")


# ---- TAB 3: ASSESSMENT HISTORY ----
with tab_history:
    st.subheader("Session Assessment History")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No assessments run in this session yet.")
    else:
        status_filter = st.multiselect(
            "Filter by verdict",
            options=[s.value for s in ComplianceStatus],
            default=[s.value for s in ComplianceStatus],
        )
        filtered = [h for h in history if h["result"].status.value in status_filter]

        export_payload = [
            {"timestamp": h["timestamp"], **h["result"].model_dump()} for h in filtered
        ]
        st.download_button(
            "Export Filtered History (JSON)",
            data=json.dumps(export_payload, indent=2),
            file_name=f"compliance_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )

        for idx, item in enumerate(filtered, start=1):
            res: AssessmentResult = item["result"]
            _, icon = get_verdict_style(res.status.value)
            with st.expander(
                f"{icon} [{res.status.value}] {res.query[:95]}{'...' if len(res.query) > 95 else ''} "
                f"— {item['timestamp']} ({res.evidence.level.value} evidence)"
            ):
                st.write(f"**Full Query:** {res.query}")
                st.write(f"**Explanation:** {res.explanation}")
                if res.recommendations:
                    st.write("**Recommendations:**")
                    for rec in res.recommendations:
                        st.markdown(f"- {rec}")
