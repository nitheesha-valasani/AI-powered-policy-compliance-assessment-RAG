"""Offline unit tests for PDF ingestion, FAISS search, verification, and error handling."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
from langchain_core.embeddings import Embeddings

from src.compliance_engine import (
    ComplianceAssessmentEngine,
    compute_evidence_indicator,
    extract_json_object,
    verify_citations,
)
from src.exceptions import (
    APIKeyError,
    EmptyDocumentError,
    GeminiAPIError,
    InvalidPDFError,
    MissingDocumentsError,
)
from src.pdf_processor import (
    chunk_policy_pages,
    extract_pages_from_pdf,
    process_uploaded_pdfs,
    validate_pdf_bytes,
)
from src.schemas import (
    ComplianceStatus,
    EvidenceLevel,
    PolicyReference,
    RetrievedChunk,
)
from src.vector_store import PolicyVectorStore, classify_gemini_error


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF containing extractable text (pure Python)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> "
        b"/MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)


class DeterministicFakeEmbeddings(Embeddings):
    """Lightweight bag-of-words hashed embeddings for offline FAISS testing."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for word in text.lower().split():
            cleaned = "".join(ch for ch in word if ch.isalnum())
            if not cleaned:
                continue
            vec[hash(cleaned) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class FakeLLM:
    """Stub LLM recording prompts and returning predefined response text."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        return SimpleNamespace(content=self.response_text)


# ---------------------------------------------------------------------------
# PDF Validation, Extraction & Chunking
# ---------------------------------------------------------------------------
def test_validate_pdf_rejects_bad_inputs():
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes("policy.txt", b"%PDF-1.4 content")
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes("empty.pdf", b"")
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes("fake.pdf", b"not actually a pdf")
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes("huge.pdf", b"%PDF-1.4" + b"x" * (2 * 1024 * 1024), max_file_size_mb=1)


def test_extract_and_chunk_valid_pdf():
    sample = (
        "Section 4.1 Data Encryption Policy. All customer spreadsheets and personal data "
        "MUST be encrypted in transit using TLS 1.3 and must never be transmitted via personal email."
    )
    pdf_bytes = _build_minimal_pdf(sample)
    pages, digest, total_pages = extract_pages_from_pdf("security_policy.pdf", pdf_bytes)

    assert total_pages == 1
    assert len(digest) == 64
    assert "encrypted in transit" in pages[0][1]

    chunks, summary = chunk_policy_pages(
        filename="security_policy.pdf",
        pages=pages,
        sha256=digest,
        total_pages=total_pages,
        chunk_size=400,
        chunk_overlap=50,
    )
    assert len(chunks) == 1
    assert summary.chunk_count == 1
    assert chunks[0].metadata["document_name"] == "security_policy.pdf"
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].metadata["chunk_id"].startswith("security_policy-")


def test_extract_pdf_with_no_text_raises_empty_error():
    pdf_bytes = _build_minimal_pdf("")
    with pytest.raises(EmptyDocumentError):
        extract_pages_from_pdf("blank.pdf", pdf_bytes)


def test_batch_pdf_skips_duplicates_and_collects_errors():
    valid_pdf = _build_minimal_pdf(
        "Employees must use multi-factor authentication for all remote VPN access sessions."
    )
    chunks, summaries, skipped, errors = process_uploaded_pdfs(
        files=[
            ("access.pdf", valid_pdf),
            ("access_copy.pdf", valid_pdf),
            ("broken.pdf", b"corrupt bytes"),
        ],
        chunk_size=400,
        chunk_overlap=50,
    )
    assert len(summaries) == 1
    assert len(chunks) == 1
    assert len(skipped) == 1
    assert len(errors) == 1


# ---------------------------------------------------------------------------
# FAISS Vector Store
# ---------------------------------------------------------------------------
def test_faiss_store_index_search_persist_filter_and_clear(tmp_path: Path):
    index_dir = tmp_path / "faiss_index"
    manifest_path = index_dir / "index_manifest.json"
    emb = DeterministicFakeEmbeddings()

    store = PolicyVectorStore(index_dir=index_dir, manifest_path=manifest_path, embeddings=emb)
    with pytest.raises(MissingDocumentsError):
        store.similarity_search("encryption requirements")

    pdf_a = _build_minimal_pdf(
        "Customer data must be encrypted in transit and never sent through personal email accounts."
    )
    pdf_b = _build_minimal_pdf(
        "Annual leave requests must be submitted in the HR portal ten days before departure."
    )
    chunks, summaries, _, errors = process_uploaded_pdfs(
        [("security.pdf", pdf_a), ("hr.pdf", pdf_b)],
        chunk_size=400,
        chunk_overlap=50,
    )
    assert not errors

    added = store.add_documents(chunks, summaries, embedding_model="fake-emb")
    assert added == 2
    assert store.total_chunks == 2

    # Reload fresh instance from disk
    reloaded = PolicyVectorStore(index_dir=index_dir, manifest_path=manifest_path, embeddings=emb)
    hits = reloaded.similarity_search("encrypted customer email", top_k=2)
    assert len(hits) == 2
    assert all(0.0 <= h.similarity_indicator <= 1.0 for h in hits)

    filtered = reloaded.similarity_search("leave portal", top_k=2, document_filter=["hr.pdf"])
    assert len(filtered) == 1
    assert filtered[0].document_name == "hr.pdf"

    reloaded.clear()
    assert not reloaded.has_documents()


# ---------------------------------------------------------------------------
# Citation Verification, Evidence Indicator & Compliance Engine
# ---------------------------------------------------------------------------
def test_verify_citations_and_evidence_indicator():
    chunks = [
        RetrievedChunk(
            chunk_id="SEC-123-P2-C01",
            document_name="security.pdf",
            page_number=2,
            content="All customer records must be encrypted in transit using approved corporate channels.",
            distance=0.25,
            similarity_indicator=0.80,
        )
    ]
    refs = [
        PolicyReference(
            chunk_id="SEC-123-P2-C01",
            document_name="security.pdf",
            page_number=2,
            excerpt="All customer records must be encrypted in transit",
            relevance_note="Mandates encryption.",
        ),
        PolicyReference(
            chunk_id="SEC-123-P2-C01",
            document_name="security.pdf",
            page_number=2,
            excerpt="Fabricated clause that does not exist anywhere in source text.",
            relevance_note="Hallucinated test quote.",
        ),
    ]

    verified = verify_citations(refs, chunks)
    assert verified[0].verified_in_source is True
    assert verified[1].verified_in_source is False

    indicator = compute_evidence_indicator(
        retrieved_chunks=chunks,
        verified_references=verified,
        model_coverage="High",
        status=ComplianceStatus.NON_COMPLIANT,
    )
    assert indicator.citation_verification_rate == 0.5
    assert "NOT a guaranteed probability" in indicator.summary_note
    assert indicator.level in {EvidenceLevel.STRONG, EvidenceLevel.MODERATE}


def test_engine_parses_fenced_json_and_preserves_delimiters():
    chunks = [
        RetrievedChunk(
            chunk_id="SEC-AAA-P1-C01",
            document_name="security.pdf",
            page_number=1,
            content="Customer spreadsheets must not be sent using unencrypted personal email accounts.",
            distance=0.2,
            similarity_indicator=0.83,
        )
    ]
    payload = {
        "status": "Non-Compliant",
        "explanation": "Sending unencrypted customer spreadsheets via personal email violates Section 1.",
        "supporting_references": [
            {
                "chunk_id": "SEC-AAA-P1-C01",
                "document_name": "security.pdf",
                "page_number": 1,
                "excerpt": "Customer spreadsheets must not be sent using unencrypted personal email accounts.",
                "relevance_note": "Directly prohibits this action.",
            }
        ],
        "recommendations": ["Use the approved encrypted file-sharing portal.", "Report the incident to IT Security."],
        "evidence_coverage": "High",
        "missing_context_notes": [],
    }
    fake_llm = FakeLLM(f"```json\n{json.dumps(payload)}\n```")
    engine = ComplianceAssessmentEngine(llm=fake_llm, model_name="gemini-2.0-flash")

    result = engine.assess("Employee emailed customer spreadsheet via Gmail.", chunks)
    assert result.status == ComplianceStatus.NON_COMPLIANT
    assert result.supporting_references[0].verified_in_source is True
    assert result.evidence.level == EvidenceLevel.STRONG
    assert "<POLICY_CONTEXT>" in fake_llm.last_messages[1].content
    assert "<USER_SITUATION>" in fake_llm.last_messages[1].content


def test_extract_json_handles_malformed_output():
    with pytest.raises(GeminiAPIError):
        extract_json_object("No JSON object here at all.")
    with pytest.raises(GeminiAPIError):
        extract_json_object("")


def test_classify_gemini_errors():
    assert isinstance(classify_gemini_error(RuntimeError("401 API_KEY_INVALID")), APIKeyError)
    assert isinstance(classify_gemini_error(RuntimeError("429 Resource_Exhausted quota")), GeminiAPIError)
    assert isinstance(classify_gemini_error(RuntimeError("Connection timed out")), GeminiAPIError)
