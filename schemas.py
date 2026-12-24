"""Pydantic schemas for structured compliance verdicts, citations, and evidence."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class ComplianceStatus(str, Enum):
    COMPLIANT = "Compliant"
    NON_COMPLIANT = "Non-Compliant"
    NEEDS_REVIEW = "Needs Review"


class EvidenceLevel(str, Enum):
    STRONG = "Strong"
    MODERATE = "Moderate"
    LIMITED = "Limited"


class PolicyReference(BaseModel):
    """A single cited excerpt linking a verdict back to an uploaded policy PDF."""

    chunk_id: str = Field(..., description="Identifier of the retrieved policy chunk.")
    document_name: str = Field(..., description="Original PDF filename.")
    page_number: Optional[int] = Field(
        default=None, description="1-based page number where the clause appears."
    )
    excerpt: str = Field(..., description="Short verbatim quote from the policy clause.")
    relevance_note: str = Field(
        default="", description="Why this clause supports the compliance determination."
    )
    verified_in_source: bool = Field(
        default=False,
        description="Set programmatically when excerpt text matches the retrieved chunk.",
    )


class RetrievedChunk(BaseModel):
    """Internal representation of a policy chunk returned by FAISS semantic search."""

    chunk_id: str
    document_name: str
    page_number: int
    content: str
    distance: float = Field(
        ..., description="Raw FAISS L2 distance (lower means closer)."
    )
    similarity_indicator: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized relative retrieval indicator: 1 / (1 + distance).",
    )


class EvidenceIndicator(BaseModel):
    """Non-probabilistic indicator reflecting retrieval quality and citation alignment."""

    level: EvidenceLevel
    score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Composite heuristic index (0-100), NOT a guaranteed probability.",
    )
    retrieval_alignment: float = Field(
        ..., ge=0.0, le=1.0, description="Average similarity indicator of top chunks."
    )
    citation_verification_rate: float = Field(
        ..., ge=0.0, le=1.0, description="Fraction of cited excerpts matched verbatim."
    )
    model_coverage_signal: str = Field(
        ..., description="Model self-assessment of clause coverage: High | Medium | Low."
    )
    summary_note: str = Field(
        ...,
        description="Plain-language explanation reminding users this is not a probability.",
    )


class LLMAssessmentPayload(BaseModel):
    """Strict JSON schema requested from Gemini during compliance analysis."""

    status: ComplianceStatus = Field(
        ...,
        description="Must be exactly one of: Compliant, Non-Compliant, Needs Review.",
    )
    explanation: str = Field(
        ...,
        description="Clear, concise reasoning grounded strictly in the retrieved policy text.",
    )
    supporting_references: List[PolicyReference] = Field(
        default_factory=list,
        description="Verbatim excerpts from retrieved policy chunks supporting this verdict.",
    )
    recommendations: List[str] = Field(
        default_factory=list,
        description="Actionable next steps, remediation items, or follow-up questions.",
    )
    evidence_coverage: str = Field(
        default="Medium",
        description="Qualitative policy coverage: High, Medium, or Low.",
    )
    missing_context_notes: List[str] = Field(
        default_factory=list,
        description="Facts missing from the user situation or policy corpus, if any.",
    )


class AssessmentResult(BaseModel):
    """Complete result object displayed in the Streamlit dashboard."""

    query: str
    status: ComplianceStatus
    explanation: str
    supporting_references: List[PolicyReference]
    recommendations: List[str]
    missing_context_notes: List[str]
    evidence: EvidenceIndicator
    retrieved_chunks: List[RetrievedChunk]
    model_name: str
    disclaimer: str = (
        "This assessment is AI-assisted decision support grounded in the uploaded policy "
        "documents. It is not legal advice, a formal audit opinion, or a guaranteed "
        "probability of compliance. Verify high-impact decisions with qualified reviewers."
    )


class ProcessedDocumentSummary(BaseModel):
    """Summary metadata for each processed policy PDF."""

    filename: str
    sha256: str
    page_count: int
    char_count: int
    chunk_count: int
