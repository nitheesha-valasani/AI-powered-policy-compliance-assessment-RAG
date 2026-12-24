"""FAISS vector store management with Gemini embeddings and manifest tracking."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.exceptions import APIKeyError, GeminiAPIError, MissingDocumentsError
from src.schemas import ProcessedDocumentSummary, RetrievedChunk


def classify_gemini_error(exc: Exception) -> Exception:
    """Map raw SDK / network exceptions to clear domain exceptions."""
    msg = str(exc)
    lower = msg.lower()

    if any(
        token in lower
        for token in (
            "api key not valid",
            "api_key_invalid",
            "invalid api key",
            "unauthenticated",
            "permission denied",
            "401",
            "403",
        )
    ):
        return APIKeyError(
            "Gemini API key was rejected. Verify your GOOGLE_API_KEY in .env or the sidebar."
        )

    if any(token in lower for token in ("429", "quota", "rate limit", "resource_exhausted")):
        return GeminiAPIError(
            "Gemini API rate limit or quota exceeded. Wait a moment and retry, "
            "or check your Google AI Studio usage quota."
        )

    if any(token in lower for token in ("not found", "404", "is not supported")):
        return GeminiAPIError(
            f"The selected Gemini model is unavailable or unsupported for this operation ({msg})."
        )

    if any(
        token in lower
        for token in ("timeout", "timed out", "connection", "network", "dns", "unavailable")
    ):
        return GeminiAPIError(
            "Network error while contacting Gemini API. Check your internet connection and try again."
        )

    return GeminiAPIError(f"Gemini API error: {msg}")


def build_gemini_embeddings(
    api_key: str,
    embedding_model: str = "gemini-embedding-001",
) -> GoogleGenerativeAIEmbeddings:
    """Create a configured GoogleGenerativeAIEmbeddings instance without hardcoding keys."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise APIKeyError(
            "Missing Gemini API key. Add GOOGLE_API_KEY to your .env file or enter it in the sidebar."
        )

    return GoogleGenerativeAIEmbeddings(
        model=embedding_model,
        google_api_key=cleaned_key,
    )


def distance_to_similarity_indicator(distance: float) -> float:
    """Convert non-negative FAISS L2 distance into a bounded [0, 1] relative indicator.

    Note: This is a monotonic heuristic similarity scale for UX display,
    NOT a calibrated probability of relevance or legal accuracy.
    """
    safe_dist = max(0.0, float(distance))
    return round(1.0 / (1.0 + safe_dist), 4)


class PolicyVectorStore:
    """Manages local persistence, indexing, and semantic search over policy PDFs."""

    def __init__(
        self,
        index_dir: Path,
        manifest_path: Path,
        embeddings: Optional[Embeddings] = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.manifest_path = Path(manifest_path)
        self.embeddings = embeddings
        self._store: Optional[FAISS] = None
        self._manifest: dict = self._load_manifest()

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "documents": [],
            "embedding_model": None,
            "total_chunks": 0,
            "updated_at": None,
        }

    def _save_manifest(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2),
            encoding="utf-8",
        )

    @property
    def indexed_documents(self) -> List[dict]:
        return list(self._manifest.get("documents", []))

    @property
    def existing_hashes(self) -> set[str]:
        return {doc["sha256"] for doc in self.indexed_documents if doc.get("sha256")}

    @property
    def total_chunks(self) -> int:
        return int(self._manifest.get("total_chunks", 0))

    @property
    def is_available_on_disk(self) -> bool:
        return (self.index_dir / "index.faiss").exists() and (
            self.index_dir / "index.pkl"
        ).exists()

    def has_documents(self) -> bool:
        return self._store is not None or (
            self.is_available_on_disk and len(self.indexed_documents) > 0
        )

    def _require_embeddings(self) -> Embeddings:
        if self.embeddings is None:
            raise APIKeyError(
                "Gemini embeddings are not initialized. Provide a valid GOOGLE_API_KEY."
            )
        return self.embeddings

    def load(self) -> Optional[FAISS]:
        """Load persisted FAISS index created locally by this application."""
        if self._store is not None:
            return self._store
        if not self.is_available_on_disk:
            return None

        emb = self._require_embeddings()
        # allow_dangerous_deserialization is restricted solely to the local
        # index.pkl generated by this application inside data/faiss_index/.
        try:
            self._store = FAISS.load_local(
                folder_path=str(self.index_dir),
                embeddings=emb,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            raise GeminiAPIError(
                f"Failed to load the local FAISS index ({exc}). "
                "Try clearing the knowledge base and re-uploading your policy PDFs."
            ) from exc
        return self._store

    def add_documents(
        self,
        chunks: List[Document],
        summaries: List[ProcessedDocumentSummary],
        embedding_model: str = "gemini-embedding-001",
    ) -> int:
        """Embed policy chunks and add them to FAISS, persisting to disk."""
        if not chunks:
            return 0

        emb = self._require_embeddings()

        # If switching embedding models on an existing store, warn explicitly
        existing_model = self._manifest.get("embedding_model")
        if existing_model and existing_model != embedding_model and self.is_available_on_disk:
            raise GeminiAPIError(
                f"Existing FAISS index was built with '{existing_model}', not '{embedding_model}'. "
                "Clear the knowledge base before changing embedding models."
            )

        try:
            if self._store is None and self.is_available_on_disk:
                self.load()

            if self._store is None:
                self._store = FAISS.from_documents(documents=chunks, embedding=emb)
            else:
                self._store.add_documents(chunks)

            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._store.save_local(str(self.index_dir))
        except (APIKeyError, GeminiAPIError):
            raise
        except Exception as exc:
            raise classify_gemini_error(exc) from exc

        docs_meta = list(self._manifest.get("documents", []))
        for s in summaries:
            docs_meta.append(s.model_dump())

        self._manifest["documents"] = docs_meta
        self._manifest["embedding_model"] = embedding_model
        self._manifest["total_chunks"] = sum(d["chunk_count"] for d in docs_meta)
        self._save_manifest()
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        document_filter: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve the top-K semantically relevant policy chunks from FAISS."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Please enter a situation or compliance question.")

        if not self.has_documents():
            raise MissingDocumentsError(
                "No policy PDFs are indexed yet. Upload and index at least one policy PDF first."
            )

        store = self.load()
        if store is None:
            raise MissingDocumentsError(
                "FAISS index not found. Upload and index at least one policy PDF first."
            )

        # Fetch a slightly wider candidate pool when filtering by document name
        fetch_k = max(top_k * 4, top_k) if document_filter else top_k

        try:
            raw_results = store.similarity_search_with_score(cleaned_query, k=fetch_k)
        except Exception as exc:
            raise classify_gemini_error(exc) from exc

        allowed = set(document_filter) if document_filter else None
        retrieved: List[RetrievedChunk] = []

        for doc, distance in raw_results:
            meta = doc.metadata or {}
            doc_name = str(meta.get("document_name", "Unknown Policy"))
            if allowed and doc_name not in allowed:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", f"CHUNK-{len(retrieved) + 1}")),
                    document_name=doc_name,
                    page_number=int(meta.get("page_number", 0)),
                    content=doc.page_content,
                    distance=round(float(distance), 4),
                    similarity_indicator=distance_to_similarity_indicator(distance),
                )
            )
            if len(retrieved) >= top_k:
                break

        if not retrieved:
            raise MissingDocumentsError(
                "No matching policy excerpts found for the selected document filter. "
                "Try expanding the filter to include all uploaded policies."
            )

        return retrieved

    def clear(self) -> None:
        """Delete the local FAISS index and reset the document manifest."""
        self._store = None
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir, ignore_errors=True)
        self._manifest = {
            "documents": [],
            "embedding_model": None,
            "total_chunks": 0,
            "updated_at": None,
        }
