"""PDF validation, text extraction (PyPDF), and meaningful chunking (LangChain)."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Iterable, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from src.exceptions import EmptyDocumentError, InvalidPDFError
from src.schemas import ProcessedDocumentSummary


_PDF_MAGIC = b"%PDF-"


def _clean_text(raw: str) -> str:
    """Normalize PDF artifacts while preserving paragraph structure."""
    if not raw:
        return ""
    # Replace non-breaking spaces and null bytes
    text = raw.replace("\x00", "").replace("\xa0", " ")
    # Join hyphenated line breaks typical in multi-column PDFs (e.g., "compli-\nance")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Collapse excessive spaces/tabs on a single line
    text = re.sub(r"[ \t]+", " ", text)
    # Preserve double newlines as paragraph breaks; collapse 3+ newlines
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def validate_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_file_size_mb: int = 25,
) -> str:
    """Validate uploaded PDF bytes and return their SHA-256 hex digest."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise InvalidPDFError(
            f"'{filename or 'unknown'}' is not a PDF file. Please upload .pdf documents only."
        )

    if not file_bytes:
        raise InvalidPDFError(f"'{filename}' is empty (0 bytes).")

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise InvalidPDFError(
            f"'{filename}' exceeds the {max_file_size_mb} MB size limit "
            f"({len(file_bytes) / (1024 * 1024):.1f} MB)."
        )

    if not file_bytes.lstrip()[:16].startswith(_PDF_MAGIC):
        raise InvalidPDFError(
            f"'{filename}' does not appear to be a valid PDF (missing %PDF- header)."
        )

    return hashlib.sha256(file_bytes).hexdigest()


def extract_pages_from_pdf(
    filename: str,
    file_bytes: bytes,
    max_file_size_mb: int = 25,
) -> Tuple[List[Tuple[int, str]], str, int]:
    """Extract cleaned text per page from PDF bytes using PyPDF.

    Returns:
        (pages, sha256_digest, total_page_count)
        where `pages` is a list of `(1-based page_number, cleaned_text)`.
    """
    digest = validate_pdf_bytes(filename, file_bytes, max_file_size_mb=max_file_size_mb)

    try:
        reader = PdfReader(io.BytesIO(file_bytes), strict=False)
    except (PdfReadError, ValueError, OSError) as exc:
        raise InvalidPDFError(
            f"Could not parse '{filename}'. The PDF may be corrupted or malformed ({exc})."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise InvalidPDFError(
                    f"'{filename}' is password-protected. Please unlock it before uploading."
                )
        except Exception as exc:
            raise InvalidPDFError(
                f"'{filename}' is encrypted and could not be decrypted automatically."
            ) from exc

    try:
        total_pages = len(reader.pages)
    except (PdfReadError, FileNotDecryptedError, ValueError) as exc:
        raise InvalidPDFError(
            f"Could not read page structure in '{filename}': {exc}"
        ) from exc

    if total_pages == 0:
        raise EmptyDocumentError(f"'{filename}' contains zero pages.")

    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = _clean_text(page.extract_text() or "")
        except Exception:
            page_text = ""
        if page_text:
            pages.append((idx, page_text))

    if not pages:
        raise EmptyDocumentError(
            f"No extractable text found in '{filename}'. "
            "It may be a scanned/image-only PDF that requires OCR before uploading."
        )

    return pages, digest, total_pages


def chunk_policy_pages(
    filename: str,
    pages: List[Tuple[int, str]],
    sha256: str,
    total_pages: int,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> Tuple[List[Document], ProcessedDocumentSummary]:
    """Split extracted PDF pages into overlapping semantic-boundary chunks."""
    if chunk_size < 200:
        raise ValueError("chunk_size must be at least 200 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(filename).stem).strip("_")[:18] or "POLICY"
    short_hash = sha256[:6].upper()

    documents: List[Document] = []
    total_chars = 0

    for page_num, page_text in pages:
        total_chars += len(page_text)
        raw_chunks = splitter.split_text(page_text)
        for c_idx, chunk_text in enumerate(raw_chunks, start=1):
            cleaned = chunk_text.strip()
            if len(cleaned) < 25:
                continue
            chunk_id = f"{stem}-{short_hash}-P{page_num}-C{c_idx:02d}"
            documents.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "chunk_id": chunk_id,
                        "document_name": filename,
                        "page_number": page_num,
                        "chunk_index": c_idx,
                        "sha256": sha256,
                    },
                )
            )

    if not documents:
        raise EmptyDocumentError(
            f"'{filename}' did not yield enough readable text to build searchable chunks."
        )

    summary = ProcessedDocumentSummary(
        filename=filename,
        sha256=sha256,
        page_count=total_pages,
        char_count=total_chars,
        chunk_count=len(documents),
    )
    return documents, summary


def process_uploaded_pdfs(
    files: Iterable[Tuple[str, bytes]],
    existing_hashes: set[str] | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    max_file_size_mb: int = 25,
) -> Tuple[List[Document], List[ProcessedDocumentSummary], List[str], List[str]]:
    """Process a batch of (filename, bytes) PDFs without halting on individual errors.

    Returns:
        (all_chunks, summaries, skipped_messages, error_messages)
    """
    seen_hashes = set(existing_hashes or set())
    all_chunks: List[Document] = []
    summaries: List[ProcessedDocumentSummary] = []
    skipped: List[str] = []
    errors: List[str] = []

    for filename, file_bytes in files:
        try:
            pages, digest, total_pages = extract_pages_from_pdf(
                filename=filename,
                file_bytes=file_bytes,
                max_file_size_mb=max_file_size_mb,
            )
            if digest in seen_hashes:
                skipped.append(f"'{filename}' was skipped (identical file already indexed).")
                continue
            chunks, summary = chunk_policy_pages(
                filename=filename,
                pages=pages,
                sha256=digest,
                total_pages=total_pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            seen_hashes.add(digest)
            all_chunks.extend(chunks)
            summaries.append(summary)
        except InvalidPDFError as exc:
            errors.append(str(exc))
        except Exception as exc:
            errors.append(f"Unexpected error processing '{filename}': {exc}")

    return all_chunks, summaries, skipped, errors
