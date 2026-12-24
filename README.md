# PolicyGuard RAG — AI-Powered Policy Compliance Assessment System

A clean, modular **Retrieval-Augmented Generation (RAG)** dashboard built with **Python**, **Streamlit**, **LangChain**, **Google Gemini API**, **FAISS**, and **PyPDF**.

Upload any policy PDFs, index them semantically in a local FAISS vector database, and evaluate operational situations or compliance questions with grounded **Compliant**, **Non-Compliant**, or **Needs Review** verdicts, verified verbatim citations, actionable recommendations, and a transparent **non-probabilistic evidence indicator**.

---

## Features

- **Modern Streamlit Dashboard:** 3-tab interface (*Compliance Assessment*, *Policy Library*, *Assessment History*) with live KPIs, status-coded verdict banners, expandable retrieved excerpts, and Markdown/JSON report downloads.
- **Robust PDF Ingestion (`PyPDF`):** Validates file extension, magic header (`%PDF-`), file size, encryption, corruption, and empty/image-only PDFs without crashing batch uploads. Automatically skips duplicate files via SHA-256 hashing.
- **Meaningful Chunking (`LangChain`):** Uses `RecursiveCharacterTextSplitter` respecting paragraph and sentence boundaries with configurable chunk size and overlap, preserving document name, page number, and deterministic `chunk_id`.
- **Semantic Vector Search (`FAISS` + Gemini Embeddings):** Stores embeddings locally under `data/faiss_index/` with document manifest tracking and optional document-level filtering.
- **Grounded Gemini Analysis:** Structured JSON output schema enforcing closed-world grounding, XML delimiter isolation (`<POLICY_CONTEXT>` / `<USER_SITUATION>`), and three exact statuses: `Compliant`, `Non-Compliant`, and `Needs Review`.
- **Programmatic Citation Verification:** Checks whether each cited quote actually appears in the retrieved policy excerpt and badges it honestly as *Verified in source* or *Verify manually*.
- **Non-Probabilistic Evidence Indicator:** Displays a composite heuristic index (`Strong`, `Moderate`, or `Limited`) combining retrieval similarity, verified quote rate, and model coverage—explicitly labeled as **NOT a guaranteed probability**.
- **Comprehensive Error Handling:** Friendly guidance for missing documents, invalid/encrypted/scanned PDFs, missing/invalid API keys, rate limits (`429`), unavailable models, network timeouts, and malformed LLM outputs.

---

## Project Structure

```text
policy-compliance-rag/
├── app.py                     # Modern Streamlit dashboard UI
├── config.py                  # Central .env-backed configuration (no hardcoded keys)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes .env, local FAISS index, caches
├── README.md                  # Documentation & setup instructions
├── src/
│   ├── __init__.py
│   ├── exceptions.py          # Custom error classes
│   ├── schemas.py             # Pydantic models for verdicts, citations & evidence
│   ├── pdf_processor.py       # PyPDF validation, extraction & LangChain chunking
│   ├── vector_store.py        # FAISS index persistence, search & Gemini error mapping
│   ├── compliance_engine.py   # Gemini RAG prompt, JSON parsing, verifier & evidence meter
│   └── ui_styles.py           # Custom CSS styling and visual helpers
└── tests/
    ├── __init__.py
    └── test_pipeline.py       # Unit tests for PDF, FAISS, verifier & error handling
```

---

## Setup & Installation

### 1. Prerequisites
- Python **3.10+** (Python 3.11+ recommended)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
cd policy-compliance-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd policy-compliance-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key (Never Hardcode!)

Copy `.env.example` to `.env` and add your API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

Alternatively, you can leave `.env` unset and paste your key into the **sidebar password field** at runtime (held in session memory only, never saved to disk).

---

## Running the Application

```powershell
streamlit run app.py
```

Open the URL printed in the terminal (default: `http://localhost:8501`).

### Typical Workflow
1. Open the **Policy Library (Upload & Index)** tab.
2. Upload one or more text-based policy PDFs (e.g., Security Policy, HR Handbook, Privacy Policy).
3. Click **Extract, Chunk & Index in FAISS**.
4. Switch to the **Compliance Assessment** tab.
5. Enter a scenario or question (or click a sample scenario button) and click **Assess Compliance**.
6. Review the verdict (`Compliant`, `Non-Compliant`, or `Needs Review`), evidence indicator, explanation, verified policy references, and recommendations.
7. Optionally export the assessment as **Markdown** or **JSON**.

---

## Running Tests

The unit test suite runs offline using synthetic PDFs, deterministic fake embeddings, and mock LLM responses (no API key or internet required):

```powershell
pytest -v
```

---

## Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| `API key was rejected` | Double-check `GOOGLE_API_KEY` in `.env` or re-enter it in the sidebar without extra quotes/spaces. |
| `rate limit or quota exceeded (429)` | Wait briefly and retry, reduce batch upload size, or switch to a lower-traffic Gemini model tier in the sidebar. |
| `No extractable text found` | The uploaded PDF is likely scanned/image-only. Run OCR (e.g., Adobe Acrobat / Tesseract) before uploading. |
| `Existing FAISS index was built with ...` | Click **Clear Policy Knowledge Base** in the Policy Library tab before switching embedding models. |
| `python` not found on Windows | Install Python 3.11+ from python.org and enable **"Add python.exe to PATH"** during installation. |

---

## Security & Governance Notes

- **No hardcoded secrets:** API keys are read only from environment variables (`.env`) or in-memory Streamlit session input. `.env` and `data/faiss_index/` are gitignored.
- **Prompt-injection isolation:** Retrieved policy text and user-submitted scenarios are separated via explicit `<POLICY_CONTEXT>` and `<USER_SITUATION>` delimiters.
- **Decision support disclaimer:** Automated assessments are AI-assisted guidance grounded in uploaded PDFs. They are **not** legal advice, formal audit certification, or a guaranteed probability of compliance.
