# 🚀 RAG Copilot — Source-Cited Document Q&A Assistant

> **Eliminating AI hallucinations by linking every answer directly to clickable page citations, highlighted verbatim quotes, and real-time browser verification in a live split-screen viewer.**

`Multi-Format Support` • `Zero-Hallucination Guardrails` • `Hybrid RRF Search` • `Client-Side Quote Verification` • `Free-Tier Deployment Ready`

---

## ✨ Key Features (What Makes It Stand Out)

- 🔗 **Click-to-Verify Citations:** Clicking inline citation pills (e.g., `[1]`, `[2]`) jumps the side-by-side PDF viewer straight to that exact page, highlights the verbatim source quote (including multi-column table rows), draws a visual thread to the passage, and verifies in-browser whether the quote actually appears on that page (`Quote found` / `Partly found` / `Not found`).
- 🛡️ **Zero-Hallucination Trust Badges:** Displays a live verification verdict and confidence score (`Grounded` vs. `Not Found in Document`), strictly refuses to guess when facts aren't in the uploaded files, and lets you toggle between **Active Doc** and **All Docs** search right from the chat bar.
- 📂 **Universal Multi-Format Ingestion:** Upload PDFs, Word (`.docx`, `.doc`), Excel (`.xlsx`, `.xls`), PowerPoint (`.pptx`, `.ppt`), OpenDocument (`.odt`, `.odp`, `.ods`), RTF, Text/Markdown/CSV (`.txt`, `.md`, `.csv`), and Images (`.png`, `.jpg`, `.jpeg`) via **LibreOffice** headless conversion + **Pillow** + **Gemini Vision**, with automatic duplicate-chunk cleanup on re-upload.
- 🧠 **Hybrid Search & Resilient Failover:** Combines `gemini-embedding-001` vectors with `rank-bm25` keyword scoring via **Reciprocal Rank Fusion (RRF)**, Markdown table extraction, and math subscript normalization (`d_model`, `d_ff`), backed by a `429` rate-limit retry and automatic Gemini → Groq failover.

---

## 🏗️ How It Works

``` image

![RAG Copilot End-to-End Pipeline](./pipeline-diagram.png)

```

```text
┌───────────────────────────┐
│  1. Upload Any Document   │  PDF, Word, Excel, PPT, TXT/MD/CSV, PNG/JPG
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  2. Convert & Extract     │  LibreOffice / Pillow ➔ PDF
│     (converter + parser)  │  PyMuPDF (blocks + tables) + Gemini Vision OCR
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  3. Hybrid Vector Index   │  Qdrant + Gemini Embeddings (768-dim)
│     (vector_store.py)     │  + BM25 Keyword Scoring fused with RRF (top-8)
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  4. Grounded Generation   │  Gemini Flash fallback chain ➔ Groq Llama 3.3 70B
│     (rag_engine.py)       │  Strict JSON schema + zero-hallucination refusal
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  5. Split-Screen UI       │  Click [1], [2] ➔ Jump to page, highlight quote,
│     (index.html + PDF.js) │  draw citation thread, & verify quote in-browser
└───────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technologies Used |
|---|---|
| **Frontend** | Vanilla HTML/JS, Custom Dark-Mode CSS, Mozilla PDF.js, `marked`, `DOMPurify` |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, `httpx` |
| **Document & Vision Engine** | PyMuPDF (`fitz`), LibreOffice Headless (`soffice`), Pillow, Gemini Vision |
| **Retrieval & AI** | Qdrant (in-memory or Cloud), `rank-bm25` (RRF Hybrid), Google Gemini Flash + Groq (`llama-3.3-70b-versatile`) fallback |
| **Hosting** | Hugging Face Docker Spaces (port `7860`, single-container full-stack) |

---

## ⚡ Quickstart: Run Locally in 3 Minutes

### 1. Navigate to `backend/` and create a virtual environment
```powershell
cd backend
python -m venv .venv
```

### 2. Install dependencies
```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add your API key(s)
```powershell
copy .env.example .env   # macOS/Linux: cp .env.example .env
```
Open `backend/.env` and add your free keys:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```
*(Having both gives automatic failover if one provider hits a free-tier rate limit or temporary 503.)*

### 4. *(Optional)* Generate the sample contract PDF & start the server
```powershell
# Generate Enterprise_SaaS_Agreement.pdf
.\.venv\Scripts\python.exe generate_sample.py

# Start FastAPI on port 7860 (Windows PowerShell)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860

# macOS / Linux
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open **http://localhost:7860** in your browser!

> **Note:** Local `.docx`, `.pptx`, `.xlsx`, `.txt`, `.md`, and `.csv` uploads use **LibreOffice** (`soffice`). Without LibreOffice installed locally, `.pdf`, `.png`, `.jpg`, and `.jpeg` uploads still work out of the box.

---

## ☁️ Free Deployment Guide (Hugging Face Spaces)

1. **Create a Space:** Go to [huggingface.co/spaces](https://huggingface.co/spaces) → **Create new Space** → select **Docker** (Blank template) on the free CPU tier (16 GB RAM).
2. **Add Secrets:** Under **Settings → Variables and secrets**, add:
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY` *(recommended for automatic fallback)*
   - *(Optional)* `QDRANT_URL` and `QDRANT_API_KEY` for persistent cloud vector storage.
3. **Upload `backend/` Contents:** Push all files inside `backend/` (including `Dockerfile`, `requirements.txt`, `app/`, and `static/`) to the root of your Space repository.
4. **Go Live:** Hugging Face builds the Docker image (with LibreOffice, all Python packages, and the pre-baked `Enterprise_SaaS_Agreement.pdf` demo document) and exposes your live public app on port `7860`!

---

## 📁 Project Structure

```text
rag-copilot/
├── README.md                          # Project overview, architecture, & deployment guide
└── backend/
    ├── Dockerfile                     # Python 3.11-slim + LibreOffice container (port 7860)
    ├── requirements.txt               # Backend dependencies
    ├── .env.example                   # API key & Qdrant config template
    ├── generate_sample.py             # Creates 4-page Enterprise_SaaS_Agreement.pdf
    ├── app/
    │   ├── main.py                    # FastAPI server (/health, /documents, /upload, /chat)
    │   ├── config.py                  # Pydantic v2 settings loader
    │   ├── models.py                  # Strict request/response schemas
    │   └── services/
    │       ├── converter.py           # Office/text/image ➔ PDF (LibreOffice + Pillow)
    │       ├── pdf_parser.py          # Reading-order blocks, Markdown tables, & Vision OCR
    │       ├── vector_store.py        # Hybrid RRF (Gemini embeddings + BM25) & Qdrant
    │       └── rag_engine.py          # Grounded JSON RAG (Gemini Flash ➔ Groq fallback)
    └── static/
        ├── index.html                 # Split-screen UI, PDF.js viewer, & quote verifier
        └── uploads/                   # Preloaded & uploaded PDFs
```

---

## 🧪 Demo Test Prompts

Select **`Enterprise_SaaS_Agreement.pdf`** (included via `generate_sample.py`) or **`1706.03762v7.pdf`** (*Attention Is All You Need*) and try these 3 prompts:

1. **Multi-Part Factual Query (Citations & Page Jump):**
   > *"What is the data breach notification timeline and the liability cap?"*
   - Watch the assistant cite `[1]`, `[2]` across Pages 3 and 4, then click any pill to jump and highlight the exact clauses.

2. **Table / Numbers Query (Hyperparameters & SLA Credits):**
   > *"What are the SLA service credit tiers for monthly uptime below 99.95%?"*
   *(Or on `1706.03762v7.pdf`: *"What are the hyperparameters for the Transformer base model?"*)*
   - Demonstrates accurate extraction of structured numbers and tables.

3. **Out-of-Document Refusal Test (Zero-Hallucination Guardrail):**
   > *"What is the CEO's favorite color and home address?"*
   - Watch the assistant refuse cleanly instead of fabricating an answer or fake citation.
