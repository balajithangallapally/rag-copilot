# 🚀 RAG Copilot — Multi-Tenant Source-Cited Document Q&A

> **Eliminating AI hallucinations by linking every answer directly to clickable page citations, highlighted verbatim quotes, and real-time browser verification in a 3-mode split-screen viewer.**

🌐 **Live Demo:** [https://rag-copilot.onrender.com/](https://rag-copilot.onrender.com/)

`Native Multi-Format Parsers` • `JWT + RBAC Multi-Tenant Isolation` • `Multi-Turn Conversational RAG` • `Hybrid RRF Search` • `Render & Docker Ready`

---

## ✨ Key Features (What Makes It Stand Out)

- 🔗 **3-Mode Click-to-Verify Citations:**
  - **PDFs (`.pdf`):** Clicking inline citation pills (`[1]`, `[2]`) jumps the Mozilla PDF.js viewer to that exact page, highlights the verbatim source quote (including multi-column table rows), draws a visual thread to the passage, and verifies in-browser whether the quote actually appears on that page (`Quote found` / `Partly found` / `Not found`).
  - **Images (`.png`, `.jpg`, `.jpeg`):** Zoomable image preview with **`Verified via Vision OCR`** status via Gemini Vision.
  - **Office & Text (`.docx`, `.xlsx`, `.pptx`, `.txt`, `.md`, `.csv`):** Clean HTML Reader (`GET /preview/{file_name}`) that scrolls to the cited sheet/slide/section and highlights the exact quote.
- 🔐 **Multi-Tenant Auth & Admin RBAC:**
  - `bcrypt` + `PyJWT` authentication (`/auth/register`, `/auth/login`, `/auth/me`) with per-user upload folders (`uploads/<user_id>/`) and `owner_id` vector isolation (plus `"global"` demo docs).
  - Admin slide-over drawer (`/admin/overview`, `/admin/documents/{file_name}`) for monitoring users, documents, and chunks.
- 🛡️ **Zero-Hallucination Trust Badges & Multi-Turn RAG:**
  - Tracks conversation `history` (last 6 turns), condenses follow-up questions before hybrid retrieval, lets you toggle between **Active Doc** and **All Docs**, and strictly refuses when facts aren't in the uploaded files.
- 🧠 **Zero-LibreOffice Native Parsers & Hybrid RRF:**
  - Extracts `.xlsx` (`openpyxl`), `.docx` (`python-docx`), `.pptx` (`python-pptx`), `.pdf` (`PyMuPDF`), and images (`Pillow` + Gemini Vision) in a slim Python 3.11 Docker image (<200MB), indexed via `gemini-embedding-001` + `rank-bm25` Reciprocal Rank Fusion (`top_k=8`) with `429` retry and automatic Gemini → Groq failover.

---

## 🏗️ How It Works

![RAG Copilot End-to-End Pipeline](./pipeline-diagram.png)

```text
┌───────────────────────────┐
│  1. Auth & Upload         │  JWT Bearer Auth (SQLite / Postgres)
│     (/auth/*, /upload)    │  Per-user folder isolation (uploads/<user_id>/)
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  2. Native Parsers        │  PyMuPDF (.pdf) • openpyxl (.xlsx) • python-docx (.docx)
│     (pdf_parser.py)       │  python-pptx (.pptx) • Gemini Vision (.png/.jpg/scans)
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  3. Hybrid Vector Index   │  Qdrant (+ startup hydration) & BM25 RRF (top-8)
│     (vector_store.py)     │  Filtered by owner_id + "global"
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  4. Multi-Turn RAG        │  Query condensation + Gemini Flash ➔ Groq Llama 3.3 70B
│     (rag_engine.py)       │  Strict JSON schema + partial-answer & refusal rules
└─────────────┬─────────────┘
              ▼
┌───────────────────────────┐
│  5. 3-Mode Split-Screen   │  PDF.js + Image + HTML Reader + Auth Modal + Admin Drawer
│     (index.html)          │  Spatial parallax UI + in-browser quote verifier
└───────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technologies Used |
|---|---|
| **Frontend** | Vanilla HTML/JS, Custom Dark-Mode Spatial CSS, Mozilla PDF.js, `marked`, `DOMPurify` |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, `PyJWT`, `bcrypt`, `httpx` |
| **Document & Vision Engine** | PyMuPDF (`fitz`), `openpyxl`, `python-docx`, `python-pptx`, Pillow, Gemini Vision |
| **Retrieval & AI** | Qdrant (in-memory or Cloud), `rank-bm25` (RRF Hybrid), Google Gemini Flash + Groq (`llama-3.3-70b-versatile`) fallback |
| **CI & Hosting** | GitHub Actions (`pytest`), Render (Docker Web Service), Hugging Face Docker Spaces |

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

### 3. Add your environment variables
```powershell
copy .env.example .env   # macOS/Linux: cp .env.example .env
```
Open `backend/.env` and configure your keys:

| Variable | Default / Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Recommended | Google AI Studio key for embeddings, Vision, and Gemini Flash |
| `GROQ_API_KEY` | Recommended | Groq key for `llama-3.3-70b-versatile` automatic failover |
| `JWT_SECRET` | Required in prod | Secret key for signing `HS256` JWT tokens |
| `DATABASE_URL` | `sqlite:///./rag_copilot.db` | SQLAlchemy DB URL (SQLite default or Postgres override) |
| `ADMIN_EMAIL` | `admin@ragcopilot.local` | Auto-seeded admin account email |
| `ADMIN_PASSWORD` | `admin123` | Auto-seeded admin account password |
| `QDRANT_URL` / `QDRANT_API_KEY` | Optional | Qdrant Cloud credentials (leave blank for in-memory) |

### 4. Run tests & start the server
```powershell
# Run automated pytest suite (Auth RBAC, User A vs B isolation, Native parsers)
.\.venv\Scripts\python.exe -m pytest -v

# Start FastAPI on port 7860 (Windows PowerShell)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860

# macOS / Linux
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open **http://localhost:7860** and click **Fill Demo Admin** (`admin@ragcopilot.local` / `admin123`) or sign up as a new user.

---

## ☁️ Deployment Guide

### Option A: Render (Live at [https://rag-copilot.onrender.com/](https://rag-copilot.onrender.com/))
1. **Create a Web Service:** Connect your GitHub repository on [render.com](https://render.com) → **New +** → **Web Service**.
2. **Configure Docker Build:**
   - **Root Directory:** `backend`
   - **Language / Runtime:** `Docker` (uses `backend/Dockerfile`, which pre-bakes `Enterprise_SaaS_Agreement.pdf` and exposes port `7860`)
   - **Health Check Path:** `/health`
3. **Add Environment Variables:** Under **Environment**, add `GEMINI_API_KEY`, `GROQ_API_KEY`, `JWT_SECRET`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, and optional `DATABASE_URL` / `QDRANT_URL` / `QDRANT_API_KEY`.
4. **Deploy:** Render builds the slim container and serves your live app at `https://rag-copilot.onrender.com/`.

### Option B: Hugging Face Docker Spaces
1. Create a new **Docker** Space on [huggingface.co/spaces](https://huggingface.co/spaces).
2. Add your secrets (`GEMINI_API_KEY`, `GROQ_API_KEY`, `JWT_SECRET`, etc.) under **Settings → Variables and secrets**.
3. Push the `backend/` folder contents to the Space repository to launch on port `7860`.

---

## 📁 Project Structure

```text
rag-copilot/
├── .github/workflows/ci.yml           # GitHub Actions CI running pytest on every push
├── README.md                          # Project overview, architecture, & deployment guide
└── backend/
    ├── Dockerfile                     # Slim Python 3.11 container (port 7860, pre-baked demo PDF)
    ├── requirements.txt               # Backend dependencies
    ├── .env.example                   # API key, JWT, DB, & Qdrant config template
    ├── generate_sample.py             # Creates 4-page Enterprise_SaaS_Agreement.pdf
    ├── tests/
    │   ├── conftest.py                # Offline test environment setup
    │   ├── test_auth.py               # Register, login, JWT validation, & RBAC tests
    │   ├── test_rag_isolation.py      # Multi-tenant isolation & multi-turn history tests
    │   └── test_native_parser.py      # Native .xlsx/.docx/.pptx/.txt parsing tests
    ├── app/
    │   ├── main.py                    # FastAPI server (/auth/*, /admin/*, /preview/*, /upload, /chat)
    │   ├── config.py                  # Pydantic v2 settings loader
    │   ├── database.py                # SQLAlchemy User model & admin seeder
    │   ├── auth.py                    # bcrypt hashing, PyJWT tokens, & RBAC dependencies
    │   ├── models.py                  # Strict request/response schemas
    │   └── services/
    │       ├── pdf_parser.py          # Native parsers (.pdf, .xlsx, .docx, .pptx, .txt, .png/.jpg)
    │       ├── vector_store.py        # Hybrid RRF (Gemini embeddings + BM25) & owner_id isolation
    │       └── rag_engine.py          # Multi-turn grounded JSON RAG (Gemini Flash ➔ Groq fallback)
    └── static/
        ├── index.html                 # 3-mode split-screen UI, Auth modal, Admin drawer, & quote verifier
        └── uploads/                   # Global & per-user uploaded files
```

---

## 🧪 Demo Test Prompts

Sign in at **[https://rag-copilot.onrender.com/](https://rag-copilot.onrender.com/)** (or `http://localhost:7860`), select **`Enterprise_SaaS_Agreement.pdf`**, and try these 3 prompts:

1. **Multi-Part Factual Query (Citations & Page Jump):**
   > *"What is the data breach notification timeline and the liability cap?"*
   - Watch the assistant cite `[1]`, `[2]` across Pages 3 and 4, then click any pill to jump and highlight the exact clauses.

2. **Table / Numbers Query (SLA Credits):**
   > *"What are the SLA service credit tiers for monthly uptime below 99.95%?"*
   - Demonstrates accurate extraction of structured numbers and tables.

3. **Out-of-Document Refusal Test (Zero-Hallucination Guardrail):**
   > *"What is the CEO's favorite color and home address?"*
   - Watch the assistant refuse cleanly instead of fabricating an answer or fake citation.
