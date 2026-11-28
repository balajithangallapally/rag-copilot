import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    HealthResponse,
    UploadResponse,
)
from app.services.converter import ConversionError, convert_to_pdf
from app.services.pdf_parser import parse_pdf
from app.services.rag_engine import answer_query
from app.services.vector_store import vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = STATIC_DIR / "uploads"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="RAG Copilot API",
    description="Source-Cited Document Q&A Assistant with verifiable page & quote citations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Ensure unexpected server errors always return JSON with a detail field."""
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
    )


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Keep-alive and provider status endpoint."""
    return HealthResponse(
        status="ok",
        providers={
            "gemini": bool(settings.gemini_api_key),
            "groq": bool(settings.groq_api_key),
            "qdrant_cloud": bool(settings.qdrant_url),
        },
    )


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents() -> list[DocumentInfo]:
    """List all currently ingested PDF documents."""
    return vector_store.list_documents()


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Convert uploaded document/image to PDF if needed, parse page-by-page, and index chunks."""
    data = await file.read()
    try:
        pdf_path = await run_in_threadpool(convert_to_pdf, data, file.filename or "", UPLOADS_DIR)
    except ConversionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pdf_name = pdf_path.name
    try:
        pdf_bytes = await run_in_threadpool(pdf_path.read_bytes)
        chunks, page_count = await run_in_threadpool(parse_pdf, pdf_bytes, pdf_name)
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

    if not chunks:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in this file (if it is an image or scan, ensure GEMINI_API_KEY is valid for vision transcription).",
        )

    await run_in_threadpool(vector_store.delete_document, pdf_name)
    await run_in_threadpool(vector_store.ingest_chunks, chunks, pdf_name, page_count)

    doc_info = DocumentInfo(
        file_name=pdf_name,
        page_count=page_count,
        chunk_count=len(chunks),
    )
    return UploadResponse(
        document=doc_info,
        message=f"Successfully ingested '{pdf_name}' ({page_count} pages, {len(chunks)} chunks).",
    )


@app.delete("/documents/{file_name}")
def delete_document(file_name: str) -> dict[str, str]:
    """Delete a document from the vector store and remove its uploaded PDF."""
    safe_name = Path(file_name).name
    vector_store.delete_document(safe_name)
    (UPLOADS_DIR / safe_name).unlink(missing_ok=True)
    return {"status": "deleted", "file_name": safe_name}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Run grounded RAG over indexed documents and return structured citations."""
    return answer_query(request)


@app.on_event("startup")
def preload_existing_uploads() -> None:
    """Index any pre-existing PDFs in static/uploads on server startup."""
    for pdf_path in sorted(UPLOADS_DIR.glob("*.pdf")):
        try:
            file_bytes = pdf_path.read_bytes()
            chunks, page_count = parse_pdf(file_bytes=file_bytes, file_name=pdf_path.name)
            if chunks:
                vector_store.ingest_chunks(
                    chunks=chunks,
                    file_name=pdf_path.name,
                    page_count=page_count,
                )
                logger.info("Preloaded %s (%d pages, %d chunks)", pdf_path.name, page_count, len(chunks))
        except Exception as exc:
            logger.warning("Failed to preload %s: %s", pdf_path.name, exc)


@app.get("/")
def serve_frontend() -> FileResponse:
    """Serve the single-page split-screen UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
