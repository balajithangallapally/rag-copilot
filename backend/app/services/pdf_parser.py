import base64
import logging
import re
import uuid
from dataclasses import dataclass

import fitz  # PyMuPDF
import httpx

from app.config import settings

logger = logging.getLogger(__name__)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
VISION_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-2.5-flash",
]
DRAWING_THRESHOLD = 15


@dataclass
class Chunk:
    """Represents a single page-bounded text chunk extracted from a PDF."""

    chunk_id: str
    text: str
    page_number: int  # 1-indexed
    file_name: str
    chunk_index: int


def _normalize_page_text(raw_text: str) -> str:
    """Normalize broken math subscripts/newlines and extra whitespace while preserving paragraphs."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse common LaTeX/PDF subscript line breaks (e.g., d\nmodel -> d_model, d\nff -> d_ff)
    text = re.sub(
        r"\b([dWhqkvQKV])\s*\n\s*(model|ff|out|in|head|k|v|q|[0-9]+)\b",
        r"\1_\2",
        text,
    )
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = re.sub(r"[ \t]+", " ", line).strip()
        # Strip standalone page-number footers/headers (e.g., "1", "12")
        if re.fullmatch(r"\d{1,3}", stripped):
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_reading_order_text(page: fitz.Page) -> str:
    """Extract text using sorted blocks to preserve multi-column reading order."""
    try:
        blocks = page.get_text("blocks", sort=True)
        text_blocks = [
            str(b[4]).strip()
            for b in blocks
            if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
        ]
        if text_blocks:
            return _normalize_page_text("\n\n".join(text_blocks))
    except Exception:
        pass
    return _normalize_page_text(page.get_text("text"))


def _format_table_rows(rows: list[list], idx: int) -> str:
    """Convert extracted table rows into a Markdown table string."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned_row = [
            re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cleaned_row):
            cleaned_rows.append(cleaned_row)

    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    if col_count < 2:
        return ""

    normalized = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([f"[Table {idx}]", header, separator, *body_lines])


def _extract_tables_markdown(page: fitz.Page) -> str:
    """Extract ruled or borderless tables from a PyMuPDF page as Markdown."""
    if not hasattr(page, "find_tables"):
        return ""

    tables = []
    try:
        tables = getattr(page.find_tables(), "tables", []) or []
        if not tables:
            tables = (
                getattr(
                    page.find_tables(vertical_strategy="text", horizontal_strategy="text"),
                    "tables",
                    [],
                )
                or []
            )
    except Exception:
        return ""

    markdown_blocks: list[str] = []
    for idx, table in enumerate(tables, start=1):
        try:
            rows = table.extract()
        except Exception:
            continue
        if not rows:
            continue
        table_md = _format_table_rows(rows, idx)
        if table_md:
            markdown_blocks.append(table_md)

    return "\n\n".join(markdown_blocks)


def _transcribe_visuals_with_gemini(
    page: fitz.Page, page_number: int, has_selectable_text: bool = True
) -> str:
    """Use Gemini Vision on pages with diagrams/flowcharts/scanned content (best-effort)."""
    if not settings.gemini_api_key:
        return ""

    try:
        pix = page.get_pixmap(dpi=150)
        png_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
        if has_selectable_text:
            prompt = (
                "Transcribe ONLY visual elements on this PDF page that plain text extraction misses: "
                "flowcharts (describe nodes, arrows, and connections step-by-step), diagrams, figures, "
                "and complex 2D mathematical equations (in readable LaTeX). "
                "If there are no diagrams, flowcharts, or complex equations, reply with NONE."
            )
        else:
            prompt = (
                "This page is an image or scan with no selectable text. "
                "Transcribe all visible text verbatim, plus any tables (in Markdown), "
                "flowcharts, diagrams, and mathematical equations. "
                "If the image is completely blank, reply with NONE."
            )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": png_b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1},
        }
        with httpx.Client(timeout=20.0) as client:
            for model_name in VISION_MODELS:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model_name}:generateContent?key={settings.gemini_api_key}"
                )
                try:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if not text or text.upper() == "NONE":
                        return ""
                    return f"[Visual & Equation Transcription - Page {page_number}]\n{text}"
                except Exception as model_exc:
                    logger.debug("Vision model %s failed on page %d: %s", model_name, page_number, model_exc)
        return ""
    except Exception as exc:
        logger.debug("Vision transcription skipped on page %d: %s", page_number, exc)
        return ""


def _split_oversized_block(block: str) -> list[str]:
    """Split a block exceeding CHUNK_SIZE along sentence boundaries with overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", block)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= CHUNK_SIZE:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            if len(sentence) <= CHUNK_SIZE:
                overlap = current[-CHUNK_OVERLAP:].strip() if current else ""
                current = f"{overlap} {sentence}".strip() if overlap and len(overlap) + len(sentence) + 1 <= CHUNK_SIZE else sentence
            else:
                # Hard character fallback for single giant unbroken strings
                step = CHUNK_SIZE - CHUNK_OVERLAP
                for start in range(0, len(sentence), step):
                    pieces.append(sentence[start : start + CHUNK_SIZE].strip())
                current = ""
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def _chunk_page_blocks(page_text: str) -> list[str]:
    """Group paragraphs and keep [Table N] blocks atomic within CHUNK_SIZE."""
    blocks = [b.strip() for b in page_text.split("\n\n") if b.strip()]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(current) + len(block) + 2 <= CHUNK_SIZE:
            current = f"{current}\n\n{block}".strip() if current else block
            continue

        if current:
            chunks.append(current)
            # Carry tail overlap only if not starting a fresh [Table ...] block
            if not block.startswith("[Table ") and len(block) <= CHUNK_SIZE:
                tail = current[-CHUNK_OVERLAP:].strip()
                if tail and len(tail) + len(block) + 2 <= CHUNK_SIZE:
                    current = f"{tail}\n\n{block}"
                    continue
            current = ""

        if len(block) <= CHUNK_SIZE:
            current = block
        else:
            chunks.extend(_split_oversized_block(block))

    if current:
        chunks.append(current)

    return chunks


def parse_pdf(file_bytes: bytes, file_name: str) -> tuple[list[Chunk], int]:
    """Extract text, tables, and optional visual transcriptions page-by-page using PyMuPDF.

    Chunks never cross a page boundary so every chunk maps cleanly to a single page.
    Returns (chunks, total_page_count).
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    total_pages = len(doc)
    chunks: list[Chunk] = []
    chunk_index = 0
    vision_calls = 0
    max_vision_pages = 5  # Guardrail against free-tier rate limits on large PDFs

    try:
        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_number = page_idx + 1
            page_text = _extract_reading_order_text(page)
            tables_md = _extract_tables_markdown(page)

            if tables_md:
                page_text = f"{page_text}\n\n{tables_md}".strip() if page_text else tables_md

            # Trigger vision fallback for scanned pages or pages with figures/flowcharts
            has_visuals = (
                not page_text
                or bool(page.get_images())
                or len(page.get_drawings()) >= DRAWING_THRESHOLD
            )
            if has_visuals and vision_calls < max_vision_pages and settings.gemini_api_key:
                vision_text = _transcribe_visuals_with_gemini(
                    page, page_number, has_selectable_text=bool(page_text)
                )
                vision_calls += 1
                if vision_text:
                    page_text = f"{page_text}\n\n{vision_text}".strip() if page_text else vision_text

            if not page_text:
                continue

            for text_slice in _chunk_page_blocks(page_text):
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        text=text_slice,
                        page_number=page_number,
                        file_name=file_name,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1
    finally:
        doc.close()

    return chunks, total_pages
