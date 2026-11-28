import json
import logging
import re
import time
from typing import Any

import httpx
from groq import Groq

from app.config import settings
from app.models import ChatRequest, ChatResponse, Citation
from app.services.vector_store import ScoredChunk, vector_store

logger = logging.getLogger(__name__)

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]
GROQ_MODEL = "llama-3.3-70b-versatile"

REFUSAL_TEXT = "I cannot find this information in the provided documents."

SYSTEM_PROMPT = """You are a strict, source-cited Document Q&A Assistant.
You MUST answer the user's question using ONLY the provided context chunks.

Return ONLY valid JSON matching this exact schema:
{
  "answer": "Markdown answer with inline bracketed markers like [1] and [2] placed right after claims.",
  "confidence_score": 95,
  "is_grounded": true,
  "citations": [
    {
      "citation_number": 1,
      "chunk_id": "exact-chunk-id-from-context",
      "file_name": "exact-file-name-from-context",
      "page_number": 1,
      "exact_quote": "Verbatim substring copied from the chunk text that supports the claim"
    }
  ],
  "suggested_followups": [
    "Relevant follow-up question 1?",
    "Relevant follow-up question 2?"
  ]
}

STRICT GROUNDING RULES:
1. If NONE of the requested facts appear in the provided context chunks, you MUST refuse:
   - Set "is_grounded": false
   - Set "confidence_score": 0
   - Set "citations": []
   - Set "answer": "I cannot find this information in the provided documents."
2. PARTIAL ANSWERS (Multi-part questions): If the retrieved chunks contain SOME parts of a multi-part question but are missing other sub-details, answer the verified parts with exact inline citations [1], [2] and explicitly state which specific sub-detail was not found in the provided documents. Keep "is_grounded": true when at least one part is verified.
3. Every factual claim in "answer" MUST have an inline citation marker like [1], [2] that corresponds to an entry in "citations".
4. "chunk_id", "file_name", and "page_number" MUST match the metadata of the cited context chunk exactly.
5. "exact_quote" MUST be a verbatim substring from the cited chunk's text, containing clean words and numbers WITHOUT Markdown pipe symbols (|) or separator dashes (---) so it matches the underlying PDF text layer (e.g., "South Laptops 246 177 281 704" instead of "| South | Laptops | 246 | 177 | 281 | 704 |").
6. Provide 2-3 concise, helpful "suggested_followups" based on the document content (or empty list if refusing).
"""


def _build_context_block(scored_chunks: list[ScoredChunk]) -> str:
    """Format retrieved chunks with their metadata for the LLM prompt."""
    sections: list[str] = []
    for idx, sc in enumerate(scored_chunks, start=1):
        c = sc.chunk
        sections.append(
            f"--- CONTEXT CHUNK {idx} ---\n"
            f"chunk_id: {c.chunk_id}\n"
            f"file_name: {c.file_name}\n"
            f"page_number: {c.page_number}\n"
            f"text:\n{c.text}\n"
        )
    return "\n".join(sections)


def _extract_json(raw_text: str) -> dict[str, Any]:
    """Parse JSON from LLM output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _normalize_response(
    data: dict[str, Any], scored_chunks: list[ScoredChunk]
) -> ChatResponse:
    """Validate and normalize LLM JSON output against retrieved chunks."""
    chunk_map = {sc.chunk.chunk_id: sc.chunk for sc in scored_chunks}

    is_grounded = bool(data.get("is_grounded", False))
    confidence_score = int(data.get("confidence_score", 0))
    confidence_score = max(0, min(100, confidence_score))
    answer = str(data.get("answer", "")).strip() or REFUSAL_TEXT

    raw_citations = data.get("citations") or []
    valid_citations: list[Citation] = []

    for idx, item in enumerate(raw_citations, start=1):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("chunk_id", ""))
        matched_chunk = chunk_map.get(cid)
        file_name = (
            matched_chunk.file_name
            if matched_chunk
            else str(item.get("file_name", ""))
        )
        page_number = (
            matched_chunk.page_number
            if matched_chunk
            else max(1, int(item.get("page_number", 1)))
        )
        exact_quote = str(item.get("exact_quote", "")).strip()
        if "|" in exact_quote:
            exact_quote = re.sub(r"-{3,}", " ", exact_quote.replace("|", " "))
            exact_quote = re.sub(r"\s+", " ", exact_quote).strip()
        if not exact_quote and matched_chunk:
            exact_quote = matched_chunk.text[:160]

        if file_name and exact_quote:
            valid_citations.append(
                Citation(
                    citation_number=int(item.get("citation_number", idx)),
                    chunk_id=cid or (matched_chunk.chunk_id if matched_chunk else "unknown"),
                    file_name=file_name,
                    page_number=page_number,
                    exact_quote=exact_quote,
                )
            )

    if not is_grounded:
        return ChatResponse(
            answer=answer if REFUSAL_TEXT in answer else REFUSAL_TEXT,
            confidence_score=0,
            is_grounded=False,
            citations=[],
            suggested_followups=[
                str(q) for q in (data.get("suggested_followups") or [])[:3] if q
            ],
        )

    followups = [
        str(q).strip()
        for q in (data.get("suggested_followups") or [])[:3]
        if str(q).strip()
    ]

    return ChatResponse(
        answer=answer,
        confidence_score=confidence_score,
        is_grounded=True,
        citations=valid_citations,
        suggested_followups=followups,
    )


def _call_gemini(user_prompt: str) -> dict[str, Any]:
    """Call Google Gemini REST API with native JSON output mode and model fallback."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }
    last_err: Exception | None = None
    with httpx.Client(timeout=45.0) as client:
        for model_name in GEMINI_MODELS:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={settings.gemini_api_key}"
            )
            for attempt in range(2):
                try:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return _extract_json(text)
                except httpx.HTTPStatusError as exc:
                    last_err = exc
                    if exc.response.status_code == 429 and attempt == 0:
                        logger.warning("Gemini model %s hit 429 rate limit; retrying in 2s...", model_name)
                        time.sleep(2)
                        continue
                    logger.warning("Gemini model %s failed (%s); trying next...", model_name, exc)
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("Gemini model %s failed (%s); trying next...", model_name, exc)
                    break

    raise RuntimeError(f"All Gemini models failed: {last_err}")


def _call_groq(user_prompt: str) -> dict[str, Any]:
    """Fallback call to Groq Llama 3.3 70B Versatile in JSON object mode."""
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")

    client = Groq(api_key=settings.groq_api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = completion.choices[0].message.content or "{}"
    return _extract_json(content)


def answer_query(request: ChatRequest) -> ChatResponse:
    """Retrieve top-8 relevant chunks via hybrid search and generate a strictly grounded JSON response."""
    scored_chunks = vector_store.search(
        query=request.query,
        file_name=request.file_name,
        top_k=8,
    )

    if not scored_chunks:
        return ChatResponse(
            answer=REFUSAL_TEXT,
            confidence_score=0,
            is_grounded=False,
            citations=[],
            suggested_followups=[],
        )

    context_block = _build_context_block(scored_chunks)
    user_prompt = (
        f"CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION:\n{request.query}\n\n"
        "Remember: answer ONLY from the CONTEXT above and return valid JSON."
    )

    # Primary: Gemini -> Automatic fallback: Groq
    rate_limited = False
    try:
        raw_json = _call_gemini(user_prompt)
        return _normalize_response(raw_json, scored_chunks)
    except Exception as gemini_err:
        if "429" in str(gemini_err):
            rate_limited = True
        logger.warning("Gemini generation failed (%s); trying Groq fallback...", gemini_err)

    try:
        raw_json = _call_groq(user_prompt)
        return _normalize_response(raw_json, scored_chunks)
    except Exception as groq_err:
        if "429" in str(groq_err) or "rate_limit" in str(groq_err).lower():
            rate_limited = True
        logger.error("Both Gemini and Groq failed. Groq error: %s", groq_err)

    if rate_limited:
        return ChatResponse(
            answer="AI provider rate limit reached (free tier). Please wait a few seconds and try again.",
            confidence_score=0,
            is_grounded=False,
            citations=[],
            suggested_followups=[],
        )

    return ChatResponse(
        answer=(
            "Unable to reach an AI provider. Please configure a valid `GEMINI_API_KEY` "
            "or `GROQ_API_KEY` in `backend/.env`."
        ),
        confidence_score=0,
        is_grounded=False,
        citations=[],
        suggested_followups=[],
    )
