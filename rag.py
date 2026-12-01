import json
import re
import sys

from google.genai import types

from ingest import get_genai_client
from retriever import HybridRetriever

LLM_MODEL = "gemini-2.5-flash"
INSUFFICIENT_MSG = "Insufficient information in the uploaded documents."


def _format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with explicit source and page labels."""
    blocks = []
    for c in chunks:
        blocks.append(f"[Source: {c['source']} | Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def _verify_citations(client, answer: str, chunks: list[dict]) -> dict:
    """Verify that cited pages exist in retrieved context and claims are strictly grounded."""
    if INSUFFICIENT_MSG.lower() in answer.lower():
        return {"verified": True, "valid_pages": [], "invalid_pages": [], "note": "Abstained safely."}

    retrieved_pages = {c["page"] for c in chunks}
    cited_pages = [int(p) for p in re.findall(r"\[Page\s+(\d+)\]", answer)]
    valid_pages = sorted({p for p in cited_pages if p in retrieved_pages})
    invalid_pages = sorted({p for p in cited_pages if p not in retrieved_pages})

    if not cited_pages:
        return {
            "verified": False,
            "valid_pages": [],
            "invalid_pages": [],
            "note": "Answer lacks explicit [Page X] citations.",
        }

    if invalid_pages:
        return {
            "verified": False,
            "valid_pages": valid_pages,
            "invalid_pages": invalid_pages,
            "note": f"Hallucinated page citation(s) detected: {invalid_pages}",
        }

    context_text = _format_context(chunks)
    verify_prompt = (
        "You are a strict citation auditor. Given the Context and the Answer, check if EVERY factual "
        "claim in the Answer is directly supported by the cited page in the Context.\n"
        'Return JSON only: {"supported": true or false, "reason": "short explanation"}\n\n'
        f"Context:\n{context_text}\n\nAnswer:\n{answer}"
    )

    resp = client.models.generate_content(
        model=LLM_MODEL,
        contents=verify_prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    try:
        verdict = json.loads(resp.text)
        supported = bool(verdict.get("supported", False))
        reason = verdict.get("reason", "")
    except json.JSONDecodeError:
        supported = False
        reason = "Citation verifier could not parse audit response."

    return {
        "verified": supported,
        "valid_pages": valid_pages,
        "invalid_pages": invalid_pages,
        "note": reason or "All citations verified against retrieved pages.",
    }


def answer_question(question: str, top_n: int = 5) -> dict:
    """End-to-end RAG query: hybrid retrieval -> reranking -> grounded generation -> citation verification."""
    retriever = HybridRetriever()
    retrieval = retriever.retrieve(question, candidate_k=15, top_n=top_n)
    chunks = retrieval["chunks"]

    if not chunks:
        return {
            "question": question,
            "answer": INSUFFICIENT_MSG,
            "verified": True,
            "citations": [],
            "verification_note": "No relevant chunks retrieved.",
            "images": [],
        }

    client = get_genai_client()
    context_text = _format_context(chunks)

    prompt = (
        "You are a precise document assistant. Answer the question using ONLY the provided Context.\n"
        "Rules:\n"
        "1. Every factual statement MUST include an exact page citation like [Page 3].\n"
        "2. Do NOT use outside knowledge or guess.\n"
        f'3. If the Context does not contain enough information, reply with exactly: "{INSUFFICIENT_MSG}"\n\n'
        f"Context:\n{context_text}\n\nQuestion: {question}"
    )

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1),
    )
    raw_answer = (response.text or "").strip()
    audit = _verify_citations(client, raw_answer, chunks)

    final_answer = raw_answer if audit["verified"] else f"{INSUFFICIENT_MSG} (Blocked unverified response: {audit['note']})"

    return {
        "question": question,
        "answer": final_answer,
        "verified": audit["verified"],
        "citations": audit["valid_pages"],
        "verification_note": audit["note"],
        "images": retrieval["images"] if audit["verified"] else [],
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python rag.py "Your question here"')
        sys.exit(1)
    result = answer_question(" ".join(sys.argv[1:]))
    print(json.dumps(result, indent=2, ensure_ascii=False))
