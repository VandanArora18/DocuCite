from pathlib import Path
import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from ingest import ingest_files
from rag import answer_question

UPLOAD_DIR = Path("data/uploads")
ALLOWED_EXTS = {".pdf", ".txt", ".md"}

app = FastAPI(title="PDF & Notes RAG Assistant", version="1.0.0")


class QueryRequest(BaseModel):
    question: str
    top_n: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """Upload PDFs or notes, extract text + figures, and index into FAISS + BM25."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")
        dest = UPLOAD_DIR / file.filename
        with dest.open("wb") as buf:
            shutil.copyfileobj(file.file, buf)
        saved_paths.append(dest)

    try:
        stats = ingest_files(saved_paths)
        return {"message": "Documents indexed successfully.", **stats}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/query")
def query_documents(payload: QueryRequest):
    """Query indexed documents with hybrid search, reranking, citation verification, and figure retrieval."""
    try:
        return answer_question(payload.question, top_n=payload.top_n)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
