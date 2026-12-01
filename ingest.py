import json
import os
import sys
from pathlib import Path

import faiss
import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

STORAGE_DIR = Path("storage")
IMAGES_DIR = Path("data/images")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768


def get_genai_client() -> genai.Client:
    """Initialize Gemini client using GEMINI_API_KEY from environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Missing GEMINI_API_KEY. Set it in your .env file.")
    return genai.Client(api_key=api_key)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = end - overlap
    return chunks


def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract text and non-trivial images page-by-page from a PDF."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    pages = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        text = page.get_text("text") or ""

        page_images = []
        for img_idx, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            width = base_image.get("width", 0)
            height = base_image.get("height", 0)
            # Skip tiny icons/logos; keep actual figures/diagrams
            if width < 100 or height < 100:
                continue
            ext = base_image.get("ext", "png")
            img_filename = f"{pdf_path.stem}_p{page_num}_img{img_idx + 1}.{ext}"
            img_out = IMAGES_DIR / img_filename
            img_out.write_bytes(base_image["image"])
            page_images.append(str(img_out).replace("\\", "/"))

        pages.append({
            "source": pdf_path.name,
            "page": page_num,
            "text": text,
            "images": page_images,
        })

    doc.close()
    return pages


def extract_note_pages(note_path: Path) -> list[dict]:
    """Read plain text or markdown notes as page 1."""
    text = note_path.read_text(encoding="utf-8", errors="ignore")
    return [{
        "source": note_path.name,
        "page": 1,
        "text": text,
        "images": [],
    }]


def embed_texts(client: genai.Client, texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Embed a list of texts using Gemini embeddings and L2-normalize for cosine search."""
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
        )
        for emb in response.embeddings:
            all_vectors.append(emb.values)

    vectors = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


def ingest_files(file_paths: list[str | Path]) -> dict:
    """Parse PDFs/notes, chunk with page metadata, embed, and persist FAISS + chunks."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = []
    total_images = 0

    for raw_path in file_paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() == ".pdf":
            pages = extract_pdf_pages(path)
        elif path.suffix.lower() in {".txt", ".md"}:
            pages = extract_note_pages(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        for page_data in pages:
            total_images += len(page_data["images"])
            for sub_idx, chunk in enumerate(chunk_text(page_data["text"])):
                all_chunks.append({
                    "id": len(all_chunks),
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "chunk_index": sub_idx,
                    "text": chunk,
                    "images": page_data["images"],
                })

    if not all_chunks:
        raise ValueError("No extractable text found in the provided file(s).")

    client = get_genai_client()
    vectors = embed_texts(client, [c["text"] for c in all_chunks])

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vectors)

    faiss.write_index(index, str(STORAGE_DIR / "index.faiss"))
    (STORAGE_DIR / "chunks.json").write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "files_processed": len(file_paths),
        "total_chunks": len(all_chunks),
        "total_images_extracted": total_images,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf_or_txt> [...]")
        sys.exit(1)
    stats = ingest_files(sys.argv[1:])
    print("Ingestion complete:", json.dumps(stats, indent=2))
