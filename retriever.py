import json
import re
from pathlib import Path

import faiss
import numpy as np
from flashrank import Ranker, RerankRequest
from google.genai import types
from rank_bm25 import BM25Okapi

from ingest import EMBED_DIM, EMBED_MODEL, STORAGE_DIR, get_genai_client

_RERANKER = Ranker()


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword search."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Combines FAISS dense search and BM25 sparse search via RRF, followed by Cross-Encoder reranking."""

    def __init__(self):
        index_path = STORAGE_DIR / "index.faiss"
        chunks_path = STORAGE_DIR / "chunks.json"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError("Vector store not found. Run ingest.py or POST /upload first.")

        self.index = faiss.read_index(str(index_path))
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
        self.client = get_genai_client()

    def _dense_search(self, query: str, top_k: int) -> list[int]:
        response = self.client.models.embed_content(
            model=EMBED_MODEL,
            contents=query,
            config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
        )
        q_vec = np.array([response.embeddings[0].values], dtype="float32")
        faiss.normalize_L2(q_vec)
        _, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
        return [int(idx) for idx in indices[0] if idx != -1]

    def _bm25_search(self, query: str, top_k: int) -> list[int]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [int(idx) for idx in ranked if scores[idx] > 0]

    @staticmethod
    def _reciprocal_rank_fusion(dense_ids: list[int], sparse_ids: list[int], k: int = 60) -> list[int]:
        """Merge dense and keyword rankings using Reciprocal Rank Fusion (RRF)."""
        rrf_scores: dict[int, float] = {}
        for rank, doc_id in enumerate(dense_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        for rank, doc_id in enumerate(sparse_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return [doc_id for doc_id, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)]

    def retrieve(self, query: str, candidate_k: int = 15, top_n: int = 5) -> dict:
        """Run hybrid search (Dense + BM25 + RRF), rerank with FlashRank, and collect page images."""
        dense_ids = self._dense_search(query, candidate_k)
        sparse_ids = self._bm25_search(query, candidate_k)
        fused_ids = self._reciprocal_rank_fusion(dense_ids, sparse_ids)[:candidate_k]

        if not fused_ids:
            return {"chunks": [], "images": []}

        passages = [
            {"id": doc_id, "text": self.chunks[doc_id]["text"], "meta": self.chunks[doc_id]}
            for doc_id in fused_ids
        ]
        reranked = _RERANKER.rerank(RerankRequest(query=query, passages=passages))[:top_n]

        top_chunks = []
        seen_images = set()
        relevant_images = []
        for item in reranked:
            chunk = item["meta"]
            chunk["rerank_score"] = round(float(item["score"]), 4)
            top_chunks.append(chunk)
            for img in chunk.get("images", []):
                if img not in seen_images:
                    seen_images.add(img)
                    relevant_images.append({"page": chunk["page"], "source": chunk["source"], "path": img})

        return {"chunks": top_chunks, "images": relevant_images}
