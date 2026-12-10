
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.retrieval.embeddings import EmbeddingService


class Retriever:

    def __init__(
        self,
        index_path="vectorstore/index.faiss",
        metadata_path="vectorstore/metadata.json",
        top_k=5,
        candidate_k=15,
        rrf_k=60,
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)

        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        # Embedding model
        self.embedding_service = EmbeddingService()

        # FAISS index
        self.index = faiss.read_index(str(self.index_path))

        # Document metadata
        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if not self.metadata:
            raise ValueError("No document chunks found.")

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS index and metadata count do not match."
            )

        # BM25
        self.tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in self.metadata
        ]

        self.bm25 = BM25Okapi(self.tokenized_documents)

        # Cross-Encoder Reranker
        self.reranker = CrossEncoder(reranker_model)

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def retrieve(self, query):

        if not isinstance(query, str) or not query.strip():
            return []

        candidate_k = min(
            max(self.candidate_k, self.top_k),
            len(self.metadata),
        )

        # --------------------------------
        # 1. FAISS Semantic Search
        # --------------------------------

        query_embedding = self.embedding_service.generate_embeddings(
            [query]
        )

        faiss_scores, faiss_indices = self.index.search(
            query_embedding,
            candidate_k,
        )

        # --------------------------------
        # 2. BM25 Keyword Search
        # --------------------------------

        query_tokens = self.tokenize(query)

        bm25_scores = self.bm25.get_scores(query_tokens)

        bm25_indices = np.argsort(bm25_scores)[::-1][
            :candidate_k
        ]

        # --------------------------------
        # 3. Reciprocal Rank Fusion
        # --------------------------------

        fused_scores = {}

        for rank, idx in enumerate(faiss_indices[0], start=1):

            if idx == -1:
                continue

            idx = int(idx)

            fused_scores[idx] = (
                fused_scores.get(idx, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

        for rank, idx in enumerate(bm25_indices, start=1):

            idx = int(idx)

            fused_scores[idx] = (
                fused_scores.get(idx, 0.0)
                + 1.0 / (self.rrf_k + rank)
            )

        # Sort by RRF score
        ranked_indices = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        # Keep best candidates for reranking
        candidate_indices = ranked_indices[:candidate_k]

        if not candidate_indices:
            return []

        # --------------------------------
        # 4. Cross-Encoder Reranking
        # --------------------------------

        pairs = [
            (query, self.metadata[idx]["text"])
            for idx in candidate_indices
        ]

        reranker_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        reranked = sorted(
            zip(candidate_indices, reranker_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        # --------------------------------
        # 5. Prepare Final Results
        # --------------------------------

        faiss_score_map = {
            int(idx): float(score)
            for score, idx in zip(
                faiss_scores[0],
                faiss_indices[0],
            )
            if idx != -1
        }

        results = []

        for idx, reranker_score in reranked[:self.top_k]:

            chunk = self.metadata[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],

                # Final ranking score
                "score": float(reranker_score),

                # Diagnostic scores
                "reranker_score": float(reranker_score),
                "rrf_score": float(fused_scores[idx]),
                "faiss_score": faiss_score_map.get(idx),
                "bm25_score": float(bm25_scores[idx]),
            })

        return results


if __name__ == "__main__":

    retriever = Retriever(
        top_k=5,
        candidate_k=15,
    )

    test_queries = [
        "What is machine learning?",
        "Explain supervised learning",
        "What is the difference between classification and regression?",
        "Explain gradient descent algorithm",
    ]

    for query in test_queries:

        results = retriever.retrieve(query)

        print("\n" + "=" * 70)
        print(f"Question: {query}")
        print(f"Retrieved chunks: {len(results)}")
        print("=" * 70)

        for i, result in enumerate(results, start=1):

            print(f"\n--- Result {i} ---")
            print(f"Page: {result['page']}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Reranker Score: {result['reranker_score']:.4f}")
            print(f"RRF Score: {result['rrf_score']:.5f}")
            print(f"FAISS Score: {result['faiss_score']}")
            print(f"BM25 Score: {result['bm25_score']:.4f}")
            print(f"Text: {result['text'][:400]}")
