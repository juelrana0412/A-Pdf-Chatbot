
import json
from pathlib import Path

import faiss

from app.retrieval.embeddings import EmbeddingService


class Retriever:

    def __init__(
        self,
        index_path="vectorstore/index.faiss",
        metadata_path="vectorstore/metadata.json",
        top_k=5,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.top_k = top_k

        self.embedding_service = EmbeddingService()

        self.index = faiss.read_index(str(self.index_path))

        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

    def retrieve(self, query):

        query_embedding = self.embedding_service.generate_embeddings(
            [query]
        )

        scores, indices = self.index.search(
            query_embedding,
            self.top_k,
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            chunk = self.metadata[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": float(score),
            })

        return results


if __name__ == "__main__":

    retriever = Retriever(top_k=5)

    query = "What is machine learning?"

    results = retriever.retrieve(query)

    print(f"\nQuestion: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for i, result in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(f"Page: {result['page']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Similarity: {result['score']:.4f}")
        print(result["text"][:500])

