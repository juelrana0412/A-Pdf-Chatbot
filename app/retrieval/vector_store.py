
import json
from pathlib import Path

import faiss

from app.retrieval.embeddings import EmbeddingService


class VectorStore:

    def __init__(
        self,
        chunks_path="extracted/chunks.jsonl",
        store_dir="vectorstore",
    ):
        self.chunks_path = Path(chunks_path)
        self.store_dir = Path(store_dir)
        self.embedding_service = EmbeddingService()

    def load_chunks(self):
        chunks = []

        with open(self.chunks_path, "r", encoding="utf-8") as file:
            for line in file:
                chunks.append(json.loads(line))

        return chunks

    def build_index(self):
        chunks = self.load_chunks()

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.embedding_service.generate_embeddings(
            texts
        )

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self.store_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            index,
            str(self.store_dir / "index.faiss"),
        )

        with open(
            self.store_dir / "metadata.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(chunks, file, ensure_ascii=False, indent=2)

        print("\nVector database created successfully!")
        print(f"Total vectors: {index.ntotal}")
        print(f"Embedding dimension: {dimension}")
        print(f"Index: {self.store_dir / 'index.faiss'}")
        print(f"Metadata: {self.store_dir / 'metadata.json'}")


if __name__ == "__main__":
    vector_store = VectorStore()
    vector_store.build_index()
