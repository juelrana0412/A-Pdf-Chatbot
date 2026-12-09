
import json
import re
from pathlib import Path


class SemanticChunker:

    def __init__(
        self,
        input_path="extracted/pages.jsonl",
        output_path="extracted/chunks.jsonl",
        max_chunk_size=1200,
        overlap=150,
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap

    def load_pages(self):
        pages = []

        with open(self.input_path, "r", encoding="utf-8") as file:
            for line in file:
                pages.append(json.loads(line))

        return pages

    def split_text(self, text):
        paragraphs = re.split(r"\n\s*\n", text.strip())

        chunks = []
        current = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(current) + len(paragraph) <= self.max_chunk_size:
                current += "\n\n" + paragraph if current else paragraph
            else:
                if current:
                    chunks.append(current)

                if len(paragraph) > self.max_chunk_size:
                    start = 0

                    while start < len(paragraph):
                        end = start + self.max_chunk_size
                        chunks.append(paragraph[start:end])

                        start = end - self.overlap

                    current = ""
                else:
                    current = paragraph

        if current:
            chunks.append(current)

        return chunks

    def create_chunks(self):
        pages = self.load_pages()
        all_chunks = []

        for page in pages:
            page_number = page.get("page")

            text = page.get("text", "")

            chunks = self.split_text(text)

            for index, chunk in enumerate(chunks):
                all_chunks.append({
                    "chunk_id": f"page_{page_number}_chunk_{index + 1}",
                    "page": page_number,
                    "text": chunk,
                    "source": "Machine_Learning_Essentials.pdf",
                })

        return all_chunks

    def save(self):
        chunks = self.create_chunks()

        self.output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with open(self.output_path, "w", encoding="utf-8") as file:
            for chunk in chunks:
                file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        print(f"Total chunks: {len(chunks)}")
        print(f"Saved to: {self.output_path}")


if __name__ == "__main__":
    chunker = SemanticChunker()
    chunker.save()
