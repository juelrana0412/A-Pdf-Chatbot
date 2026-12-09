
import pymupdf
import re
import json
from pathlib import Path


class PDFExtractor:

    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

    def extract(self):
        document = pymupdf.open(self.pdf_path)

        extracted_pages = []
        current_section = "Introduction"

        for page_index, page in enumerate(document):

            # Extract text from current page
            text = page.get_text("text", sort=True)

            # Remove excessive blank lines
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = text.strip()

            # Detect section headings
            headings = re.findall(
                r"(?m)^\s*(\d+(?:\.\d+)*\s+[^\n]+)",
                text
            )

            if headings:
                current_section = headings[-1].strip()

            page_data = {
                "page": page_index + 1,
                "section": current_section,
                "text": text,
                "type": "text",
                "metadata": {
                    "source": self.pdf_path.name,
                    "total_pages": len(document)
                }
            }

            extracted_pages.append(page_data)

        document.close()

        return extracted_pages

    def save_jsonl(self, output_path: str):

        pages = self.extract()

        output = Path(output_path)
        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output.open("w", encoding="utf-8") as file:

            for page in pages:
                file.write(
                    json.dumps(
                        page,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"Total pages extracted: {len(pages)}")
        print(f"Saved to: {output}")

        return pages
