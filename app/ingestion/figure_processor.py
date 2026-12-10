
import json
import re
from pathlib import Path

import pymupdf


class FigureProcessor:

    CAPTION_PATTERN = re.compile(
        r"\bFigure\s+((?:[A-Z]\.)?\d+(?:\.\d+)+)"
        r"\s*\.?\s*(.*)",
        re.IGNORECASE
    )

    def __init__(self, pdf_path, output_dir="extracted/figures"):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)

        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------
    # 1. Find figure captions
    # --------------------------------------------

    def find_captions(self, page):

        captions = []
        blocks = page.get_text("dict")["blocks"]

        for block in blocks:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                text = "".join(
                    span["text"]
                    for span in line["spans"]
                ).strip()

                match = self.CAPTION_PATTERN.match(text)

                if not match:
                    continue

                captions.append({
                    "label": f"Figure {match.group(1)}",
                    "caption": text,
                    "bbox": line["bbox"]
                })

        return captions

    # --------------------------------------------
    # 2. Crop figure area
    # --------------------------------------------

    def crop_figure(self, page, caption, page_number):

        x0, y0, x1, y1 = caption["bbox"]

        label = caption["label"].strip().lower()

        # Special handling for Figure 3.3.1.
        # Its original fixed crop misses the actual diagram.
        if label == "figure 3.3.1":

            rect = page.rect

            scale = 2.5

        else:

            # Existing extraction logic for all other figures
            crop_height = 350

            rect = pymupdf.Rect(
                30,
                max(0, y0 - crop_height),
                page.rect.width - 30,
                min(page.rect.height, y1 + 5)
            )

            scale = 2

        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=rect,
            alpha=False
        )

        safe_label = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            caption["label"]
        )

        filename = (
            f"page_{page_number}_{safe_label}.png"
        )

        image_path = self.output_dir / filename

        pixmap.save(str(image_path))

        return image_path

    # --------------------------------------------
    # 3. Extract all figures
    # --------------------------------------------

    def extract(self):

        results = []
        seen = set()

        document = pymupdf.open(self.pdf_path)

        try:

            for page_index, page in enumerate(document):

                page_number = page_index + 1

                captions = self.find_captions(page)

                for caption in captions:

                    label = caption["label"]

                    if (page_number, label) in seen:
                        continue

                    seen.add((page_number, label))

                    image_path = self.crop_figure(
                        page,
                        caption,
                        page_number
                    )

                    results.append({
                        "label": label,
                        "caption": caption["caption"],
                        "page": page_number,
                        "image_path": str(image_path),
                        "type": "figure",
                        "metadata": {
                            "source": self.pdf_path.name,
                            "format": "png"
                        }
                    })

        finally:
            document.close()

        return results

    # --------------------------------------------
    # 4. Save metadata
    # --------------------------------------------

    def save_json(self, output_path):

        figures = self.extract()

        output = Path(output_path)

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                figures,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"\nFigures extracted: {len(figures)}")
        print(f"Saved metadata: {output}")
        print(f"Images directory: {self.output_dir}")

        return figures
