
import json
from pathlib import Path


class FigureRetriever:

    def __init__(
        self,
        metadata_path="extracted/figures.json"
    ):
        self.metadata_path = Path(metadata_path)

        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.figures = json.load(file)

    def retrieve(self, figure_id: str):

        target = figure_id.strip().lower()

        matches = [
            figure for figure in self.figures
            if figure["label"].strip().lower() == target
        ]

        if not matches:
            return None

        results = []

        for figure in matches:
            image_path = Path(figure["image_path"])

            if not image_path.exists():
                continue

            results.append({
                "label": figure["label"],
                "caption": figure["caption"],
                "page": figure["page"],
                "image_path": str(image_path),
            })

        return results if results else None
