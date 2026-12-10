import json
import re

from pathlib import Path
from sentence_transformers import SentenceTransformer, util


class FigureRetriever:

    def __init__(
        self,
        metadata_path="extracted/figures.json",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        threshold=0.30
    ):

        self.metadata_path = Path(metadata_path)
        self.threshold = threshold

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Figure metadata not found: {self.metadata_path}"
            )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:
            self.figures = json.load(file)

        self.model = SentenceTransformer(model_name)

        self.figure_texts = [
            f"{figure.get('label', '')}. "
            f"{figure.get('caption', '')}"
            for figure in self.figures
        ]

        self.figure_embeddings = self.model.encode(
            self.figure_texts,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

    def retrieve(self, query: str, top_k=3):

        query = query.strip()

        # 1. Exact Figure ID matching
        figure_match = re.search(
            r"\bfigure\s+(\d+(?:\.\d+)+)\b",
            query,
            re.IGNORECASE
        )

        if figure_match:

            target = f"figure {figure_match.group(1)}".lower()

            matches = [
                figure for figure in self.figures
                if figure["label"].strip().lower() == target
            ]

            return self._prepare_results(matches)

        # 2. Semantic figure retrieval
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        similarities = util.cos_sim(
            query_embedding,
            self.figure_embeddings
        )[0]

        top_results = similarities.topk(
            min(top_k, len(self.figures))
        )

        results = []

        for score, index in zip(
            top_results.values,
            top_results.indices
        ):

            similarity_score = float(score)

            if similarity_score < self.threshold:
                continue

            figure = self.figures[int(index)]

            image_path = Path(figure["image_path"])

            if not image_path.exists():
                continue

            results.append({
                "label": figure["label"],
                "caption": figure["caption"],
                "page": figure["page"],
                "image_path": str(image_path),
                "similarity_score": similarity_score
            })

        return results

    def _prepare_results(self, figures):

        results = []

        for figure in figures:

            image_path = Path(figure["image_path"])

            if not image_path.exists():
                continue

            results.append({
                "label": figure["label"],
                "caption": figure["caption"],
                "page": figure["page"],
                "image_path": str(image_path),
                "similarity_score": 1.0
            })

        return results