
import json
import re
import warnings
from pathlib import Path

import camelot
import pdfplumber


class TableExtractor:

    CAPTION_PATTERN = re.compile(
        r"\bTable\s*((?:[A-Z]\.)?\d+(?:\.\d+)+)"
        r"\s*\.?\s*(.*)",
        re.IGNORECASE
    )

    ROW_TOLERANCES = [5, 10, 15]

    def __init__(self, pdf_path):
        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

    # --------------------------------------------------
    # 1. Clean cell content
    # --------------------------------------------------

    @staticmethod
    def clean(value):
        return re.sub(
            r"\s+",
            " ",
            str(value or "")
        ).strip()

    # --------------------------------------------------
    # 2. Find table captions
    # --------------------------------------------------

    def find_captions(self):
        captions = {}

        with pdfplumber.open(self.pdf_path) as pdf:

            for page_number, page in enumerate(pdf.pages, 1):

                text = page.extract_text() or ""

                for match in self.CAPTION_PATTERN.finditer(text):

                    label = f"Table {match.group(1)}"

                    captions[label] = {
                        "label": label,
                        "caption": match.group(0).strip(),
                        "page": page_number
                    }

        return list(captions.values())

    # --------------------------------------------------
    # 3. Extract candidate tables
    # --------------------------------------------------

    def extract_candidates(self, page_number):
        candidates = []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            for flavor in ("stream", "lattice"):

                for row_tolerance in self.ROW_TOLERANCES:

                    try:
                        tables = camelot.read_pdf(
                            str(self.pdf_path),
                            pages=str(page_number),
                            flavor=flavor,
                            row_tol=row_tolerance,
                            column_tol=10,
                            split_text=True,
                            strip_text="\n"
                        )

                        for table in tables:

                            rows = [
                                [
                                    self.clean(cell)
                                    for cell in row
                                ]
                                for row in table.df.values.tolist()
                            ]

                            rows = [
                                row for row in rows
                                if any(row)
                            ]

                            if len(rows) < 2:
                                continue

                            candidate = {
                                "rows": rows,
                                "flavor": flavor,
                                "row_tolerance": row_tolerance,
                                "accuracy": float(
                                    table.parsing_report.get(
                                        "accuracy", 0
                                    )
                                ),
                                "whitespace": float(
                                    table.parsing_report.get(
                                        "whitespace", 100
                                    )
                                )
                            }

                            candidate["score"] = (
                                self.score_candidate(candidate)
                            )

                            if candidate["score"] > 0:
                                candidates.append(candidate)

                    except Exception:
                        continue

        return candidates

    # --------------------------------------------------
    # 4. Calculate structural quality score
    # --------------------------------------------------

    @staticmethod
    def score_candidate(candidate):

        rows = candidate["rows"]

        if len(rows) < 2:
            return 0

        column_count = max(
            len(row) for row in rows
        )

        if column_count < 2 or column_count > 12:
            return 0

        normalized_rows = [
            row + [""] * (column_count - len(row))
            for row in rows
        ]

        total_cells = len(normalized_rows) * column_count

        filled_cells = sum(
            bool(cell)
            for row in normalized_rows
            for cell in row
        )

        if total_cells == 0:
            return 0

        # Percentage of non-empty cells
        density = filled_cells / total_cells

        if density < 0.25:
            return 0

        # Percentage of rows with at least two filled cells
        row_consistency = sum(
            sum(bool(cell) for cell in row) >= 2
            for row in normalized_rows
        ) / len(normalized_rows)

        # Percentage of columns containing data in multiple rows
        column_consistency = sum(
            sum(bool(row[col]) for row in normalized_rows) >= 2
            for col in range(column_count)
        ) / column_count

        # Camelot's parsing accuracy
        parsing_accuracy = max(
            0,
            min(1, candidate["accuracy"] / 100)
        )

        score = (
            0.25 * density
            + 0.25 * row_consistency
            + 0.25 * column_consistency
            + 0.25 * parsing_accuracy
        )

        return round(score, 4)

    # --------------------------------------------------
    # 5. Normalize table rows
    # --------------------------------------------------

    @staticmethod
    def normalize(rows):

        if not rows:
            return []

        max_columns = max(
            len(row) for row in rows
        )

        return [
            row + [""] * (max_columns - len(row))
            for row in rows
        ]

    # --------------------------------------------------
    # 6. Remove duplicate candidates
    # --------------------------------------------------

    @staticmethod
    def remove_duplicates(candidates):

        unique = {}

        for candidate in candidates:

            rows = candidate["rows"]

            signature = tuple(
                tuple(row)
                for row in rows
            )

            previous = unique.get(signature)

            if (
                previous is None
                or candidate["score"] > previous["score"]
            ):
                unique[signature] = candidate

        return list(unique.values())

    # --------------------------------------------------
    # 7. Extract all tables
    # --------------------------------------------------

    def extract(self):

        captions = self.find_captions()
        results = []

        print(f"Captions found: {len(captions)}")

        for caption in captions:

            page_number = caption["page"]

            candidates = self.extract_candidates(
                page_number
            )

            candidates = self.remove_duplicates(
                candidates
            )

            if not candidates:

                results.append({
                    **caption,
                    "status": "needs_review",
                    "quality_score": 0,
                    "reason": "No valid table candidate found"
                })

                continue

            # Select the best structural candidate
            best = max(
                candidates,
                key=lambda item: item["score"]
            )

            rows = self.normalize(best["rows"])

            quality_score = round(
                best["score"] * 100,
                2
            )

            # Quality thresholds
            if quality_score < 55:

                results.append({
                    **caption,
                    "status": "needs_review",
                    "quality_score": quality_score,
                    "reason": "Low structural quality"
                })

                continue

            results.append({
                **caption,
                "status": "extracted",
                "headers": rows[0],
                "rows": rows[1:],
                "row_count": len(rows) - 1,
                "column_count": len(rows[0]),
                "quality_score": quality_score,
                "metadata": {
                    "source": self.pdf_path.name,
                    "method": best["flavor"],
                    "row_tolerance": best["row_tolerance"],
                    "camelot_accuracy": best["accuracy"],
                    "camelot_whitespace": best["whitespace"]
                }
            })

        return results

    # --------------------------------------------------
    # 8. Save extraction results
    # --------------------------------------------------

    def save_json(self, output_path):

        results = self.extract()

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
                results,
                file,
                ensure_ascii=False,
                indent=4
            )

        extracted = sum(
            item["status"] == "extracted"
            for item in results
        )

        review = len(results) - extracted

        print("\n========== EXTRACTION SUMMARY ==========")
        print(f"Total captions: {len(results)}")
        print(f"Extracted: {extracted}")
        print(f"Needs review: {review}")

        print(f"Saved to: {output}")

        return results
