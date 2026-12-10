import json
import re
import statistics

from pathlib import Path

import camelot
import pdfplumber
import pymupdf


class TableExtractor:

    CAPTION_PATTERN = re.compile(
        r"\bTable\s+((?:[A-Z]\.)?\d+(?:\.\d+)+)"
        r"\s*\.?\s*(.*)",
        re.IGNORECASE
    )

    def __init__(
        self,
        pdf_path,
        output_dir="extracted"
    ):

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
    # 1. Find table captions
    # --------------------------------------------

    def find_captions(self):

        document = pymupdf.open(self.pdf_path)
        captions = []

        try:
            for page_index, page in enumerate(document):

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
                            "label": f"Table {match.group(1)}",
                            "caption": text,
                            "page": page_index + 1,
                            "bbox": line["bbox"]
                        })

        finally:
            document.close()

        return captions

    # --------------------------------------------
    # 2. Normalize cell text
    # --------------------------------------------

    @staticmethod
    def normalize_text(value):

        if value is None:
            return ""

        text = str(value)

        text = text.replace("\n", " ")
        text = text.replace("\r", " ")
        text = re.sub(r"\s+", " ", text)

        # Join words split by line-break hyphenation.
        # Example: "neigh-\nbours" -> "neighbours"
        text = re.sub(
            r"(?<=[A-Za-z])-\s+(?=[a-z])",
            "",
            text
        )

        return text.strip()

    # --------------------------------------------
    # 3. Clean extracted matrix
    # --------------------------------------------

    def normalize_matrix(self, matrix):

        if matrix is None:
            return []

        cleaned = []

        for row in matrix:

            if row is None:
                continue

            cells = [
                self.normalize_text(cell)
                for cell in row
            ]

            if not any(cells):
                continue

            cleaned.append(cells)

        if not cleaned:
            return []

        # Remove columns that are empty in every row.
        max_columns = max(
            len(row) for row in cleaned
        )

        cleaned = [
            row + [""] * (max_columns - len(row))
            for row in cleaned
        ]

        keep_columns = [
            index
            for index in range(max_columns)
            if any(row[index] for row in cleaned)
        ]

        cleaned = [
            [row[index] for index in keep_columns]
            for row in cleaned
        ]

        # Remove completely empty rows.
        cleaned = [
            row for row in cleaned
            if any(row)
        ]

        return cleaned

    # --------------------------------------------
    # 4. Extract candidates using Camelot
    # --------------------------------------------

    def extract_camelot_candidates(self, page_number):

        candidates = []

        # Stream configurations for tables without
        # strong cell borders.
        stream_configs = [
            {"row_tol": 5, "column_tol": 0},
            {"row_tol": 10, "column_tol": 5},
            {"row_tol": 15, "column_tol": 10},
            {"row_tol": 20, "column_tol": 15}
        ]

        for config in stream_configs:

            try:
                tables = camelot.read_pdf(
                    str(self.pdf_path),
                    pages=str(page_number),
                    flavor="stream",
                    row_tol=config["row_tol"],
                    column_tol=config["column_tol"],
                    edge_tol=100
                )

                for table in tables:

                    matrix = self.normalize_matrix(
                        table.df.values.tolist()
                    )

                    if matrix:
                        candidates.append({
                            "matrix": matrix,
                            "method": "camelot_stream",
                            "configuration": config,
                            "parser_accuracy": float(
                                getattr(
                                    table,
                                    "accuracy",
                                    0
                                )
                            ),
                            "parser_whitespace": float(
                                getattr(
                                    table,
                                    "whitespace",
                                    100
                                )
                            )
                        })

            except Exception:
                continue

        # Lattice configurations for tables
        # containing visible grid lines.
        for line_scale in [15, 30, 50]:

            try:
                tables = camelot.read_pdf(
                    str(self.pdf_path),
                    pages=str(page_number),
                    flavor="lattice",
                    line_scale=line_scale
                )

                for table in tables:

                    matrix = self.normalize_matrix(
                        table.df.values.tolist()
                    )

                    if matrix:
                        candidates.append({
                            "matrix": matrix,
                            "method": "camelot_lattice",
                            "configuration": {
                                "line_scale": line_scale
                            },
                            "parser_accuracy": float(
                                getattr(
                                    table,
                                    "accuracy",
                                    0
                                )
                            ),
                            "parser_whitespace": float(
                                getattr(
                                    table,
                                    "whitespace",
                                    100
                                )
                            )
                        })

            except Exception:
                continue

        return candidates

    # --------------------------------------------
    # 5. Extract candidates using pdfplumber
    # --------------------------------------------

    def extract_pdfplumber_candidates(self, page_number):

        candidates = []

        strategies = [
            {
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines"
            },
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "text"
            },
            {
                "vertical_strategy": "lines",
                "horizontal_strategy": "text"
            },
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "lines"
            }
        ]

        try:
            with pdfplumber.open(self.pdf_path) as pdf:

                page = pdf.pages[page_number - 1]

                for strategy in strategies:

                    try:
                        extracted_tables = page.extract_tables(
                            table_settings={
                                **strategy,
                                "snap_tolerance": 3,
                                "join_tolerance": 3,
                                "intersection_tolerance": 5,
                                "text_tolerance": 3
                            }
                        )

                        for matrix in extracted_tables:

                            matrix = self.normalize_matrix(
                                matrix
                            )

                            if matrix:
                                candidates.append({
                                    "matrix": matrix,
                                    "method": "pdfplumber",
                                    "configuration": strategy,
                                    "parser_accuracy": None,
                                    "parser_whitespace": None
                                })

                    except Exception:
                        continue

        except Exception:
            pass

        return candidates

    # --------------------------------------------
    # 6. Validate and score candidates
    # --------------------------------------------

    def score_candidate(self, candidate):

        matrix = candidate["matrix"]

        if len(matrix) < 2:
            return 0.0

        column_counts = [
            len(row) for row in matrix
        ]

        expected_columns = max(
            set(column_counts),
            key=column_counts.count
        )

        if expected_columns < 2:
            return 0.0

        consistency = (
            sum(
                count == expected_columns
                for count in column_counts
            )
            / len(column_counts)
        )

        total_cells = sum(column_counts)

        nonempty_cells = sum(
            bool(cell.strip())
            for row in matrix
            for cell in row
        )

        nonempty_ratio = (
            nonempty_cells / total_cells
            if total_cells else 0
        )

        header = " ".join(matrix[0]).lower()

        header_keywords = [
            "algorithm",
            "feature",
            "method",
            "model",
            "name",
            "value",
            "category",
            "description",
            "parameter",
            "result",
            "type"
        ]

        header_score = min(
            sum(
                keyword in header
                for keyword in header_keywords
            ) / 3,
            1.0
        )

        row_count_score = min(
            len(matrix) / 6,
            1.0
        )

        # Prefer structurally consistent candidates.
        score = (
            consistency * 45
            + nonempty_ratio * 25
            + header_score * 20
            + row_count_score * 10
        )

        # Use parser accuracy as a small additional signal.
        parser_accuracy = candidate.get(
            "parser_accuracy"
        )

        if parser_accuracy is not None:
            score = (
                score * 0.85
                + min(parser_accuracy, 100) * 0.15
            )

        return round(score, 2)

    # --------------------------------------------
    # 7. Select best candidate
    # --------------------------------------------

    def extract_candidates(self, page_number):

        candidates = []

        candidates.extend(
            self.extract_camelot_candidates(
                page_number
            )
        )

        candidates.extend(
            self.extract_pdfplumber_candidates(
                page_number
            )
        )

        evaluated = []

        for candidate in candidates:

            score = self.score_candidate(candidate)

            candidate["quality_score"] = score

            evaluated.append(candidate)

        evaluated.sort(
            key=lambda item: item["quality_score"],
            reverse=True
        )

        return evaluated

    # --------------------------------------------
    # 8. Convert candidate to table structure
    # --------------------------------------------

    def build_table(self, caption, candidate):

        matrix = candidate["matrix"]

        headers = matrix[0]

        rows = matrix[1:]

        expected_columns = len(headers)

        normalized_rows = []

        for row in rows:

            row = row[:expected_columns]

            row += [""] * (
                expected_columns - len(row)
            )

            normalized_rows.append(row)

        score = candidate["quality_score"]

        status = (
            "extracted"
            if score >= 70
            else "needs_review"
        )

        return {
            "label": caption["label"],
            "caption": caption["caption"],
            "page": caption["page"],
            "status": status,
            "headers": headers,
            "rows": normalized_rows,
            "row_count": len(normalized_rows),
            "column_count": len(headers),
            "quality_score": score,
            "metadata": {
                "source": self.pdf_path.name,
                "method": candidate["method"],
                "configuration": candidate["configuration"],
                "parser_accuracy": candidate.get(
                    "parser_accuracy"
                ),
                "parser_whitespace": candidate.get(
                    "parser_whitespace"
                )
            }
        }

    # --------------------------------------------
    # 9. Extract all tables
    # --------------------------------------------

    def extract(self):

        results = []

        captions = self.find_captions()

        for caption in captions:

            candidates = self.extract_candidates(
                caption["page"]
            )

            if not candidates:

                results.append({
                    "label": caption["label"],
                    "caption": caption["caption"],
                    "page": caption["page"],
                    "status": "needs_review",
                    "headers": [],
                    "rows": [],
                    "row_count": 0,
                    "column_count": 0,
                    "quality_score": 0,
                    "metadata": {
                        "source": self.pdf_path.name,
                        "method": "no_candidate_found"
                    }
                })

                continue

            best_candidate = candidates[0]

            results.append(
                self.build_table(
                    caption,
                    best_candidate
                )
            )

        return results

    # --------------------------------------------
    # 10. Save metadata
    # --------------------------------------------

    def save_json(self, output_path):

        tables = self.extract()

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
                tables,
                file,
                ensure_ascii=False,
                indent=4
            )

        successful = sum(
            table["status"] == "extracted"
            for table in tables
        )

        review = sum(
            table["status"] == "needs_review"
            for table in tables
        )

        print(f"\nTables detected: {len(tables)}")
        print(f"Extracted: {successful}")
        print(f"Needs review: {review}")
        print(f"Saved metadata: {output}")

        return tables