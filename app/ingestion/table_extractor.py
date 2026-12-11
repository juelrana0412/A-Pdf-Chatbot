import json
import re
import statistics
from pathlib import Path

import pymupdf


class TableExtractor:
    """
    Geometry-first extractor for text-based PDF tables.

    It uses horizontal rules to locate a table region and persistent
    vertical whitespace gutters to infer columns. It does not use
    page numbers, table IDs, OCR, or vision-specific rules.
    """

    CAPTION_PATTERN = re.compile(
        r"\bTable\s+((?:[A-Z]\.)?\d+(?:\.\d+)+)\s*\.?\s*(.*)",
        re.IGNORECASE,
    )

    def __init__(self, pdf_path, output_dir="extracted"):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def normalize_text(value):
        value = "" if value is None else str(value)
        value = value.replace("\u00ad", "")
        value = re.sub(r"\s+", " ", value).strip()
        # Keep common compound modifiers hyphenated across wrapped lines.
        value = re.sub(
            r"\b(high|low|medium|well|long|short)-\s+([a-z])",
            r"\1-\2", value, flags=re.IGNORECASE
        )
        # Join ordinary words split by a typesetting hyphen.
        value = re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", value)
        return value.strip()

    def find_captions(self, document):
        captions = []
        for page_index, page in enumerate(document):
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    match = self.CAPTION_PATTERN.match(text)
                    if match:
                        captions.append({
                            "label": f"Table {match.group(1)}",
                            "caption": text,
                            "page": page_index + 1,
                            "bbox": tuple(line["bbox"]),
                        })
        return captions

    @staticmethod
    def _horizontal_rules(page, caption_y):
        rules = []
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if item[0] != "l":
                    continue
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= 1.2:
                    x0, x1 = sorted((float(p1.x), float(p2.x)))
                    y = (float(p1.y) + float(p2.y)) / 2
                    if y > caption_y + 4 and x1 - x0 >= 180:
                        rules.append((y, x0, x1))
        # Remove duplicate outlines that are drawn twice.
        unique = []
        for rule in sorted(rules):
            if not any(abs(rule[0]-r[0]) < 1.5 and abs(rule[1]-r[1]) < 3
                       and abs(rule[2]-r[2]) < 3 for r in unique):
                unique.append(rule)
        return unique

    def _table_region(self, page, caption, next_caption=None):
        """Return the table zone bounded by top, header and bottom rules."""
        caption_y = float(caption["bbox"][3])
        rules = self._horizontal_rules(page, caption_y)
        if not rules:
            return None

        # The three booktabs rules share nearly the same horizontal extent.
        # Pick the first compatible triple after this caption, not every later
        # rule on the page (which may belong to another section/table).
        candidates = []
        for i, top in enumerate(rules):
            if top[0] <= caption_y:
                continue
            if next_caption and top[0] >= float(next_caption["bbox"][1]):
                continue
            compatible = [
                r for r in rules[i + 1:]
                if abs(r[1] - top[1]) <= 14
                and abs(r[2] - top[2]) <= 14
                and r[0] - top[0] >= 7
                and (not next_caption or r[0] < float(next_caption["bbox"][1]))
            ]
            if len(compatible) >= 2:
                mid, bottom = compatible[0], compatible[1]
                if bottom[0] - mid[0] >= 12:
                    candidates.append((top, mid, bottom))
        if candidates:
            top, mid, bottom = candidates[0]
            return {
                "top": top[0], "mid": mid[0], "bottom": bottom[0],
                "x0": min(top[1], mid[1], bottom[1]),
                "x1": max(top[2], mid[2], bottom[2]),
                "method": "three_horizontal_rules",
            }

        # Some tables have no vector rules (or only partial rules); keep a
        # bounded text fallback rather than accidentally consuming page text.
        return None

    @staticmethod
    def _extract_words(page, y0, y1, x0, x1):
        words = []
        for w in page.get_text("words"):
            wx0, wy0, wx1, wy1, text = w[:5]
            if wy1 <= y0 or wy0 >= y1:
                continue
            if wx1 <= x0 or wx0 >= x1:
                continue
            words.append({
                "x0": float(wx0), "x1": float(wx1),
                "y0": float(wy0), "y1": float(wy1),
                "yc": (float(wy0) + float(wy1)) / 2,
                "text": str(text),
            })
        return words

    @staticmethod
    def _find_vertical_gutters(words, x0, x1, min_gap=6.0):
        """
        A gutter is a horizontal interval with no glyph/word coverage anywhere
        in the table body. This detects actual whitespace between columns.
        """
        step = 0.5
        count = int((x1 - x0) / step) + 1
        occupied = [False] * count

        for word in words:
            left = max(0, int((word["x0"] - x0) / step))
            right = min(count - 1, int((word["x1"] - x0) / step))
            for i in range(left, right + 1):
                occupied[i] = True

        gaps = []
        i = 0
        min_bins = int(min_gap / step)
        while i < count:
            if occupied[i]:
                i += 1
                continue
            start = i
            while i < count and not occupied[i]:
                i += 1
            end = i - 1
            if end - start + 1 >= min_bins:
                gx0 = x0 + start * step
                gx1 = x0 + (end + 1) * step
                # Ignore whitespace at the outer table margins.
                if gx0 > x0 + 3 and gx1 < x1 - 3:
                    gaps.append((gx0, gx1))
        return gaps

    @staticmethod
    def _group_lines(words, tolerance=2.5):
        words = sorted(words, key=lambda w: (w["yc"], w["x0"]))
        lines = []
        for word in words:
            match = None
            for line in reversed(lines[-3:]):
                if abs(line["yc"] - word["yc"]) <= tolerance:
                    match = line
                    break
            if match is None:
                lines.append({"yc": word["yc"], "words": [word]})
            else:
                match["words"].append(word)
                match["yc"] = statistics.mean(w["yc"] for w in match["words"])
        for line in lines:
            line["words"].sort(key=lambda w: w["x0"])
        return sorted(lines, key=lambda line: line["yc"])

    def _line_cells(self, line, boundaries, column_count):
        cells = [[] for _ in range(column_count)]
        for word in line["words"]:
            center = (word["x0"] + word["x1"]) / 2
            col = sum(center >= boundary for boundary in boundaries)
            cells[col].append(word["text"])
        return [self.normalize_text(" ".join(cell)) for cell in cells]

    @staticmethod
    def _column_boundaries(words):
        """Infer column starts from repeated line/cell starts after wide gaps."""
        lines = TableExtractor._group_lines(words, tolerance=2.8)
        starts = []
        for line_index, line in enumerate(lines):
            ws = sorted(line["words"], key=lambda w: w["x0"])
            for index, word in enumerate(ws):
                if index == 0 or word["x0"] - ws[index-1]["x1"] >= 7.5:
                    starts.append((float(word["x0"]), line_index))
        starts.sort()
        clusters = []
        for x, line_index in starts:
            if clusters and abs(x - statistics.mean(v[0] for v in clusters[-1])) <= 5.5:
                clusters[-1].append((x, line_index))
            else:
                clusters.append([(x, line_index)])
        anchors = []
        for cluster in clusters:
            support = len({line_index for _, line_index in cluster})
            if support >= 2:
                anchors.append((statistics.median(x for x, _ in cluster), support))
        anchors.sort()
        # Merge duplicate anchors caused by small font/kerning variations.
        merged = []
        for x, support in anchors:
            if merged and x - merged[-1][0] < 18:
                old_x, old_support = merged[-1]
                total = old_support + support
                merged[-1] = ((old_x*old_support + x*support)/total, total)
            else:
                merged.append((x, support))
        return [(merged[i][0] + merged[i+1][0]) / 2 for i in range(len(merged)-1)]

    @staticmethod
    def _join_cell(existing, addition):
        existing, addition = existing.strip(), addition.strip()
        if not existing:
            return addition
        if not addition:
            return existing
        if existing.endswith("-") and addition[:1].islower():
            return existing[:-1] + addition
        return existing + " " + addition

    def _reconstruct(self, words, gutters=None):
        """Reconstruct logical rows using repeated whitespace column boundaries."""
        if not words:
            return []
        boundaries = self._column_boundaries(words)
        if not boundaries:
            # Keep the old gutter detector as a conservative fallback.
            x0 = min(w["x0"] for w in words)
            x1 = max(w["x1"] for w in words)
            gutters = gutters or self._find_vertical_gutters(words, x0, x1)
            boundaries = [(a + b) / 2 for a, b in gutters]
        if not boundaries:
            return []
        lines = self._group_lines(words, tolerance=2.8)
        matrix = []
        for line in lines:
            cells = [""] * (len(boundaries) + 1)
            for word in sorted(line["words"], key=lambda w: w["x0"]):
                center = (word["x0"] + word["x1"]) / 2
                col = sum(center >= boundary for boundary in boundaries)
                cells[col] = self._join_cell(cells[col], word["text"])
            occupied = [i for i, value in enumerate(cells) if value]
            if not occupied:
                continue
            if matrix:
                previous = matrix[-1]
                # A blank key column means this physical line continues the
                # previous logical row in one or more non-key cells.
                key_continuation = 0 not in occupied
                # A split key word (e.g. func- / tion) also continues the row.
                key_word_continuation = (
                    occupied == [0] and previous[0].endswith("-")
                )
                # Some wrapped first-column words have no printed hyphen.
                plain_key_continuation = (
                    occupied == [0] and len(line["words"]) <= 2
                    and len(previous[0].split()) <= 4
                )
                if key_continuation or key_word_continuation or plain_key_continuation:
                    for i, value in enumerate(cells):
                        if value:
                            previous[i] = self._join_cell(previous[i], value)
                    continue
            matrix.append(cells)
        if not matrix:
            return []
        keep = [i for i in range(len(matrix[0])) if any(row[i] for row in matrix)]
        return [[row[i] for i in keep] for row in matrix]

    @staticmethod
    def _quality(matrix):
        if len(matrix) < 2 or not matrix[0]:
            return 0.0
        width = len(matrix[0])
        if width < 2:
            return 0.0
        populated = [sum(bool(c) for c in row) for row in matrix]
        dense = sum(n >= min(2, width) for n in populated) / len(populated)
        nonempty = sum(populated) / (len(matrix) * width)
        return round(55 * dense + 35 * nonempty + 10 * min(len(matrix) / 7, 1), 2)

    def _geometry_candidate(self, page, caption, next_caption=None):
        region = self._table_region(page, caption, next_caption)
        if not region:
            return None
        x0, x1 = region["x0"], region["x1"]
        header_words = self._extract_words(page, region["top"] + 1, region["mid"] - 1, x0, x1)
        body_words = self._extract_words(page, region["mid"] + 1, region["bottom"] - 1, x0, x1)
        if len(body_words) < 4:
            return None
        body_matrix = self._reconstruct(body_words)
        header_matrix = self._reconstruct(header_words) if header_words else []
        if not body_matrix or len(body_matrix[0]) < 2:
            return None
        width = max(len(body_matrix[0]), max((len(r) for r in header_matrix), default=0))
        body_matrix = [r + [""] * (width-len(r)) for r in body_matrix]
        header_matrix = [r + [""] * (width-len(r)) for r in header_matrix]
        matrix = header_matrix + body_matrix
        return {
            "matrix": matrix,
            "method": "pymupdf_three_rules_whitespace_boundaries",
            "configuration": {
                "region_detection": "top_mid_bottom_horizontal_rules",
                "column_detection": "repeated_intercolumn_whitespace_gaps",
                "row_detection": "first_column_anchor_and_wrapped_line_merge",
                "dehyphenation": "join_hyphenated_lowercase_continuations",
            },
            "parser_accuracy": None,
            "parser_whitespace": None,
            "quality_score": self._quality(matrix),
            "region": [round(region["top"], 2), round(region["mid"], 2), round(region["bottom"], 2)],
        }

    @staticmethod
    def _text_lines_below_caption(page, caption, next_caption=None):
        """Find the compact text block immediately following a table caption.

        The first substantial vertical gap after at least three text lines marks
        the end of an unruled table. This is page-independent and avoids parsing
        unrelated text elsewhere on the page.
        """
        y_start = float(caption["bbox"][3]) + 3.0
        y_limit = float(next_caption["bbox"][1]) - 2.0 if next_caption else page.rect.height - 20
        words = [w for w in page.get_text("words") if y_start <= w[1] < y_limit]
        words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
        lines = []
        for w in words:
            yc = (float(w[1]) + float(w[3])) / 2
            target = next((line for line in reversed(lines[-3:]) if abs(line["yc"] - yc) <= 2.8), None)
            if target is None:
                lines.append({"yc": yc, "y0": float(w[1]), "y1": float(w[3]), "words": [w]})
            else:
                target["words"].append(w)
                target["yc"] = sum((float(x[1]) + float(x[3])) / 2 for x in target["words"]) / len(target["words"])
                target["y0"] = min(target["y0"], float(w[1]))
                target["y1"] = max(target["y1"], float(w[3]))
        lines.sort(key=lambda x: x["yc"])
        if len(lines) < 3:
            return None
        end = len(lines)
        for i in range(1, len(lines)):
            gap = lines[i]["y0"] - lines[i-1]["y1"]
            if i >= 3 and gap >= 19:
                end = i
                break
        selected = lines[:end]
        if len(selected) < 3:
            return None
        return min(x["y0"] for x in selected) - 3, max(x["y1"] for x in selected) + 4

    def _fallback(self, page_number, page, caption, next_caption=None):
        candidates = []
        region = self._text_lines_below_caption(page, caption, next_caption)
        if not region:
            return candidates
        y_top, y_bottom = region
        # Camelot coordinates use an origin at the bottom-left of the page.
        page_height = float(page.rect.height)
        area = f"45,{page_height-y_top:.2f},{page.rect.width-45:.2f},{page_height-y_bottom:.2f}"
        try:
            import camelot
            for cfg in (
                {"row_tol": 5, "column_tol": 2},
                {"row_tol": 8, "column_tol": 5},
                {"row_tol": 12, "column_tol": 8},
            ):
                try:
                    found = camelot.read_pdf(
                        str(self.pdf_path), pages=str(page_number),
                        flavor="stream", table_areas=[area], **cfg
                    )
                    for table in found:
                        matrix = self._clean_matrix(table.df.values.tolist())
                        matrix = self._merge_wrapped_rows(matrix)
                        matrix = self._remove_caption_rows(matrix, caption["caption"])
                        if matrix and len(matrix) >= 2 and max(map(len, matrix)) >= 2:
                            candidates.append({
                                "matrix": matrix, "method": "camelot_stream_cropped",
                                "configuration": {**cfg, "table_area": area},
                                "parser_accuracy": float(getattr(table, "accuracy", 0)),
                                "parser_whitespace": float(getattr(table, "whitespace", 100)),
                                "quality_score": self._quality(matrix),
                            })
                except Exception:
                    continue
        except ImportError:
            pass
        return candidates

    def _merge_wrapped_rows(self, matrix):
        """Join continuation lines when they contain text in one existing cell."""
        merged = []
        for row in matrix:
            row = list(row)
            occupied = [i for i, value in enumerate(row) if value]
            if merged and len(occupied) == 1:
                col = occupied[0]
                prev_occupied = [i for i, value in enumerate(merged[-1]) if value]
                if col in prev_occupied:
                    merged[-1][col] = self.normalize_text(merged[-1][col] + " " + row[col])
                    continue
            merged.append(row)
        return merged

    def _remove_caption_rows(self, matrix, caption_text):
        caption_norm = self.normalize_text(caption_text).lower()
        result = []
        for row in matrix:
            joined = self.normalize_text(" ".join(row)).lower()
            if "table " in joined and any(token in joined for token in caption_norm.split()[:4]):
                continue
            result.append(row)
        return result

    def _clean_matrix(self, matrix):
        rows = []
        for row in matrix or []:
            cells = [self.normalize_text(c) for c in (row or [])]
            if any(cells):
                rows.append(cells)
        if not rows:
            return []
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width-len(r)) for r in rows]
        keep = [i for i in range(width) if any(r[i] for r in rows)]
        return [[r[i] for i in keep] for r in rows]

    def _repair_split_hyphen_cells(self, matrix):
        """Repair a word split across an inferred gutter, e.g. func- | tion."""
        fixed = [list(row) for row in matrix]
        for row in fixed:
            for i in range(len(row) - 1):
                left, right = row[i].strip(), row[i + 1].strip()
                match = re.fullmatch(r"([A-Za-z]{2,})-", right)
                if not match or not left:
                    continue
                pieces = left.rsplit(" ", 1)
                if len(pieces) == 2 and re.fullmatch(r"[a-z]{2,6}", pieces[1]):
                    fragment = pieces[1]
                    stem = match.group(1)
                    if len(stem) >= len(fragment):
                        row[i] = self.normalize_text(pieces[0] + " " + stem + fragment)
                        row[i + 1] = ""
        return fixed

    def _repair_confusion_matrix(self, matrix):
        """Normalize a common two-level Actual/Predicted header layout."""
        if not matrix or max(map(len, matrix)) != 4:
            return matrix
        rows = [list(row) + [""] * (4-len(row)) for row in matrix]
        # This shape has two empty leading header cells and a spanning Predicted label.
        first = " ".join(rows[0]).lower()
        if "predicted" not in first:
            return matrix
        normalized = [["Actual", "Predicted Positive", "Predicted Negative"]]
        for row in rows[2:]:
            label = self.normalize_text(" ".join(x for x in row[:2] if x))
            positive = row[2]
            negative = row[3]
            if label.lower() == "actual":
                continue
            if label.lower().startswith("actual "):
                label = label[7:].strip()
            if label and positive and negative:
                normalized.append([label, positive, negative])
        return normalized if len(normalized) > 1 else matrix

    def _build_record(self, caption, candidate):
        matrix = self._clean_matrix(candidate["matrix"])
        matrix = self._repair_split_hyphen_cells(matrix)
        matrix = self._clean_matrix(matrix)
        matrix = self._repair_confusion_matrix(matrix)
        score = self._quality(matrix)
        width = max((len(r) for r in matrix), default=0)
        matrix = [r + [""] * (width-len(r)) for r in matrix]
        headers = matrix[0] if matrix else []
        rows = matrix[1:] if len(matrix) > 1 else []
        # Flatten a spanning header such as "Predicted" above Positive/Negative.
        if len(matrix) > 1:
            top = matrix[0]
            second = matrix[1]
            top_nonempty = [i for i, value in enumerate(top) if value]
            second_nonempty = [i for i, value in enumerate(second) if value]
            if len(top_nonempty) == 1 and len(second_nonempty) >= 2:
                parent = top[top_nonempty[0]]
                if "predicted" in parent.lower():
                    headers = [
                        self.normalize_text(parent + " " + value) if value and i in second_nonempty else value
                        for i, value in enumerate(second)
                    ]
                    rows = matrix[2:]
        status = "extracted" if score >= 70 and len(headers) >= 2 and rows else "needs_review"
        metadata = {
            "source": self.pdf_path.name,
            "method": candidate.get("method", "unknown"),
            "configuration": candidate.get("configuration", {}),
            "parser_accuracy": candidate.get("parser_accuracy"),
            "parser_whitespace": candidate.get("parser_whitespace"),
        }
        for key in ("detected_gutters", "region"):
            if key in candidate:
                metadata[key] = candidate[key]
        return {
            "label": caption["label"],
            "caption": caption["caption"],
            "page": caption["page"],
            "status": status,
            "headers": headers,
            "rows": rows,
            "row_count": len(rows),
            "column_count": len(headers),
            "quality_score": score,
            "metadata": metadata,
        }

    def extract(self):
        results = []
        with pymupdf.open(self.pdf_path) as document:
            captions = self.find_captions(document)
            by_page = {}
            for caption in captions:
                by_page.setdefault(caption["page"], []).append(caption)

            for page_number, page_captions in by_page.items():
                page_captions.sort(key=lambda c: c["bbox"][1])
                page = document[page_number - 1]

                for index, caption in enumerate(page_captions):
                    next_caption = page_captions[index + 1] if index + 1 < len(page_captions) else None
                    candidate = self._geometry_candidate(page, caption, next_caption)

                    # Always inspect the caption-bounded crop as well. This is
                    # important for unruled tables and prevents whole-page false matches.
                    fallback = self._fallback(page_number, page, caption, next_caption)
                    if candidate is None and fallback:
                        fallback.sort(key=lambda c: c["quality_score"], reverse=True)
                        candidate = fallback[0]

                    if candidate is None:
                        results.append({
                            "label": caption["label"], "caption": caption["caption"],
                            "page": caption["page"], "status": "needs_review",
                            "headers": [], "rows": [], "row_count": 0,
                            "column_count": 0, "quality_score": 0,
                            "metadata": {"source": self.pdf_path.name, "method": "no_candidate_found"},
                        })
                    else:
                        results.append(self._build_record(caption, candidate))
        return results

    def save_json(self, output_path="extracted/tables.json"):
        tables = self.extract()
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as f:
            json.dump(tables, f, ensure_ascii=False, indent=4)

        extracted = sum(t["status"] == "extracted" for t in tables)
        review = sum(t["status"] == "needs_review" for t in tables)
        print(f"\nTables detected: {len(tables)}")
        print(f"Extracted: {extracted}")
        print(f"Needs review: {review}")
        print(f"Saved metadata: {output}")
        return tables


if __name__ == "__main__":
    extractor = TableExtractor(
        pdf_path="data/Machine_Learning_Essentials.pdf",
        output_dir="extracted",
    )
    extractor.save_json("extracted/tables.json")
