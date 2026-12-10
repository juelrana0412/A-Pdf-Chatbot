import re


class QueryRouter:

    FIGURE_KEYWORDS = [
        "figure",
        "diagram",
        "chart",
        "graph",
        "tree",
        "decision tree",
        "flowchart",
        "illustration"
    ]

    def route(self, question: str):

        question = question.strip()

        figure_match = re.search(
            r"\bfigure\s+(\d+(?:\.\d+)+)\b",
            question,
            re.IGNORECASE
        )

        table_match = re.search(
            r"\btable\s+(\d+(?:\.\d+)+)\b",
            question,
            re.IGNORECASE
        )

        if figure_match:
            return {
                "type": "figure",
                "document_id": f"Figure {figure_match.group(1)}"
            }

        if table_match:
            return {
                "type": "table",
                "document_id": f"Table {table_match.group(1)}"
            }

        # Detect implicit figure-related questions
        figure_pattern = (
            r"\b(?:"
            + "|".join(
                re.escape(keyword)
                for keyword in self.FIGURE_KEYWORDS
            )
            + r")\b"
        )

        if re.search(
            figure_pattern,
            question,
            re.IGNORECASE
        ):
            return {
                "type": "figure_search",
                "document_id": None
            }

        return {
            "type": "text",
            "document_id": None
        }