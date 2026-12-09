
import re


class QueryRouter:

    def route(self, question: str):

        figure_match = re.search(
            r"\bfigure\s+([0-9]+(?:\.[0-9]+)+)\b",
            question,
            re.IGNORECASE
        )

        table_match = re.search(
            r"\btable\s+([0-9]+(?:\.[0-9]+)+)\b",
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

        return {
            "type": "text",
            "document_id": None
        }
