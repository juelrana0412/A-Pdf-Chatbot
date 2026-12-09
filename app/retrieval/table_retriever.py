
import json
from pathlib import Path


class TableRetriever:

    def __init__(self, metadata_path="extracted/tables.json"):
        self.metadata_path = Path(metadata_path)

        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.tables = json.load(file)

    def retrieve(self, table_id: str):

        target = table_id.strip().lower()

        matches = [
            table for table in self.tables
            if table.get("label", "").strip().lower() == target
            and table.get("status") == "extracted"
            and table.get("rows")
        ]

        if not matches:
            return None

        return [
            {
                "label": table["label"],
                "caption": table.get("caption", ""),
                "page": table["page"],
                "rows": table["rows"],
                "row_count": table.get("row_count", 0),
                "column_count": table.get("column_count", 0),
                "quality_score": table.get("quality_score")
            }
            for table in matches
        ]
