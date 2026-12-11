
from app.retrieval.table_retriever import TableRetriever
from app.services.llm_service import LLMService


class TableQAService:

    def __init__(self):
        self.retriever = TableRetriever()
        self.llm = LLMService()

    def answer(self, table_id: str):

        tables = self.retriever.retrieve(table_id)

        if not tables:
            return {
                "success": False,
                "message": f"{table_id} was not found in the extracted tables.",
                "sources": []
            }

        results = []

        for table in tables:

            table_data = "\n".join(
                " | ".join(str(cell) for cell in row)
                for row in table["rows"]
            )

            prompt = f"""
You are an expert assistant explaining tables from a
Machine Learning textbook.

TABLE INFORMATION:
Table ID: {table['label']}
Page: {table['page']}
Caption: {table['caption']}

COMPLETE TABLE DATA:
{table_data}

INSTRUCTIONS:
1. Explain the purpose of this table.
2. Explain every column.
3. Use all available data rows in your explanation.
4. Identify important patterns supported by the data.
5. Do not ignore rows or columns.
6. Do not invent missing values.
7. If some cells are empty or unreadable, mention them.
8. Distinguish observations from interpretations.

Provide a structured explanation.
"""
            explanation = self.llm.generate_response(prompt)

            results.append({
                "table_id": table["label"],
                "page": table["page"],
                "caption": table["caption"],
                "answer": explanation
            })

        return {
            "success": True,
            "sources": results
        }
