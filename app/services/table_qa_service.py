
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
You are an expert assistant explaining tables from a Machine Learning textbook.

Explain the following table using ONLY the provided table data and caption.

Table ID: {table['label']}
Page: {table['page']}
Caption: {table['caption']}

Table Data:
{table_data}

Instructions:
1. Explain what the table represents.
2. Identify the columns and their meanings.
3. Explain important patterns and observations.
4. Do not invent missing information.
5. Do not assume relationships that are not supported by the data.

Provide a clear and structured explanation.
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
