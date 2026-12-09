
from app.services.query_router import QueryRouter
from app.services.figure_qa_service import FigureQAService
from app.services.table_qa_service import TableQAService
from app.retrieval.retriever import Retriever
from app.services.llm_service import LLMService
from app.services.calculator import Calculator


class QAService:

    def __init__(self, top_k=5):
        self.router = QueryRouter()
        self.figure_service = FigureQAService()
        self.table_service = TableQAService()

        self.retriever = Retriever(top_k=top_k)
        self.llm = LLMService()
        self.calculator = Calculator()

    def answer(self, question: str):

        route = self.router.route(question)

        # Figure RAG
        if route["type"] == "figure":

            result = self.figure_service.answer(
                route["document_id"]
            )

            if not result["success"]:
                return {
                    "question": question,
                    "answer": result["message"],
                    "sources": [],
                    "calculation": None
                }

            figures = result["sources"]

            return {
                "question": question,
                "answer": "\n\n".join(
                    item["answer"] for item in figures
                ),
                "sources": [
                    {
                        "chunk_id": item["figure_id"],
                        "page": item["page"],
                        "score": 1.0
                    }
                    for item in figures
                ],
                "calculation": None
            }

        # Table RAG
        if route["type"] == "table":

            result = self.table_service.answer(
                route["document_id"]
            )

            if not result["success"]:
                return {
                    "question": question,
                    "answer": result["message"],
                    "sources": [],
                    "calculation": None
                }

            tables = result["sources"]

            return {
                "question": question,
                "answer": "\n\n".join(
                    item["answer"] for item in tables
                ),
                "sources": [
                    {
                        "chunk_id": item["table_id"],
                        "page": item["page"],
                        "score": 1.0
                    }
                    for item in tables
                ],
                "calculation": None
            }

        # Calculator
        expression = self.detect_calculation(question)

        if expression:
            calculation = self.calculator.calculate(expression)

            if calculation["success"]:
                return {
                    "question": question,
                    "answer": (
                        f"The calculated result is "
                        f"{calculation['result']}."
                    ),
                    "sources": [],
                    "calculation": calculation
                }

        # Text RAG
        retrieved_chunks = self.retriever.retrieve(question)

        context = "\n\n".join(
            f"[Page {chunk['page']}]\n{chunk['text']}"
            for chunk in retrieved_chunks
        )

        prompt = f"""
Answer the user's question using ONLY the context below.

Context:
{context}

Question:
{question}

Instructions:
- Answer clearly.
- Do not invent information.
- If the context does not contain the answer, say so.
- Mention relevant page numbers.
"""

        answer = self.llm.generate_response(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "score": chunk["score"]
                }
                for chunk in retrieved_chunks
            ],
            "calculation": None
        }

    def detect_calculation(self, question: str):
        import re

        match = re.search(
            r"(\d+(?:\.\d+)?\s*[\+\-\*/%]\s*\d+(?:\.\d+)?(?:\s*\*\*\s*\d+)?)",
            question
        )

        return match.group(1) if match else None
