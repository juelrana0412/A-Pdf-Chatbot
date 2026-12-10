
import re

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

        # --------------------------------
        # 1. Figure RAG
        # --------------------------------

        if route["type"] in ("figure", "figure_search"):

            figure_query = (
                route["document_id"]
                if route["type"] == "figure"
                else question
            )

            result = self.figure_service.answer(figure_query)

            if result["success"]:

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
                            "score": item.get(
                                "similarity_score",
                                1.0
                            )
                        }
                        for item in figures
                    ],
                    "calculation": None
                }

            # If no relevant figure is found,
            # continue with Text RAG.

        # --------------------------------
        # 2. Table RAG
        # --------------------------------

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

        # --------------------------------
        # 3. Calculator
        # --------------------------------

        expression = self.detect_calculation(question)

        if expression:

            calculation = self.calculator.calculate(
                expression
            )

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

        # --------------------------------
        # 4. Text RAG
        # --------------------------------

        retrieved_chunks = self.retriever.retrieve(
            question
        )

        if not retrieved_chunks:

            return {
                "question": question,
                "answer": (
                    "I could not find relevant information "
                    "in the provided PDF."
                ),
                "sources": [],
                "calculation": None
            }

        # Build context using all retrieved chunks

        context = "\n\n".join(
            f"[Page {chunk['page']}]\n{chunk['text']}"
            for chunk in retrieved_chunks
        )

        prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question using ONLY the provided PDF context.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Answer accurately and clearly using the provided context.
2. Do not invent facts, definitions, formulas, or examples.
3. If the context does not contain enough information,
   clearly say so.
4. Keep the answer concise and avoid unnecessary repetition.
5. Use headings and bullet points only when helpful.
6. Do not list all retrieved pages or sources in your answer.
   Source references are displayed separately.

MATHEMATICAL FORMATTING:

7. Write mathematical expressions using valid LaTeX.
8. For inline equations, use:
   \\( y = mx + b \\)

9. For standalone equations, use:
   \\[
   y = mx + b
   \\]

10. Never put semicolons between mathematical symbols.
11. Never use malformed LaTeX such as:
    [ y ;=; mx ;+; b ]

12. Use proper subscripts, superscripts, fractions,
    summations, and Greek letters when needed.
13. Do not create equations unsupported by the PDF.
14. Explain the meaning of equations when relevant.

Return only the final answer.
"""

        answer = self.llm.generate_response(prompt)

        # --------------------------------
        # 5. Select Most Relevant Source
        # --------------------------------

        best_chunk = max(
            retrieved_chunks,
            key=lambda chunk: chunk.get(
                "reranker_score",
                chunk.get("score", 0.0)
            )
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": best_chunk["chunk_id"],
                    "page": best_chunk["page"],
                    "score": best_chunk.get(
                        "reranker_score",
                        best_chunk.get("score", 0.0)
                    )
                }
            ],
            "calculation": None
        }

    # --------------------------------
    # 6. Calculation Detection
    # --------------------------------

    def detect_calculation(self, question: str):
        match = re.search(
            r"(?<![\w.])"
            r"(\d+(?:\.\d+)?"
            r"(?:\s*(?:\*\*|[+\-*/%])\s*\d+(?:\.\d+)?)+)"
            r"(?![\w.])",
            question
        )

        return match.group(1) if match else None