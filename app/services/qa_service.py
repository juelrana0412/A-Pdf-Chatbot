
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


    # ----------------------------------------
    # STREAMING QA
    # ----------------------------------------

    def stream_answer(self, question: str):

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

                answer = "\n\n".join(
                    item["answer"] for item in figures
                )

                sources = [
                    {
                        "chunk_id": item["figure_id"],
                        "page": item["page"],
                        "score": item.get("similarity_score", 1.0)
                    }
                    for item in figures
                ]

                yield {
                    "type": "token",
                    "content": answer
                }

                yield {
                    "type": "sources",
                    "content": sources
                }

                yield {
                    "type": "calculation",
                    "content": None
                }

                yield {"type": "done"}

                return

            # No relevant figure: continue with Text RAG.

        # --------------------------------
        # 2. Table RAG
        # --------------------------------

        if route["type"] == "table":

            result = self.table_service.answer(
                route["document_id"]
            )

            if not result["success"]:

                yield {
                    "type": "token",
                    "content": result["message"]
                }

                yield {
                    "type": "sources",
                    "content": []
                }

                yield {
                    "type": "calculation",
                    "content": None
                }

                yield {"type": "done"}

                return

            tables = result["sources"]

            answer = "\n\n".join(
                item["answer"] for item in tables
            )

            sources = [
                {
                    "chunk_id": item["table_id"],
                    "page": item["page"],
                    "score": 1.0
                }
                for item in tables
            ]

            yield {
                "type": "token",
                "content": answer
            }

            yield {
                "type": "sources",
                "content": sources
            }

            yield {
                "type": "calculation",
                "content": None
            }

            yield {"type": "done"}

            return

        # --------------------------------
        # 3. Calculator
        # --------------------------------

        expression = self.detect_calculation(question)

        if expression:

            calculation = self.calculator.calculate(
                expression
            )

            if calculation["success"]:

                answer = (
                    f"The calculated result is "
                    f"{calculation['result']}.\n\n"
                    f"Calculation: {expression} = "
                    f"{calculation['result']}"
                )

                yield {
                    "type": "token",
                    "content": answer
                }

                yield {
                    "type": "sources",
                    "content": []
                }

                yield {
                    "type": "calculation",
                    "content": calculation
                }

                yield {"type": "done"}

                return

        # --------------------------------
        # 4. Text RAG
        # --------------------------------

        retrieved_chunks = self.retriever.retrieve(
            question
        )

        if not retrieved_chunks:

            yield {
                "type": "token",
                "content": (
                    "I could not find relevant information "
                    "in the provided PDF."
                )
            }

            yield {
                "type": "sources",
                "content": []
            }

            yield {
                "type": "calculation",
                "content": None
            }

            yield {"type": "done"}

            return

        # Build context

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
11. Never use malformed LaTeX.
12. Use proper subscripts, superscripts, fractions,
    summations, and Greek letters when needed.
13. Do not create equations unsupported by the PDF.
14. Explain the meaning of equations when relevant.

TEXT FORMATTING:

15. Keep normal explanations readable.
16. Put each bullet point on a separate line.
17. Never wrap normal explanatory text inside math delimiters.
18. Put standalone equations on separate lines.
19. Use proper spaces between all English words.

Return only the final answer.
"""

        # --------------------------------
        # 5. Stream Groq response
        # --------------------------------

        full_answer = []

        for token in self.llm.stream_response(prompt):

            full_answer.append(token)

            yield {
                "type": "token",
                "content": token
            }

        # --------------------------------
        # 6. Select most relevant source
        # --------------------------------

        best_chunk = max(
            retrieved_chunks,
            key=lambda chunk: chunk.get(
                "reranker_score",
                chunk.get("score", 0.0)
            )
        )

        sources = [
            {
                "chunk_id": best_chunk["chunk_id"],
                "page": best_chunk["page"],
                "score": best_chunk.get(
                    "reranker_score",
                    best_chunk.get("score", 0.0)
                )
            }
        ]

        yield {
            "type": "sources",
            "content": sources
        }

        yield {
            "type": "calculation",
            "content": None
        }

        yield {"type": "done"}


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


TEXT FORMATTING RULES:

1. Always put a proper space between every English word.
2. Never concatenate multiple words into a single word.
3. Write complete, grammatically correct sentences.
4. Use bullet points with a space after each bullet marker.
5. Never use italic Markdown formatting.
6. Use bold formatting only for headings when necessary.
7. Do not use unnecessary special characters or decorative symbols.
8. Keep explanations in normal readable text.
9. Do not mix Markdown formatting symbols with mathematical expressions.
10. Separate different explanations into individual bullet points.
11. Ensure punctuation and spacing are correct.
12. Before returning the answer, check that every sentence
    is readable and every word is properly separated.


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