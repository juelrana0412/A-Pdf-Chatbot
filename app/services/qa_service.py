
import re

from app.retrieval.retriever import Retriever
from app.services.llm_service import LLMService
from app.services.calculator import Calculator


class QAService:

    def __init__(self, top_k=5):
        self.retriever = Retriever(top_k=top_k)
        self.llm = LLMService()
        self.calculator = Calculator()

    def detect_calculation(self, question):
        """
        Detect basic arithmetic expressions in a question.
        """

        match = re.search(
            r"(?<!\w)(?:\d+(?:\.\d+)?|sqrt\(\d+(?:\.\d+)?\))"
            r"(?:\s*[\+\-\*/%]\s*"
            r"(?:\d+(?:\.\d+)?|sqrt\(\d+(?:\.\d+)?\)))*"
            r"(?:\s*\*\*\s*\d+)?",
            question,
        )

        if match:
            return match.group().strip()

        return None

    def answer(self, question):

        # Step 1: Check whether the question contains arithmetic.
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
                    "calculation": calculation,
                    "sources": [],
                }

        # Step 2: Retrieve relevant document chunks.
        retrieved_chunks = self.retriever.retrieve(question)

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find relevant information "
                    "in the document."
                ),
                "sources": [],
            }

        # Step 3: Build context.
        context_parts = []

        for chunk in retrieved_chunks:
            context_parts.append(
                f"[Page {chunk['page']}]\n{chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        # Step 4: Build RAG prompt.
        prompt = f"""
You are a helpful AI assistant for a PDF-based question-answering system.

Answer the user's question using ONLY the provided context.

Instructions:
- Give accurate and clear answers.
- Do not invent information.
- If the answer is not available in the context, say so.
- Use simple language.
- Include relevant formulas when available.
- Mention page numbers when appropriate.

Context:
{context}

Question:
{question}

Answer:
"""

        # Step 5: Generate answer using Groq LLM.
        generated_answer = self.llm.generate_response(prompt)

        # Step 6: Return answer and source references.
        return {
            "question": question,
            "answer": generated_answer,
            "calculation": None,
            "sources": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "score": chunk["score"],
                }
                for chunk in retrieved_chunks
            ],
        }


if __name__ == "__main__":

    qa = QAService(top_k=5)

    questions = [
        "What is 25 * 4?",
        "What is machine learning?",
    ]

    for question in questions:

        result = qa.answer(question)

        print("\n" + "=" * 60)
        print("Question:")
        print(result["question"])

        print("\nAnswer:")
        print(result["answer"])

        if result.get("calculation"):
            print("\nCalculation:")
            print(result["calculation"])

        if result["sources"]:
            print("\nSources:")

            for source in result["sources"]:
                print(
                    f"Page: {source['page']} | "
                    f"Similarity: {source['score']:.4f}"
                )
