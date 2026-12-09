
import logging

from fastapi import FastAPI, HTTPException

from app.schemas.request import AskRequest, AskResponse
from app.services.qa_service import QAService


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NidusLab PDF Chatbot API",
    description="RAG-based PDF Question Answering API",
    version="1.0.0",
)

qa_service = QAService(top_k=5)


@app.get("/")
def home():
    return {
        "message": "NidusLab PDF Chatbot API is running"
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):

    try:
        result = qa_service.answer(request.question)

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "calculation": result.get("calculation"),
        }

    except Exception:
        logger.exception("Question processing failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        )
