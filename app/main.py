
import json
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.request import AskRequest, AskResponse
from app.services.qa_service import QAService

from app.database.db import init_db

from app.database.chat_history import (
    create_conversation,
    get_conversations,
    get_conversation,
    get_messages,
    delete_conversation,
    add_message,
)


# ---------------- LOGGING ----------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------- FASTAPI APPLICATION ----------------

app = FastAPI(
    title="NidusLab PDF Chatbot API",
    description="RAG-based PDF Question Answering API with Chat History and Streaming",
    version="1.2.0",
)

qa_service = QAService(top_k=5)


# ---------------- DATABASE INITIALIZATION ----------------

@app.on_event("startup")
def startup():
    init_db()
    logger.info("SQLite database initialized successfully.")


# ---------------- HOME ----------------

@app.get("/")
def home():
    return {
        "message": "NidusLab PDF Chatbot API is running"
    }


# ---------------- CREATE CONVERSATION ----------------

@app.post("/conversations")
def new_conversation():
    try:
        conversation_id = create_conversation()

        return {
            "conversation_id": conversation_id,
            "message": "New conversation created successfully"
        }

    except Exception:
        logger.exception("Conversation creation failed")
        raise HTTPException(
            status_code=500,
            detail="Could not create conversation."
        )


# ---------------- LIST CONVERSATIONS ----------------

@app.get("/conversations")
def list_conversations():
    try:
        conversations = get_conversations()

        return {
            "conversations": conversations
        }

    except Exception:
        logger.exception("Could not retrieve conversations")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve conversations."
        )


# ---------------- GET CONVERSATION DETAILS ----------------

@app.get("/conversations/{conversation_id}")
def conversation_details(conversation_id: int):
    try:
        conversation = get_conversation(conversation_id)

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        messages = get_messages(conversation_id)

        return {
            "conversation_id": conversation_id,
            "title": conversation["title"],
            "created_at": conversation["created_at"],
            "updated_at": conversation["updated_at"],
            "messages": messages
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Could not retrieve conversation")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve conversation."
        )


# ---------------- DELETE CONVERSATION ----------------

@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: int):
    try:
        deleted = delete_conversation(conversation_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        return {
            "message": "Conversation deleted successfully"
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Conversation deletion failed")
        raise HTTPException(
            status_code=500,
            detail="Could not delete conversation."
        )


# ---------------- ASK QUESTION ----------------

@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    try:
        conversation_id = request.conversation_id

        if conversation_id is None:
            conversation_id = create_conversation()

        else:
            conversation = get_conversation(conversation_id)

            if not conversation:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found."
                )

        result = qa_service.answer(request.question)

        add_message(
            conversation_id=conversation_id,
            role="user",
            content=request.question
        )

        add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=result["answer"],
            sources=result.get("sources", []),
            calculation=result.get("calculation")
        )

        return {
            "question": result["question"],
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "calculation": result.get("calculation"),
            "conversation_id": conversation_id,
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Question processing failed")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question."
        )


# ---------------- STREAMING ASK QUESTION ----------------

@app.post("/ask/stream")
def ask_question_stream(request: AskRequest):

    # 1. Get or create conversation

    conversation_id = request.conversation_id

    if conversation_id is None:
        conversation_id = create_conversation()

    else:
        conversation = get_conversation(conversation_id)

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

    # 2. Save user question before streaming

    try:
        add_message(
            conversation_id=conversation_id,
            role="user",
            content=request.question
        )

    except Exception:
        logger.exception("Could not save user question")
        raise HTTPException(
            status_code=500,
            detail="Could not save user question."
        )

    # 3. Stream response using Server-Sent Events

    def generate():

        full_answer = ""
        sources = []
        calculation = None

        # Send conversation ID first

        yield f"data: {json.dumps({
            'type': 'conversation',
            'content': conversation_id
        })}\n\n"

        try:

            for event in qa_service.stream_answer(request.question):

                event_type = event.get("type")
                content = event.get("content")

                if event_type == "token":
                    full_answer += content or ""

                elif event_type == "sources":
                    sources = content or []

                elif event_type == "calculation":
                    calculation = content

                # Forward event to client

                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

            # 4. Save completed assistant response

            if full_answer:
                add_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=full_answer,
                    sources=sources,
                    calculation=calculation
                )

        except Exception:

            logger.exception("Streaming response failed")

            yield f"data: {json.dumps({
                'type': 'error',
                'content': 'An error occurred while generating the response.'
            })}\n\n"

        finally:

            yield f"data: {json.dumps({
                'type': 'stream_end',
                'conversation_id': conversation_id
            })}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
