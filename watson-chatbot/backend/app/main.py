"""
Step 6 (backend half): FastAPI API layer that fronts the RAG pipeline.

Run locally:
    uvicorn app.main:app --reload --port 8000
"""
import logging
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import settings
from app import memory
from app.rag_pipeline import answer_question
from app.ingest import run_ingestion

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("watson_chatbot.main")

app = FastAPI(title=settings.APP_TITLE, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's question")
    session_id: str | None = Field(None, description="Client-supplied session id for memory")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int
    session_id: str


class IngestRequest(BaseModel):
    source_dir: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.APP_TITLE}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    try:
        result = answer_question(req.message, session_id=session_id)
    except Exception as exc:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail=str(exc))
    return ChatResponse(session_id=session_id, **result)


@app.post("/chat/reset")
def reset_session(session_id: str):
    memory.clear_history(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/chat/history")
def get_history(session_id: str):
    return {"session_id": session_id, "history": memory.get_history(session_id)}


@app.post("/ingest")
def ingest(req: IngestRequest):
    """Trigger (re)ingestion of the knowledge base into the vector store."""
    source_dir = req.source_dir or settings.KNOWLEDGE_BASE_DIR
    try:
        n_docs, n_chunks = run_ingestion(source_dir)
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(exc))
    return {"status": "ok", "documents": n_docs, "chunks": n_chunks, "source_dir": source_dir}
