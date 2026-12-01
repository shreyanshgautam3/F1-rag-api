import logging
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from app.schemas import QuestionRequest, AnswerResponse
from app import rag

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        rag.qdrant_client.get_collection(rag.collection_name)
    except Exception as e:
        raise RuntimeError(f"Qdrant collection '{rag.collection_name}' not reachable: {e}")
    yield


app = FastAPI(
    title="F1 Regulations & History Q&A",
    description="RAG service answering Formula 1 regulation and history questions with cited sources.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    try:
        rag.qdrant_client.get_collection(rag.collection_name)
        return {"status": "ok"}
    except Exception:
        logger.exception("health check failed")
        raise HTTPException(status_code=503, detail="Qdrant unreachable")


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    try:
        return rag.answer_question(request.question, top_k=request.top_k)
    except Exception:
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail="Internal error")

STATIC_DIR = Path(__file__).parent / "static"

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(STATIC_DIR / "index.html")