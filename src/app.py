from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging


from api.router_client import router as rag_router

app = FastAPI(title="RAG API")

app.include_router(rag_router, prefix="/rag", tags=["RAG System"])

logger = logging.getLogger("uvicorn")

# --- Lifespan para inicializar recursos ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up RAG API...")
    # Aquí podrías inicializar conexiones o precargar datos si lo deseas
    yield
    logger.info("Shutting down RAG API...")

# --- Crear app FastAPI ---
app = FastAPI(
    title="RAG News API",
    description="API para consultar noticias usando RAG con Qdrant y Gemini embeddings.",
    version="0.1.0",
    lifespan=lifespan
)

# --- Root endpoint ---
@app.get("/")
async def read_root():
    return {"message": "Welcome to the RAG News API"}

# --- Incluir router ---
app.include_router(rag_router, prefix="/rag", tags=["RAG System"])
