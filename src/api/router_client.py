from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from processes.process import get_answer
from services.embeddings import embeddings_google_genai
from services.vector_store import async_qdrant_client

router = APIRouter()

class RAGRequest(BaseModel):
    question: str

@router.post("/rag")
async def rag_endpoint(request: RAGRequest):
    """
    Endpoint para interactuar con el sistema RAG.
    """
    try:
        response = await get_answer(request.question)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search")
async def search(query: str):
    """
    Endpoint para buscar directamente en el vector store sin LLM.
    """
    try:
        # 1️⃣ Generar embeddings de la pregunta
        embeddings = await embeddings_google_genai.aio.models.embed_content(
            model="gemini-embedding-001",
            contents=query
        )

        # 2️⃣ Buscar en Qdrant
        found_docs = await async_qdrant_client.search(
            collection_name='news_index',
            query_vector=embeddings.embeddings[0].values,
            with_payload=True,
            limit=5
        )

        # 3️⃣ Devolver payload de los documentos encontrados
        return [doc.payload for doc in found_docs]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
