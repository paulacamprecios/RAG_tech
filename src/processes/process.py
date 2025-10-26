from services.llms import llm_google_genai
from services.embeddings import embeddings_google_genai
from services.vector_store import async_qdrant_client
from qdrant_client import models
from google.genai.types import Part, UserContent, ModelContent
from typing import List, Literal
from pydantic import BaseModel, Field


# --- Obtener sources disponibles desde Qdrant ---
async def get_possible_sources(collection_name='news_index') -> List[str]:
    points = await async_qdrant_client.scroll(
        collection_name=collection_name,
        with_payload=True,
        limit=10000
    )
    sources = list({p.payload['source'] for p in points.points})
    return sources + ["none"]


# --- Generar prompts ---
def selection_prompt(possible_sources: List[str], question: str):
    content_sources = "\n".join(possible_sources)
    return f"""
Eres un sistema experto encargado de seleccionar la mejor fuente de conocimiento para responder una pregunta.
Estas son las fuentes disponibles:

{content_sources}

Si la pregunta no tiene nada que ver con el contenido, responde 'none'.

Pregunta:
{question}
"""


def get_rag_prompt(context: str, question: str):
    return [
        ModelContent(parts=Part(
            text=f"Eres un asistente experto que responde preguntas basándose en el contexto proporcionado.\nContexto:\n{context}"
        )),
        UserContent(parts=Part(
            text=f"Pregunta: {question}"
        ))
    ]


# --- Source model dinámico ---
def create_source_model(possible_sources: List[str]): 
    categories_description = "\n".join([f"- {s}" for s in possible_sources]) 
    return type( 
        "SourceModel", (BaseModel,), 
        { "__annotations__": {"selection": 
                              Literal[tuple(possible_sources)], "reason": str}, 
                              "__fields__": { 
                                  "selection": Field(..., description=f"Fuente seleccionada o 'none'. Opciones:\n{categories_description}"), 
                                             "reason": Field(..., description="Razones de la selección") 
                                             } 
                                             } 
                                             )


# --- Función principal ---
async def get_answer(query: str, collection_name='news_index'):
    # 1️⃣ Obtener sources
    possible_sources = await get_possible_sources(collection_name)
    SourceModel = create_source_model(possible_sources)

    # 2️⃣ Preguntar al LLM cuál fuente usar
    selection = await llm_google_genai.aio.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=selection_prompt(possible_sources, query),
        config={
            "response_mime_type": "application/json",
            "response_schema": SourceModel,
        }
    )
    selection = selection.parsed

    # 3️⃣ Generar embeddings de la pregunta
    embeddings = await embeddings_google_genai.aio.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    )

    # 4️⃣ Recuperar chunks desde Qdrant
    filter_conditions = [
        models.FieldCondition(
            key="source",
            match=models.MatchValue(value=selection.selection),
        )
    ] if selection.selection != 'none' else []

    found_docs = await async_qdrant_client.query_points(
        collection_name=collection_name,
        query=embeddings.embeddings[0].values,
        with_payload=True,
        limit=5,
        query_filter=models.Filter(must=filter_conditions)
    )

    context = '\n'.join([doc.payload['content'] for doc in found_docs.points])

    # 5️⃣ Prompt RAG y respuesta final
    rag_prompt = get_rag_prompt(context, query)
    answer = await llm_google_genai.aio.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=rag_prompt
    )

    return {
        'answer': answer.text,
        'selection': selection.selection,
        'reason': selection.reason,
        'context': [doc.payload for doc in found_docs.points]
    }
