import sys
import os
from dotenv import load_dotenv
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # 👈 esto debe ir antes de los imports
load_dotenv()

import time
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from src.services.embeddings import embeddings_google_genai


# --- Load documents ---
data_path = 'data/optimized_chunks'

loader = DirectoryLoader(
    data_path,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()

for doc in documents:
    source_path = doc.metadata.get('source', '')
    file_name = os.path.basename(source_path)
    doc.metadata['source'] = os.path.splitext(file_name)[0]

collection_name = "news_index"
qdrant_url = "http://localhost:6333"

client = QdrantClient(url=qdrant_url)

if collection_name in [c.name for c in client.get_collections().collections]:
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
)

# --- Embedding & upload ---
to_load_documents = []
for idx, document in enumerate(documents):
    embeddings_content = embeddings_google_genai.models.embed_content(
        model="gemini-embedding-001",
        contents=document.page_content
    )

    vector = embeddings_content.embeddings[0].values

    to_load_documents.append(
        PointStruct(
            id=idx,
            vector=vector,
            payload={
                'content': document.page_content,
                'source': document.metadata['source']
            }
        )
    )

    time.sleep(1) 

client.upsert(
    collection_name=collection_name,
    wait=True,
    points=to_load_documents
)

print(f"✅ {len(documents)} documents indexed in '{collection_name}'")
