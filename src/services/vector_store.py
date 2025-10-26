from qdrant_client import QdrantClient, AsyncQdrantClient

## QDRANT CLIENT
qdrant_client = QdrantClient(host="localhost", port=6333)
async_qdrant_client = AsyncQdrantClient(host="localhost", port=6333)