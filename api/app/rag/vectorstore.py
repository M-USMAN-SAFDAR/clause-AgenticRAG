from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from app.core.config import Settings, get_embeddings, get_qdrant_client


def public_index_alias(settings: Settings) -> str:
    return f"{settings.collection_name}-public"


def build_vector_store(
    client: QdrantClient, collection_name: str, embeddings: Embeddings
) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )


def get_vector_store(settings: Settings) -> QdrantVectorStore:
    client = get_qdrant_client(settings)
    try:
        alias = public_index_alias(settings)
        if not client.collection_exists(alias):
            raise RuntimeError(
                f"Public handbook index {alias} not found. "
                "Run python -m app.services.ingestion first."
            )
        return build_vector_store(client, alias, get_embeddings(settings))
    except Exception:
        client.close()
        raise
