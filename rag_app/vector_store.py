"""Create and access a persistent local Chroma vector database."""

import hashlib
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from rag_app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    OLLAMA_BASE_URL,
)

EMBEDDING_MODEL = "nomic-embed-text"


def get_embeddings():
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def _stable_chunk_id(doc: Document) -> str:
    identity = "|".join([
        str(doc.metadata.get("source", "unknown")),
        str(doc.metadata.get("page", "")),
        str(doc.metadata.get("start_index", "")),
        doc.page_content,
    ])
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def index_documents(chunks: List[Document]) -> int:
    if not chunks:
        return 0

    vector_store = get_vector_store()
    ids = [_stable_chunk_id(chunk) for chunk in chunks]

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    return len(chunks)


def retrieve_with_scores(question: str, top_k: int = 4):
    vector_store = get_vector_store()
    return vector_store.similarity_search_with_score(question, k=top_k)


def collection_count() -> int:
    try:
        return get_vector_store()._collection.count()
    except Exception:
        return 0