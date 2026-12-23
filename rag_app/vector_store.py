
"""Create and access Chroma vector databases for local and cloud RAG."""

import os
import hashlib
from pathlib import Path
from typing import List

import streamlit as st

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    OLLAMA_BASE_URL,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_setting(name, default=None):
    """Read a setting from environment variables or Streamlit secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


APP_MODE = str(get_setting("APP_MODE", "local")).lower()


# ============================================================
# 2. EMBEDDING MODEL SELECTION
# ============================================================

def get_embeddings():
    """Select the embedding model based on application mode."""

    if APP_MODE == "cloud":

        api_key = get_setting("GOOGLE_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is missing. "
                "Add it to Streamlit Cloud secrets."
            )

        return GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=api_key,
        )

    return OllamaEmbeddings(
        model=OLLAMA_EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


# ============================================================
# 3. VECTOR DATABASE
# ============================================================

def get_vector_store() -> Chroma:
    """Create or access the correct Chroma database."""

    if APP_MODE == "cloud":

        cloud_dir = Path(CHROMA_DIR) / "gemini_cloud"
        cloud_dir.mkdir(parents=True, exist_ok=True)

        return Chroma(
            collection_name=f"{COLLECTION_NAME}_gemini",
            embedding_function=get_embeddings(),
            persist_directory=str(cloud_dir),
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


# ============================================================
# 4. STABLE DOCUMENT IDENTIFICATION
# ============================================================

def _stable_chunk_id(doc: Document) -> str:
    """Generate a consistent ID for each document chunk."""

    identity = "|".join([
        str(doc.metadata.get("source", "unknown")),
        str(doc.metadata.get("page", "")),
        str(doc.metadata.get("start_index", "")),
        doc.page_content,
    ])

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


# ============================================================
# 5. DOCUMENT INDEXING
# ============================================================

def index_documents(chunks: List[Document]) -> int:
    """Add document chunks to the vector database."""

    if not chunks:
        return 0

    vector_store = get_vector_store()

    ids = [
        _stable_chunk_id(chunk)
        for chunk in chunks
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    return len(chunks)


# ============================================================
# 6. DOCUMENT RETRIEVAL
# ============================================================

def retrieve_with_scores(question: str, top_k: int = 4):
    """Retrieve relevant document chunks with similarity scores."""

    vector_store = get_vector_store()

    return vector_store.similarity_search_with_score(
        question,
        k=top_k,
    )


# ============================================================
# 7. COLLECTION COUNT
# ============================================================

def collection_count() -> int:
    """Return the number of indexed document chunks."""

    try:
        return get_vector_store()._collection.count()

    except Exception as error:
        print(f"[VECTOR STORE] Collection count error: {error}")
        return 0
