import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.vectorstores import VectorStoreRetriever
from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger
from collections.abc import Sequence
from typing import Iterator
from langchain_core.documents import Document
from contextlib import contextmanager

logger = get_logger(__name__)


def build_vector_store(chunks: Sequence[Document]) -> QdrantVectorStore:
    """ Embed every chunk and upload it into a Qdrant Cloud collection. """

    chunk_list = list(chunks)
    if not chunk_list:
        raise ValueError("Cannot build Qdrant vector store from an empty chunks list")

    logger.info(
        "Embedding %d chunk(s) and uploading to Qdrant collection '%s'...",
        len(chunk_list),
        config.QDRANT_COLLECTION_NAME,
    )

    embeddings_model = get_embeddings_model()
    vector_store = QdrantVectorStore.from_documents(
        chunk_list,
        embedding=embeddings_model,
        url=config.QDRANT_URL,
        collection_name=config.QDRANT_COLLECTION_NAME,
    )

    logger.info("Uploaded to Qdrant collection '%s'", config.QDRANT_COLLECTION_NAME)
    
    return vector_store


# def build_vector_store(chunks):
#     """ Embed every chunk and build a searchable FAISS index in memory. """

#     logger.info("Embedding %d chunk(s) and building FAISS index....")
#     embeddings_model = get_embeddings_model()
#     vector_store = FAISS.from_documents(chunks, embeddings_model)
#     logger.info("FAISS index build in memory")

#     return vector_store


# def save_vector_store(vector_store: FAISS, path: str | Path = config.VECTOR_STORE_PATH) -> None:
#     """ Save FAISS index to disk """

#     logger.info("Saving FAISS index to %s .....", path)
#     vector_store.save_local(path)
#     logger.info("Saved FAISS index to %s", path)



def load_vector_store(collection_name: str | None = None) -> QdrantVectorStore:
    """ Connect to a Qdrant collection that was already built before. """
    
    target_collection = collection_name or config.QDRANT_COLLECTION_NAME
    
    logger.info("Connecting to existing Qdrant collection '%s'", target_collection)
    
    embeddings_model = get_embeddings_model()
    
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings_model,
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY,
        collection_name=target_collection,
    )

# def load_vector_store(path: str | Path = config.VECTOR_STORE_PATH) -> FAISS:
#     """ Load a previously saved FAISS index from disk. """

#     logger.info("Loading FAISS index from %s .....", path)
#     logger.info("Getting embeddings model....")
#     embeddings_model = get_embeddings_model()
#     logger.info("Got the embeddings model: %s", type(embeddings_model).__name__)

#     vector_store = FAISS.load_local(path, embeddings_model, allow_dangerous_deserialization=True)
#     logger.info("FAISS index loaded from %s", path)

#     return vector_store


@contextmanager  # turns a generator function into a context manager.
def _qdrant_client() -> Iterator[QdrantClient]:
    client = QdrantClient(url=config.QDRANT_URL)  # setup
    
    try:
        yield client
    finally:
        client.close()  # cleanup


def vector_store_exists() -> bool:
    """ Check if the Qdrant Cloud collection already exists. """
    
    with _qdrant_client() as client:
        return client.collection_exists(config.QDRANT_COLLECTION_NAME)

# def vector_store_exists(path: str | Path = config.VECTOR_STORE_PATH) -> bool:
#     """ Check if a saved FAISS index already exists on disk """

#     return os.path.exists(os.path.join(path, "index.faiss"))


def get_retriever(vector_store: FAISS | QdrantVectorStore, k: int = config.TOP_K_RESULTS) -> VectorStoreRetriever:
    """ Returns vector store as retriver with the top-k matches (matching chunks) """

    if not k:
        k = 3

    if k < 1:
        raise ValueError("k must be a positive integer")

    logger.info("Creating retriver with top_k=%d", k)
    return vector_store.as_retriever(search_kwargs={"k": k})