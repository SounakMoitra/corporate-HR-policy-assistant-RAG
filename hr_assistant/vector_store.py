import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

def build_vector_store(chunks):
    """ Embed every chunk and build a searchable FAISS index in memory. """

    logger.info("Embedding %d chunk(s) and building FAISS index....")
    embeddings_model = get_embeddings_model()
    vector_store = FAISS.from_documents(chunks, embeddings_model)
    logger.info("FAISS index build in memory")

    return vector_store


def save_vector_store(vector_store: FAISS, path: str | Path = config.VECTOR_STORE_PATH) -> None:
    """ Save FAISS index to disk """

    logger.info("Saving FAISS index to %s .....", path)
    vector_store.save_local(path)
    logger.info("Saved FAISS index to %s", path)


def load_vector_store(path: str | Path = config.VECTOR_STORE_PATH) -> FAISS:
    """ Load a previously saved FAISS index from disk. """

    logger.info("Loading FAISS index from %s .....", path)
    logger.info("Getting embeddings model....")
    embeddings_model = get_embeddings_model()
    logger.info("Got the embeddings model: %s", type(embeddings_model).__name__)

    vector_store = FAISS.load_local(path, embeddings_model, allow_dangerous_deserialization=True)
    logger.info("FAISS index loaded from %s", path)

    return vector_store


def vector_store_exists(path: str | Path = config.VECTOR_STORE_PATH) -> bool:
    """ Check if a saved FAISS index already exists on disk """

    return os.path.exists(os.path.join(path, "index.faiss"))


def get_retriever(vector_store: FAISS, k: int = config.TOP_K_RESULTS) -> VectorStoreRetriever:
    """ Returns vector store as retriver with the top-k matches (matching chunks) """

    if not k:
        k = 3

    if k < 1:
        raise ValueError("k must be a positive integer")

    logger.info("Creating retriver with top_k=%d", k)
    return vector_store.as_retriever(search_kwargs={"k": k})