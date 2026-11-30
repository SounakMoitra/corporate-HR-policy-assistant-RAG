import os
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model

def build_vector_store(chunks):
    """ Embed every chunk and build a searchable FAISS index in memory. """

    embeddings_model = get_embeddings_model()
    vector_store = FAISS.from_documents(chunks, embeddings_model)

    return vector_store


def save_vector_store(vector_store: FAISS, path: str = config.VECTOR_STORE_PATH) -> None:
    """ Save FAISS index to disk """

    vector_store.save_local(path) 


def load_vector_store(path: str = config.VECTOR_STORE_PATH):
    """ Load a previously saved FAISS index from disk. """
    embeddings_model = get_embeddings_model()

    return FAISS.load_local(path, embeddings_model, allow_dangerous_deserialization=True)


def vector_store_exists(path: str = config.VECTOR_STORE_PATH) -> bool:
    """ Check if a saved FAISS index already exists on disk """

    return os.path.exists(os.path.join(path, "index.faiss"))


def get_retriever(vector_store: FAISS, k: int = config.TOP_K_RESULTS) -> VectorStoreRetriever:
    """ Returns vector store as retriver with the top-k matches (matching chunks) """

    if not k:
        k = 3

    if k < 1:
        raise ValueError("k must be a positive integer")

    return vector_store.as_retriever(search_kwargs={"k": k})