from langchain_community.embeddings import JinaEmbeddings
from hr_assistant import config

def get_embeddings_model():
    """ Reads JINA_API_KEY from the environment and returns the Jina embeddings model """

    return JinaEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)