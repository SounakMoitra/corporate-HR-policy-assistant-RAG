from langchain_community.embeddings import JinaEmbeddings
from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

def get_embeddings_model():
    """ Reads JINA_API_KEY from the environment and returns the Jina embeddings model """

    logger.info("Initializing embeddings model '%s'", config.EMBEDDING_MODEL_NAME)
    
    return JinaEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)