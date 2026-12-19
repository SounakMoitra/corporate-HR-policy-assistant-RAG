from langchain_community.document_loaders import TextLoader
from hr_assistant import config
from hr_assistant.logger import get_logger
from langchain_core.documents import Document
from pathlib import Path

logger = get_logger(__name__)

def load_document(file_path: str | Path | None = config.DATA_FILE_PATH) -> list[Document]:
    """ Load a .txt file and return it as a list of LangChain Document objects. """

    if not file_path.is_file():
        raise FileNotFoundError(f"HR policy file/s not found: {file_path}")

    logger.info("Loading documents from %s", file_path)
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    logger.info("Loaded %d document(s) from %s", len(documents), file_path)

    return documents