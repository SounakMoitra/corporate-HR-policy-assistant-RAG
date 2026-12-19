from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from collections.abc import Sequence
from hr_assistant import config 
from hr_assistant.logger import get_logger

logger = get_logger(__name__)

def split_into_chunks(documents: Sequence[Document]) -> list[Document]:
    """ Split documents into small overlapping chunks. """

    if not documents:
        logger.warning("No documents provided to split_into_chunks; returning empty list")
        return []
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)
    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))

    return chunks

