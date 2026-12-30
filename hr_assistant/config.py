import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")


# LangSmith Tracing
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")
LANGSMITH_URL = os.getenv("LANGSMITH_URL")


BASE_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_FILE_PATH = BASE_DIR / "data" / "hr_policy.txt"
VECTOR_STORE_PATH = BASE_DIR / "data" / "faiss_index"


LLM_MODEL_NAME = "openai/gpt-oss-20b"
EMBEDDING_MODEL_NAME = "jina-embeddings-v2-base-en"
GUARD_MODEL_NAME = "openai/gpt-oss-safeguard-20b"

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policy")


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 3

SYSTEM_PROMPT = """

    You are a friendly HR assistant. Always use the search_hr_policy tool to look up facts before 
    answering. If the answer isn't in the search results, say you don't know instead of guessing.

"""

def check_api_keys() -> None:
    """ Stop early with a clear message if a required API key is missing. """

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found. Please add it to .env file.")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not found. please add it to .env file.")
    if not JINA_API_KEY:
        raise ValueError("JINA_API_KEY not found. Please add it to .env file.")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found. Please add it to .env file.")

