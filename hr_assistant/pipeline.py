from hr_assistant import config
from hr_assistant.agent import create_hr_agent
from hr_assistant.document_loader import load_document
from hr_assistant.llm import get_llm
from hr_assistant.splitter import split_into_chunks
from hr_assistant.tools import create_search_tool
from hr_assistant.tracing import check_langsmith_tracing

from hr_assistant.vector_store import (
    build_vector_store,
    load_vector_store,
    vector_store_exists,
    get_retriever,
)

from hr_assistant.guardrails import check_input, check_output, REFUSAL_MESSAGE

from hr_assistant.logger import get_logger

logger = get_logger(__name__)


## DATA INGESTION

def build_vector_store_for_document(file_path: str = config.DATA_FILE_PATH):
    """ Load + split + embed the document OR reusing a saved index if we have one."""
    
    if vector_store_exists():
        print("Saved index found. Loading saved index (fast, no re-embedding)....")
        logger.info("Vector store already exits; reusing Vector Store")
        return load_vector_store()

    # print("No saved index found, building one from scratch...")
    # logger.info("No saved index found, building one from scratch...")

    logger.info("No Qdrant collection found, building one from scratch")

    documents = load_document(file_path)
    chunks = split_into_chunks(documents)

    print(f"Loaded '{file_path}' and split it into {len(chunks)} chunks.")
    logger.info("Loaded '%s' and split it into %d chunks.", file_path, len(chunks))

    vector_store = build_vector_store(chunks)
    
    # save_vector_store(vector_store)  # required for FAISS only

    print("Vector store built and saved to disk.")
    logger.info("Vector store built and saved to disk.")

    return vector_store



## DATA RETRIEVAL   
    
def build_hr_assistant(file_path: str = config.DATA_FILE_PATH):
    """ Build the full RAG agent, ready to answer questions. """
    
    config.check_api_keys()
    check_langsmith_tracing()  # checking for langsmith tracing

    logger.info("Setting up the full RAG agent (HR assistant)")

    vector_store = build_vector_store_for_document(file_path)
    retriever = get_retriever(vector_store)
    search_tool = create_search_tool(retriever)

    llm = get_llm()
    agent = create_hr_agent(llm, [search_tool])

    print("HR assistant is ready to take questions")
    logger.info("Setup complete. HR assistant is ready to take questions")

    return agent


def ask(agent, question: str) -> str:
    """ Ask the agent a question and return its final answer as plain text. """

    question = question.strip()
    if not question:
        raise ValueError("question must be a non-empty string")

    logger.info("Received user question: '%s'", question)

    # check for input safety
    input_is_safe, reason = check_input(question)
    if not input_is_safe:
        # return f"{REFUSAL_MESSAGE} {reason}"
        return REFUSAL_MESSAGE

    try:
        response = agent.invoke({
            "messages": [
                {
                    "role": "user", 
                    "content": question
                }
            ]
        })
    except Exception:
        logger.exception("Agent invocation failed for question: '%s'; returning fallback_response", question)
        fallback_response: str = "An Error occured! Please try again."
        return fallback_response
    
    answer = response["messages"][-1].content
    logger.info("Final answer generated for '%s'", question)

    # check for output safety
    output_is_safe, reason = check_output(answer)
    if not output_is_safe:
        # return f"{REFUSAL_MESSAGE} {reason}"
        return REFUSAL_MESSAGE
    
    return answer

