from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from hr_assistant import config
from hr_assistant.logger import get_logger
from collections.abc import Sequence

logger = get_logger(__name__)

def create_hr_agent(llm: BaseChatModel, tools: Sequence[BaseTool]):
    """ Return a compiled LangChain agent configured with HR tools and prompt. """

    tool_list = list(tools)
    if not tool_list:
        logger.warning("Creating HR assistant agent with no tools")

    logger.info("Creating HR assistant agent with %d tool(s).....", len(tools))
    agent = create_agent(
        model=llm,
        tools=tool_list,
        system_prompt=config.SYSTEM_PROMPT,
        name="hr_assistant_agent",
    )

    logger.info("HR assistant agent with %d tool(s) created", len(tools))

    return agent