from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from hr_assistant import config

def create_hr_agent(llm: BaseChatModel, tools: BaseTool):
    """ Return a compiled LangChain agent configured with HR tools and prompt. """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=config.SYSTEM_PROMPT,
        name="hr_assistant_agent",
    )

    return agent