"""
chains.py
---------
Builds the ChatOpenAI model, the reusable LLMChain-style pipeline for
structured JSON output, and the streaming generator for the narrative
recommendation.
"""

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

from . import config
from .prompts import FINANCIAL_ANALYSIS_PROMPT, NARRATIVE_CHAT_TEMPLATE
from .utils import safe_parse_json


def build_llm(api_key: str, model: str = config.DEFAULT_MODEL,
              temperature: float = config.DEFAULT_TEMPERATURE) -> ChatOpenAI:
    """Creates a ChatOpenAI instance bound to the user-supplied key."""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )


def build_financial_analysis_chain(llm: ChatOpenAI):
    """
    Reusable LLMChain-equivalent pipeline (PromptTemplate | LLM | StrOutputParser)
    using the modern LCEL syntax that replaces the legacy LLMChain class,
    while preserving the exact same PromptTemplate -> LLM contract the
    assignment asks for.
    """
    return FINANCIAL_ANALYSIS_PROMPT | llm | StrOutputParser()


def run_financial_analysis(llm: ChatOpenAI, prompt_dict: dict) -> dict:
    """
    Runs the reusable chain and returns a safely-parsed dict matching the
    JSON schema. Never raises on malformed model output.
    """
    chain = build_financial_analysis_chain(llm)
    raw_output = chain.invoke(prompt_dict)
    return safe_parse_json(raw_output)


def stream_recommendations(llm: ChatOpenAI, inputs: dict):
    """
    Generator that yields text chunks live, for st.write_stream().
    Uses the ChatPromptTemplate (system + human) + llm.stream(), per the
    assignment's streaming requirement.
    """
    messages = NARRATIVE_CHAT_TEMPLATE.format_messages(**inputs)
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
