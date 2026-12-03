"""The one place that knows which model provider is used.

Everything else gets a LangChain BaseChatModel, so a hosted model can be swapped in here
without touching anything else.
"""

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from drone_agent.config import LanguageModelConfig


def build_chat_model(settings: LanguageModelConfig) -> BaseChatModel:
    return ChatOllama(
        model=settings.name,
        base_url=settings.base_url,
        num_ctx=settings.context_tokens,
        num_predict=settings.max_output_tokens,
        temperature=settings.temperature,
        reasoning=False,
        keep_alive="10m",
        client_kwargs={"timeout": settings.timeout_seconds},
    )
