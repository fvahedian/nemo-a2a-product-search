# product_search_agent/src/product_search_agent/product_search_agent.py
import logging
import json
import os

from pydantic import Field
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig

from product_search_agent.tools.intent_tool import IntentToolConfig, classify_intent
from product_search_agent.tools.search_tool import SearchToolConfig, search_products, build_index
from product_search_agent.tools.memory_tool import MemoryToolConfig, memory_read, memory_write, MemoryStore
from datasets import load_dataset
import pandas as pd

logger = logging.getLogger(__name__)


# ── Load product index once at module level ───────────────────────────────────
def _load_index():
    try:
        dataset = load_dataset("tasksource/esci", split="test[:500]")
        df = pd.DataFrame(dataset)[
            ["query", "product_id", "product_title", "product_text", "esci_label"]
        ].dropna(subset=["product_text"])
        return build_index(df)
    except Exception as e:
        logger.warning(f"Could not load ESCI dataset: {e}")
        return {}


PRODUCT_INDEX = _load_index()


# ── Tool 1: Intent Classification ─────────────────────────────────────────────
class IntentClassifierConfig(FunctionBaseConfig, name="intent_classifier"):
    """Classifies product search query intent: PRODUCT, ACCESSORY, NAVIGATIONAL, INFORMATIONAL."""
    model_name: str = Field(
        default="meta/llama-3.1-70b-instruct",
        description="NIM model to use for intent classification."
    )
    temperature: float = Field(
        default=0.0,
        description="LLM temperature."
    )


@register_function(
    config_type=IntentClassifierConfig,
    framework_wrappers=[LLMFrameworkEnum.LANGCHAIN]
)
async def intent_classifier_function(
    config: IntentClassifierConfig,
    builder: Builder
):
    """Registers intent_classifier as a NeMo tool."""

    async def _classify_intent(query: str) -> str:
        """
        Classifies a product search query into one of four intent types:
        PRODUCT, ACCESSORY, NAVIGATIONAL, or INFORMATIONAL.

        Args:
            query: the raw product search query string

        Returns:
            JSON string with query and intent label
        """
        tool_config = IntentToolConfig(
            model_name=config.model_name,
            temperature=config.temperature
        )
        result = classify_intent(query, tool_config)
        return json.dumps(result)

    yield FunctionInfo.from_fn(
        _classify_intent,
        description=_classify_intent.__doc__
    )


# ── Tool 2: Product Search ────────────────────────────────────────────────────
class ProductSearchConfig(FunctionBaseConfig, name="product_search"):
    """Retrieves and reranks products for a query using LLM-based ranking with agentic retry."""
    model_name: str = Field(
        default="meta/llama-3.1-70b-instruct",
        description="NIM model to use for reranking."
    )
    max_retries: int = Field(
        default=2,
        description="Max query reformulation retries on low confidence."
    )
    min_confidence: float = Field(
        default=0.5,
        description="Confidence threshold below which retry is triggered."
    )


@register_function(
    config_type=ProductSearchConfig,
    framework_wrappers=[LLMFrameworkEnum.LANGCHAIN]
)
async def product_search_function(
    config: ProductSearchConfig,
    builder: Builder
):
    """Registers product_search as a NeMo tool."""

    async def _search_products(query: str, intent: str, memory_context: str = "") -> str:
        """
        Retrieves and reranks candidate products for a search query.
        Uses LLM-based reranking with agentic retry on low confidence results.
        Reformulates the query if initial results are weak.

        Args:
            query: the product search query
            intent: classified intent (PRODUCT, ACCESSORY, NAVIGATIONAL, INFORMATIONAL)
            memory_context: optional string of past user interactions for context

        Returns:
            JSON string with ranked results, confidence score, and retry count
        """
        tool_config = SearchToolConfig(
            model_name=config.model_name,
            max_retries=config.max_retries,
            min_confidence=config.min_confidence
        )
        result = search_products(
            query=query,
            intent=intent,
            index=PRODUCT_INDEX,
            config=tool_config
        )
        return json.dumps(result)

    yield FunctionInfo.from_fn(
        _search_products,
        description=_search_products.__doc__
    )


# ── Tool 3: Memory Read ───────────────────────────────────────────────────────
class MemoryReadConfig(FunctionBaseConfig, name="memory_read_tool"):
    """Reads past interactions for a user from persistent session memory."""
    max_history: int = Field(
        default=5,
        description="Maximum number of past interactions to retrieve."
    )


@register_function(
    config_type=MemoryReadConfig,
    framework_wrappers=[LLMFrameworkEnum.LANGCHAIN]
)
async def memory_read_function(
    config: MemoryReadConfig,
    builder: Builder
):
    """Registers memory_read_tool as a NeMo tool."""

    async def _memory_read(user_id: str) -> str:
        """
        Reads the past search interactions for a specific user.
        Returns formatted context string of previous queries, intents, and results.
        Call this at the start of each request to personalize search.

        Args:
            user_id: unique identifier for the user

        Returns:
            formatted string of past interactions for use as context
        """
        mem_config = MemoryToolConfig(max_history=config.max_history)
        result = memory_read(user_id, mem_config)
        return result["context_string"]

    yield FunctionInfo.from_fn(
        _memory_read,
        description=_memory_read.__doc__
    )


# ── Tool 4: Memory Write ──────────────────────────────────────────────────────
class MemoryWriteConfig(FunctionBaseConfig, name="memory_write_tool"):
    """Writes a search interaction to persistent per-user session memory."""


@register_function(
    config_type=MemoryWriteConfig,
    framework_wrappers=[LLMFrameworkEnum.LANGCHAIN]
)
async def memory_write_function(
    config: MemoryWriteConfig,
    builder: Builder
):
    """Registers memory_write_tool as a NeMo tool."""

    async def _memory_write(
        user_id: str,
        query: str,
        intent: str,
        top_result: str,
        confidence: float
    ) -> str:
        """
        Saves a search interaction to the user's persistent memory.
        Call this at the end of each request after search is complete.

        Args:
            user_id: unique identifier for the user
            query: the search query that was processed
            intent: the classified intent label
            top_result: title of the top ranked product
            confidence: confidence score of the search results (0.0-1.0)

        Returns:
            confirmation string
        """
        mem_config = MemoryToolConfig()
        result = memory_write(
            query=query,
            intent=intent,
            top_result=top_result,
            confidence=confidence,
            user_id=user_id,
            config=mem_config
        )
        return json.dumps(result)

    yield FunctionInfo.from_fn(
        _memory_write,
        description=_memory_write.__doc__
    )