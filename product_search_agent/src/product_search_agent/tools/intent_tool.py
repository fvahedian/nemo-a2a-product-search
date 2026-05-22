# tools/intent_tool.py
from pydantic import BaseModel
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

# ── NeMo tool config (Pydantic model) ──────────────────────────────────────
class IntentToolConfig(BaseModel):
    """Configuration for the Intent Classification Tool."""
    model_name: str = "meta/llama-3.1-70b-instruct"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    temperature: float = 0.0
    max_tokens: int = 10
    valid_intents: list[str] = [
        "PRODUCT",
        "ACCESSORY",
        "NAVIGATIONAL",
        "INFORMATIONAL"
    ]
    default_intent: str = "PRODUCT"


# ── Tool function ───────────────────────────────────────────────────────────
def classify_intent(query: str, config: IntentToolConfig) -> dict:
    """
    Classifies a product search query into one of 4 intent types.

    This is a NeMo-registered tool — the orchestrator agent calls this
    as a tool, it does not get called directly in hardcoded sequence.

    Args:
        query: the raw search query string
        config: IntentToolConfig with model and inference settings

    Returns:
        dict with query and classified intent label
    """
    client = OpenAI(
        base_url=config.base_url,
        api_key=os.getenv("NVIDIA_API_KEY")
    )

    prompt = f"""Classify this product search query into exactly one of these intent types:
{", ".join(config.valid_intents)}

Definitions:
- PRODUCT: user wants to find or buy a specific product
- ACCESSORY: user wants an add-on, part, or accessory for something they own
- NAVIGATIONAL: user is browsing a category without a specific product in mind
- INFORMATIONAL: user wants to learn how to do something or understand a topic

Query: "{query}"

Respond with only the intent label, nothing else."""

    response = client.chat.completions.create(
        model=config.model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.temperature,
        max_tokens=config.max_tokens
    )

    intent = response.choices[0].message.content.strip().upper()

    if intent not in config.valid_intents:
        intent = config.default_intent

    return {
        "query": query,
        "intent": intent
    }


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config = IntentToolConfig()
    test_queries = [
        "bathroom fan with light",
        "replacement blade for my ceiling fan",
        "how to install exhaust fan",
        "power tools"
    ]
    for q in test_queries:
        result = classify_intent(q, config)
        print(f"[{result['intent']}] {q}")