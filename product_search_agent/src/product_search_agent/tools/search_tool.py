# tools/search_tool.py
from pydantic import BaseModel
from openai import OpenAI
import os
import json
from dotenv import load_dotenv

load_dotenv()


# ── Config ──────────────────────────────────────────────────────────────────
class SearchToolConfig(BaseModel):
    """Configuration for the Product Search and Reranking Tool."""
    model_name: str = "meta/llama-3.1-70b-instruct"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    temperature: float = 0.0
    max_tokens: int = 100
    max_retries: int = 2          # agentic retry if results are weak
    min_confidence: float = 0.5   # threshold to trigger retry
    product_text_limit: int = 300 # truncate product text to save tokens


# ── Product index (loaded once at import) ───────────────────────────────────
def build_index(df) -> dict:
    """Build query → candidate products lookup from ESCI dataframe."""
    from collections import defaultdict
    index = defaultdict(list)
    for _, row in df.iterrows():
        index[row["query"]].append({
            "product_id": row["product_id"],
            "product_title": row["product_title"],
            "product_text": str(row["product_text"])[:300],
            "esci_label": row["esci_label"]
        })
    return dict(index)


# ── Core tool function ───────────────────────────────────────────────────────
def search_products(
    query: str,
    intent: str,
    index: dict,
    config: SearchToolConfig
) -> dict:
    """
    Retrieves and reranks candidate products for a query.

    Agentic behavior: if top result confidence is low, reformulates
    the query and retries — up to config.max_retries times.

    Args:
        query: search query (may be reformulated on retry)
        intent: classified intent from IntentTool
        index: prebuilt query->products lookup
        config: SearchToolConfig

    Returns:
        dict with ranked results, confidence score, and retry count
    """
    client = OpenAI(
        base_url=config.base_url,
        api_key=os.getenv("NVIDIA_API_KEY")
    )

    current_query = query
    retry_count = 0
    final_results = []
    confidence = 0.0

    while retry_count <= config.max_retries:

        # ── Retrieve candidates ──────────────────────────────────────────
        candidates = index.get(current_query, [])

        if not candidates:
            # Query not in index — ask LLM to reformulate
            if retry_count < config.max_retries:
                current_query = _reformulate_query(
                    client, query, current_query, intent, config
                )
                retry_count += 1
                continue
            else:
                break

        # ── Rerank candidates ────────────────────────────────────────────
        candidates_text = ""
        for i, p in enumerate(candidates):
            candidates_text += f"\n[{i}] {p['product_title']}\n{p['product_text']}\n"

        prompt = f"""You are a product search engine. Rank these products by relevance.

Query: "{current_query}"
Intent: {intent}

Products:
{candidates_text}

Return a JSON object with:
- "ranked_indices": list of product indices, most relevant first
- "confidence": float 0.0-1.0 reflecting how well results match the query

Example: {{"ranked_indices": [0, 2, 1], "confidence": 0.85}}
Respond with only the JSON object, nothing else."""

        response = client.chat.completions.create(
            model=config.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            max_tokens=config.max_tokens
        )

        # ── Parse response ───────────────────────────────────────────────
        try:
            parsed = json.loads(response.choices[0].message.content.strip())
            ranked_indices = parsed.get("ranked_indices", list(range(len(candidates))))
            confidence = float(parsed.get("confidence", 0.5))
        except Exception:
            ranked_indices = list(range(len(candidates)))
            confidence = 0.5

        # ── Build results ────────────────────────────────────────────────
        final_results = []
        for idx in ranked_indices:
            if idx < len(candidates):
                final_results.append({
                    "rank": len(final_results) + 1,
                    "product_id": candidates[idx]["product_id"],
                    "product_title": candidates[idx]["product_title"],
                    "esci_label": candidates[idx]["esci_label"],
                    "confidence": confidence
                })

        # ── Agentic decision: retry if confidence is low ─────────────────
        if confidence >= config.min_confidence or retry_count >= config.max_retries:
            break
        else:
            print(f"  [SearchTool] Low confidence ({confidence:.2f}), reformulating query...")
            current_query = _reformulate_query(
                client, query, current_query, intent, config
            )
            retry_count += 1

    return {
        "original_query": query,
        "final_query": current_query,
        "intent": intent,
        "results": final_results,
        "confidence": confidence,
        "retries": retry_count
    }


# ── Query reformulation (called on low confidence) ───────────────────────────
def _reformulate_query(
    client, original_query, current_query, intent, config
) -> str:
    """Asks LLM to reformulate a query that returned weak results."""
    prompt = f"""A product search for "{current_query}" returned weak results.
Intent: {intent}
Original query: "{original_query}"

Suggest a better search query that might return more relevant products.
Respond with only the reformulated query string, nothing else."""

    response = client.chat.completions.create(
        model=config.model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=30
    )
    return response.choices[0].message.content.strip().strip('"')


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from datasets import load_dataset
    import pandas as pd

    print("Loading ESCI dataset...")
    dataset = load_dataset("tasksource/esci", split="test[:500]")
    df = pd.DataFrame(dataset)[
        ["query", "product_id", "product_title", "product_text", "esci_label"]
    ].dropna(subset=["product_text"])

    index = build_index(df)
    config = SearchToolConfig()

    test_cases = [
        ("bathroom fan with light", "PRODUCT"),
        ("how to install ceiling fan", "INFORMATIONAL"),  # not in index → triggers reformulation
    ]

    for query, intent in test_cases:
        print(f"\nQuery: '{query}' | Intent: {intent}")
        result = search_products(query, intent, index, config)
        print(f"Final query: '{result['final_query']}'")
        print(f"Confidence : {result['confidence']:.2f}")
        print(f"Retries    : {result['retries']}")
        for r in result["results"]:
            print(f"  Rank {r['rank']}: [{r['esci_label']}] {r['product_title'][:60]}")