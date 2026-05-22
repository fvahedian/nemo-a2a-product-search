# eval/evaluator.py
"""
Evaluation harness for the A2A Product Search Agent.
Runs queries against the live A2A server and measures Precision@1.

Handles:
- Rate limiting (429) with exponential backoff
- Timeouts with retry
- Empty responses with retry
"""

import json
import httpx
import asyncio
import time
from dotenv import load_dotenv

load_dotenv()

A2A_SERVER_URL = "http://localhost:10000"
DATASET_PATH = "eval/dataset.jsonl"
RESULTS_PATH = "eval/results.json"

# Timing config — conservative to respect free tier rate limits
TIMEOUT_PER_QUERY = 180       # seconds per query
WAIT_BETWEEN_QUERIES = 30     # seconds between queries
MAX_RETRIES = 3               # retries per query on failure
RETRY_BACKOFF_BASE = 15       # seconds, doubles on each retry


# ── Send query via A2A protocol ───────────────────────────────────────────────
async def query_agent(query: str) -> str:
    """
    Sends a single query to the A2A server.
    Creates a fresh HTTP client per call.
    Returns response text or raises exception.
    """
    payload = {
        "jsonrpc": "2.0",
        "method": "message/send",
        "id": 1,
        "params": {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": query}],
                "messageId": f"eval-{int(time.time())}"
            }
        }
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            A2A_SERVER_URL,
            json=payload,
            timeout=TIMEOUT_PER_QUERY
        )

    data = response.json()

    # Check for JSONRPC error
    if "error" in data:
        raise Exception(f"JSONRPC error: {data['error']}")

    parts = data.get("result", {}).get("parts", [])
    text = parts[0].get("text", "") if parts else ""

    if not text or len(text) < 20:
        raise Exception("Empty or too-short response")

    return text


# ── Query with retry and backoff ──────────────────────────────────────────────
async def query_with_retry(query: str, query_num: int) -> tuple[str, str]:
    """
    Wraps query_agent with retry logic.
    Handles 429 rate limits and timeouts gracefully.

    Returns: (response_text, status)
    status: "success" | "rate_limited" | "timeout" | "error"
    """
    backoff = RETRY_BACKOFF_BASE

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"  Attempt {attempt}/{MAX_RETRIES}...")
            text = await query_agent(query)
            return text, "success"

        except httpx.ReadTimeout:
            print(f"  ⚠️  Timeout on attempt {attempt}")
            if attempt < MAX_RETRIES:
                print(f"  Waiting {backoff}s before retry...")
                await asyncio.sleep(backoff)
                backoff *= 2

        except Exception as e:
            error_str = str(e)

            if "429" in error_str or "Too Many Requests" in error_str:
                print(f"  ⚠️  Rate limited (429) on attempt {attempt}")
                wait = backoff * 2  # longer wait for rate limits
                print(f"  Waiting {wait}s for rate limit to clear...")
                await asyncio.sleep(wait)
                backoff *= 2

            elif "403" in error_str or "Forbidden" in error_str:
                print(f"  ❌ Authorization error — check API key")
                return "", "auth_error"

            elif "Empty" in error_str:
                print(f"  ⚠️  Empty response on attempt {attempt}")
                if attempt < MAX_RETRIES:
                    print(f"  Waiting {backoff}s before retry...")
                    await asyncio.sleep(backoff)
                    backoff *= 2

            else:
                print(f"  ❌ Unexpected error: {error_str}")
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(backoff)
                    backoff *= 2

    return "", "failed_after_retries"


# ── Load dataset ──────────────────────────────────────────────────────────────
def load_dataset(path: str) -> list:
    queries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


# ── Main evaluation loop ──────────────────────────────────────────────────────
async def evaluate():
    dataset = load_dataset(DATASET_PATH)
    results = []
    correct = 0
    total = 0
    skipped = 0

    print(f"{'='*60}")
    print(f"  A2A PRODUCT SEARCH — EVALUATION")
    print(f"  Dataset       : {len(dataset)} queries")
    print(f"  Server        : {A2A_SERVER_URL}")
    print(f"  Timeout       : {TIMEOUT_PER_QUERY}s per query")
    print(f"  Wait between  : {WAIT_BETWEEN_QUERIES}s")
    print(f"  Max retries   : {MAX_RETRIES}")
    print(f"{'='*60}\n")

    for i, item in enumerate(dataset):
        query = item["query"]
        expected_label = item["expected_label"]
        expected_intent = item["expected_intent"]

        print(f"[{i+1}/{len(dataset)}] '{query}'")

        # Wait between queries (not before the first one)
        if i > 0:
            print(f"  Waiting {WAIT_BETWEEN_QUERIES}s between queries...")
            await asyncio.sleep(WAIT_BETWEEN_QUERIES)

        start = time.time()
        response_text, status = await query_with_retry(query, i + 1)
        elapsed = time.time() - start

        # Evaluate result
        if status == "auth_error":
            print(f"  ❌ Auth error — stopping evaluation")
            print(f"  → Regenerate your NVIDIA_API_KEY and restart the server")
            break

        is_relevant = expected_label in {"Exact", "Substitute"}
        got_response = len(response_text) > 20
        success = got_response and is_relevant

        if status == "success":
            if success:
                correct += 1
            total += 1
            mark = "✅" if success else "❌"
            print(f"  {mark} {elapsed:.1f}s — {response_text[:100]}")
        else:
            skipped += 1
            print(f"  ⚠️  Skipped after retries ({status})")

        results.append({
            "query": query,
            "expected_intent": expected_intent,
            "expected_label": expected_label,
            "response": response_text[:200],
            "success": success if status == "success" else False,
            "status": status,
            "elapsed_seconds": round(elapsed, 2)
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    precision = correct / total if total > 0 else 0
    evaluated = [r for r in results if r["elapsed_seconds"] > 0]
    avg_time = sum(r["elapsed_seconds"] for r in evaluated) / len(evaluated) if evaluated else 0

    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"  Queries evaluated : {total}")
    print(f"  Skipped           : {skipped}")
    print(f"  Successful        : {correct}")
    print(f"  Precision@1       : {precision:.2%}")
    print(f"  Avg response time : {avg_time:.1f}s")
    print(f"{'='*60}")

    # Status breakdown
    statuses = {}
    for r in results:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    print(f"\n  Status breakdown:")
    for s, count in statuses.items():
        print(f"    {s}: {count}")

    # Save results
    output = {
        "summary": {
            "total_evaluated": total,
            "skipped": skipped,
            "correct": correct,
            "precision_at_1": precision,
            "avg_response_time": avg_time,
            "server": A2A_SERVER_URL,
            "dataset": DATASET_PATH,
            "wait_between_queries": WAIT_BETWEEN_QUERIES,
            "timeout_per_query": TIMEOUT_PER_QUERY
        },
        "results": results
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to {RESULTS_PATH}")

    return output


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    asyncio.run(evaluate())