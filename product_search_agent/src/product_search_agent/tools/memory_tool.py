# tools/memory_tool.py
from pydantic import BaseModel
from datetime import datetime
import json
import os
from dotenv import load_dotenv

load_dotenv()


# ── Config ───────────────────────────────────────────────────────────────────
class MemoryToolConfig(BaseModel):
    """Configuration for the Session Memory Tool."""
    max_history: int = 5
    base_memory_dir: str = "eval/memory"


# ── Memory store ─────────────────────────────────────────────────────────────
class MemoryStore:
    """
    Persistent per-user session memory backed by JSON files.

    Each user gets their own memory file:
      eval/memory/user_<user_id>.json

    In production, swap the file backend for:
      - Mem0  (nvidia-nat-mem0ai)
      - Redis (nvidia-nat-redis)
      - Zep   (nvidia-nat-zep-cloud)
    All are drop-in backends in NeMo Agent Toolkit.
    """

    def __init__(self, config: MemoryToolConfig, user_id: str = "default"):
        self.config = config
        self.user_id = user_id
        self.memory_file = f"{config.base_memory_dir}/user_{user_id}.json"
        self._ensure_file()

    def _ensure_file(self):
        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)
        if not os.path.exists(self.memory_file):
            with open(self.memory_file, "w") as f:
                json.dump([], f)

    def read(self) -> list:
        with open(self.memory_file, "r") as f:
            history = json.load(f)
        return history[-self.config.max_history:]

    def write(self, entry: dict):
        with open(self.memory_file, "r") as f:
            history = json.load(f)
        entry["timestamp"] = datetime.now().isoformat()
        history.append(entry)
        with open(self.memory_file, "w") as f:
            json.dump(history, f, indent=2)

    def clear(self):
        with open(self.memory_file, "w") as f:
            json.dump([], f)

    def get_context_string(self) -> str:
        """Formats memory as a string the orchestrator injects into prompts."""
        history = self.read()
        if not history:
            return "No previous interactions."
        lines = []
        for h in history:
            lines.append(
                f"  - Query: '{h['query']}' | "
                f"Intent: {h['intent']} | "
                f"Top result: {h.get('top_result', 'none')} | "
                f"Confidence: {h.get('confidence', 0):.2f}"
            )
        return "\n".join(lines)


# ── Tool functions (what the orchestrator calls) ──────────────────────────────
def memory_read(user_id: str, config: MemoryToolConfig) -> dict:
    """
    Reads memory for a specific user.
    Called by orchestrator at the START of each request.
    """
    store = MemoryStore(config, user_id=user_id)
    return {
        "user_id": user_id,
        "history": store.read(),
        "context_string": store.get_context_string()
    }


def memory_write(
    query: str,
    intent: str,
    top_result: str,
    confidence: float,
    user_id: str,
    config: MemoryToolConfig
) -> dict:
    """
    Writes current interaction to a specific user's memory.
    Called by orchestrator at the END of each request.
    """
    store = MemoryStore(config, user_id=user_id)
    entry = {
        "query": query,
        "intent": intent,
        "top_result": top_result,
        "confidence": confidence
    }
    store.write(entry)
    return {"status": "written", "user_id": user_id, "entry": entry}


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config = MemoryToolConfig()

    print("=== Per-User Memory Test ===\n")

    # Two different users
    users = {
        "user_001": [
            ("bathroom fan with light", "PRODUCT", "Homewerks 7141-80", 0.95),
            ("replacement bulb for fan", "ACCESSORY", "LED Bulb 60W", 0.78),
        ],
        "user_002": [
            ("wrought iron fence panels", "PRODUCT", "Iron Fence Panel 6ft", 0.88),
            ("how to install fence post", "INFORMATIONAL", "none", 0.00),
        ]
    }

    for user_id, interactions in users.items():
        store = MemoryStore(config, user_id=user_id)
        store.clear()
        for query, intent, top_result, confidence in interactions:
            memory_write(query, intent, top_result, confidence, user_id, config)
        print(f"=== {user_id} memory ===")
        result = memory_read(user_id, config)
        print(result["context_string"])
        print()