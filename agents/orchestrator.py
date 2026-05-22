# agents/orchestrator.py
"""
Orchestrator Agent — the brain of the system.

Uses a ReAct (Reason + Act) loop to decide which tools to call,
in what order, and whether to retry or stop.

This is where NeMo Agent Toolkit's workflow builder is used —
the orchestrator is defined as a NeMo workflow that the nat CLI
can run, serve, and evaluate.
"""

import os
import sys
import json
import re
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.intent_tool import IntentToolConfig, classify_intent
from tools.search_tool import SearchToolConfig, search_products, build_index
from tools.memory_tool import MemoryToolConfig, memory_read, memory_write, MemoryStore

load_dotenv()


# ── Orchestrator Config ───────────────────────────────────────────────────────
class OrchestratorConfig(BaseModel):
    """Configuration for the ReAct Orchestrator Agent."""
    model_name: str = "meta/llama-3.1-70b-instruct"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    temperature: float = 0.0
    max_tokens: int = 500
    max_react_steps: int = 8
    low_confidence_threshold: float = 0.5


# ── Tool descriptions ─────────────────────────────────────────────────────────
TOOL_DESCRIPTIONS = """You have access to these tools:

1. memory_read
   Input:  {"user_id": "<id>"}
   Output: past interactions context string

2. classify_intent
   Input:  {"query": "<query>"}
   Output: {"query": "...", "intent": "PRODUCT|ACCESSORY|NAVIGATIONAL|INFORMATIONAL"}

3. search_products
   Input:  {"query": "<query>", "intent": "<intent>", "memory_context": "<context>"}
   Output: {"results": [...], "confidence": 0.0-1.0, "retries": N}

4. memory_write
   Input:  {"query": "<query>", "intent": "<intent>", "top_result": "<title>", "confidence": 0.0, "user_id": "<id>"}
   Output: confirmation

STRICT FORMAT — every response must be EXACTLY one of these two formats:

Format A (use a tool):
Thought: <one line of reasoning>
Action: <tool_name>
Action Input: <valid JSON on one line>

Format B (done):
Thought: <one line of reasoning>
Final Answer: <valid JSON on one line>

RULES:
- Never combine Action and Thought on same line
- Never skip Action Input
- Always use valid JSON for Action Input and Final Answer
- Never fabricate tool results — wait for Observation
- Call tools in this order: memory_read → classify_intent → search_products → memory_write → Final Answer
"""


# ── ReAct Orchestrator ────────────────────────────────────────────────────────
class ReactOrchestrator:
    """
    ReAct orchestrator that reasons over tools to answer a search query.

    The agent decides:
    - Which tools to call and in what order
    - Whether search confidence is high enough or needs retry
    - When to stop and return the final answer

    This is genuinely agentic — the flow is not hardcoded.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        intent_config: IntentToolConfig,
        search_config: SearchToolConfig,
        memory_config: MemoryToolConfig,
        product_index: dict
    ):
        self.config = config
        self.intent_config = intent_config
        self.search_config = search_config
        self.memory_config = memory_config
        self.product_index = product_index
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=os.getenv("NVIDIA_API_KEY")
        )

    def _call_tool(self, tool_name: str, tool_input: dict, user_id: str) -> str:
        """Executes a tool call and returns result as string."""
        try:
            if tool_name == "memory_read":
                result = memory_read(user_id, self.memory_config)
                return result["context_string"]

            elif tool_name == "classify_intent":
                result = classify_intent(
                    tool_input["query"],
                    self.intent_config
                )
                return json.dumps(result)

            elif tool_name == "search_products":
                result = search_products(
                    query=tool_input["query"],
                    intent=tool_input["intent"],
                    index=self.product_index,
                    config=self.search_config
                )
                return json.dumps(result)

            elif tool_name == "memory_write":
                result = memory_write(
                    query=tool_input["query"],
                    intent=tool_input["intent"],
                    top_result=tool_input.get("top_result", "none"),
                    confidence=float(tool_input.get("confidence", 0.0)),
                    user_id=user_id,
                    config=self.memory_config
                )
                return json.dumps(result)

            else:
                return f"Unknown tool: {tool_name}"

        except Exception as e:
            return f"Tool error: {str(e)}"

    def _parse_llm_response(self, response: str) -> dict:
        """Parses ReAct-format LLM response — handles inline and multiline formats."""
        parsed = {
            "thought": "",
            "action": None,
            "action_input": None,
            "final_answer": None
        }

        # Normalize — insert newlines before known keywords
        # handles case where LLM puts everything on one line
        normalized = re.sub(
            r'\s+(Action Input:|Action:|Final Answer:|Thought:|Observation:)',
            r'\n\1',
            response
        )
        lines = [l.strip() for l in normalized.splitlines() if l.strip()]

        i = 0
        while i < len(lines):
            line = lines[i]

            if line.startswith("Thought:"):
                parsed["thought"] = line[len("Thought:"):].strip()

            elif line.startswith("Action:") and not line.startswith("Action Input:"):
                parsed["action"] = line[len("Action:"):].strip()

            elif line.startswith("Action Input:"):
                input_str = line[len("Action Input:"):].strip()
                # Collect continuation lines if JSON spans multiple lines
                j = i + 1
                while j < len(lines) and not lines[j].startswith(
                    ("Thought:", "Action:", "Final Answer:", "Observation:")
                ):
                    input_str += lines[j]
                    j += 1
                try:
                    parsed["action_input"] = json.loads(input_str)
                except Exception:
                    parsed["action_input"] = {}

            elif line.startswith("Final Answer:"):
                answer_str = line[len("Final Answer:"):].strip()
                # Collect continuation lines
                j = i + 1
                while j < len(lines) and not lines[j].startswith(
                    ("Thought:", "Action:", "Observation:")
                ):
                    answer_str += lines[j]
                    j += 1
                try:
                    parsed["final_answer"] = json.loads(answer_str)
                except Exception:
                    parsed["final_answer"] = {"raw": answer_str}

            i += 1

        return parsed

    def run(self, query: str, user_id: str = "default") -> dict:
        """
        Runs the ReAct loop for a given query and user.

        Returns final answer with results, intent, memory context,
        and a trace of all reasoning steps taken.
        """
        print(f"\n{'='*60}")
        print(f"[Orchestrator] Query: '{query}' | User: {user_id}")
        print(f"{'='*60}")

        system_prompt = f"""You are a product search orchestrator agent.
Your job is to find relevant products using tools in strict sequence.

{TOOL_DESCRIPTIONS}

IMPORTANT:
- Never assume tool results. Always wait for the Observation.
- Always put Thought, Action, and Action Input on separate lines.
- Always write Action Input as valid JSON on its own line.
- Never fabricate product names or results."""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f'Find products for this query: "{query}"\nUser ID: {user_id}'
            }
        ]

        steps = []
        final_answer = None

        for step in range(self.config.max_react_steps):
            print(f"\n[Step {step + 1}]")

            # Get LLM reasoning
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )

            llm_output = response.choices[0].message.content
            parsed = self._parse_llm_response(llm_output)

            print(f"  Thought : {parsed['thought']}")

            # Check for final answer
            if parsed["final_answer"] is not None:
                print(f"  → Final answer reached at step {step + 1}")
                final_answer = parsed["final_answer"]
                steps.append({
                    "step": step + 1,
                    "thought": parsed["thought"],
                    "action": "Final Answer",
                    "action_input": None,
                    "observation": str(final_answer)[:300]
                })
                break

            # Execute tool
            if parsed["action"]:
                print(f"  Action  : {parsed['action']}")
                print(f"  Input   : {parsed['action_input']}")

                observation = self._call_tool(
                    parsed["action"],
                    parsed["action_input"] or {},
                    user_id
                )

                print(f"  Observe : {observation[:200]}")

                messages.append({"role": "assistant", "content": llm_output})
                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}\nContinue."
                })

                steps.append({
                    "step": step + 1,
                    "thought": parsed["thought"],
                    "action": parsed["action"],
                    "action_input": parsed["action_input"],
                    "observation": observation[:300]
                })

            else:
                # No action parsed — show raw LLM output for debugging
                print(f"  → No action parsed")
                print(f"  → Raw LLM output: {llm_output[:300]}")
                messages.append({"role": "assistant", "content": llm_output})
                messages.append({
                    "role": "user",
                    "content": "Please continue. Put Thought, Action, and Action Input each on their own separate line."
                })

        return {
            "query": query,
            "user_id": user_id,
            "final_answer": final_answer,
            "steps": steps,
            "total_steps": len(steps)
        }


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from datasets import load_dataset
    import pandas as pd

    # Load data
    print("Loading ESCI dataset...")
    dataset = load_dataset("tasksource/esci", split="test[:500]")
    df = pd.DataFrame(dataset)[
        ["query", "product_id", "product_title", "product_text", "esci_label"]
    ].dropna(subset=["product_text"])

    # Build product index
    product_index = build_index(df)

    # Initialize orchestrator
    orchestrator = ReactOrchestrator(
        config=OrchestratorConfig(),
        intent_config=IntentToolConfig(),
        search_config=SearchToolConfig(),
        memory_config=MemoryToolConfig(),
        product_index=product_index
    )

    # Clear test user memory
    store = MemoryStore(MemoryToolConfig(), user_id="test_user")
    store.clear()

    # Run two queries for same user — second should use memory
    test_queries = [
        "bathroom fan with light",
        "replacement bulb for bathroom fan",
    ]

    for query in test_queries:
        result = orchestrator.run(query=query, user_id="test_user")
        print(f"\n{'='*60}")
        print(f"Final Answer: {json.dumps(result['final_answer'], indent=2)}")
        print(f"Total steps : {result['total_steps']}")