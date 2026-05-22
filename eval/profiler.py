# eval/profiler.py
"""
Parse NeMo Agent Toolkit traces and display:
- Tool call sequence and I/O
- Latency per function
- Total workflow time
"""

import json
from pathlib import Path
from collections import defaultdict

TRACES_PATH = "eval/traces.jsonl"


def parse_traces(path: str) -> list:
    traces = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return traces


def analyze_traces(traces: list):
    """
    Group traces by workflow root UUID.
    WORKFLOW_START uuid is the root — all functions descend from it
    via parent_id chain.
    """

    # First pass: map every uuid to its trace event
    uuid_to_event = {}
    for trace in traces:
        p = trace.get("payload", {})
        uuid = p.get("UUID", "")
        if uuid:
            uuid_to_event[uuid] = trace

    # Find workflow roots (WORKFLOW_START events with parent=root)
    roots = []
    for trace in traces:
        p = trace.get("payload", {})
        if p.get("event_type") == "WORKFLOW_START" and trace.get("parent_id") == "root":
            roots.append(p.get("UUID"))

    print(f"{'='*65}")
    print(f"  NEMO AGENT TOOLKIT — WORKFLOW PROFILER")
    print(f"  Trace file: {TRACES_PATH}")
    print(f"  Total workflow runs: {len(roots)}")
    print(f"{'='*65}\n")

    for root_uuid in roots:
        # Collect all events belonging to this workflow
        # by walking parent_id chain back to root_uuid
        def belongs_to(trace):
            parent = trace.get("parent_id", "")
            if parent == root_uuid:
                return True
            # Check grandparent
            if parent in uuid_to_event:
                grandparent = uuid_to_event[parent].get("parent_id", "")
                if grandparent == root_uuid:
                    return True
            return False

        workflow_events = [
            t for t in traces
            if t.get("payload", {}).get("UUID") == root_uuid
            or belongs_to(t)
        ]

        # Extract workflow-level data
        start_time = None
        end_time = None
        input_query = None
        output = None
        functions = {}

        for event in workflow_events:
            p = event.get("payload", {})
            et = p.get("event_type", "")
            data = p.get("data") or {}
            timestamp = p.get("event_timestamp")
            name = p.get("name", "")
            uuid = p.get("UUID", "")

            if et == "WORKFLOW_START":
                start_time = timestamp
                input_query = data.get("input", "")

            elif et == "WORKFLOW_END":
                end_time = timestamp
                output = data.get("output", "")

            elif et == "FUNCTION_START" and name not in ("<workflow>", ""):
                functions[uuid] = {
                    "name": name,
                    "start": timestamp,
                    "end": None,
                    "input": data.get("input", ""),
                    "output": None,
                    "duration": None
                }

            elif et == "FUNCTION_END" and uuid in functions:
                functions[uuid]["end"] = timestamp
                functions[uuid]["output"] = data.get("output", "")
                functions[uuid]["duration"] = timestamp - functions[uuid]["start"]

        total_time = (end_time - start_time) if start_time and end_time else 0

        print(f"Run ID: {root_uuid[:20]}...")
        print(f"  Query : {str(input_query)[:70]}")
        print(f"  Output: {str(output)[:70]}")
        print(f"  Total time: {total_time:.2f}s")
        print()

        if functions:
            print(f"  {'Function':<25} {'Duration':>10}  Output")
            print(f"  {'-'*65}")
            for uid, fn in sorted(
                functions.items(),
                key=lambda x: x[1]["start"] or 0
            ):
                duration = fn["duration"] or 0
                out = str(fn["output"])[:50] if fn["output"] else "—"
                print(f"  {fn['name']:<25} {duration:>9.2f}s  {out}")
        else:
            print("  No tool calls captured in this run.")

        print(f"\n{'='*65}\n")


if __name__ == "__main__":
    if not Path(TRACES_PATH).exists():
        print(f"No trace file found at {TRACES_PATH}")
        print("Run a query first with the A2A server running.")
    else:
        traces = parse_traces(TRACES_PATH)
        print(f"Loaded {len(traces)} trace events\n")
        analyze_traces(traces)