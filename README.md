
# Agentic Product Search with NVIDIA NeMo Agent Toolkit

A production-grade multi-agent product search system built on NVIDIA NeMo Agent Toolkit v1.6.0, demonstrating A2A protocol, ReAct orchestration, session memory, and end-to-end evaluation on the Amazon ESCI public benchmark.

---

## What Makes This Genuinely Agentic

This is not a hardcoded pipeline. The NeMo ReAct orchestrator decides which tools to call and in what order, uses session memory to personalize intent classification across turns, retries with query reformulation when search confidence is low, and honestly reports failure rather than hallucinating results.

---

## NeMo Agent Toolkit Components Used

- `@register_function` + `FunctionBaseConfig` — register custom tools as NeMo components
- `nat workflow create` — scaffold NeMo-compliant package structure
- `config.yml` + `react_agent` — YAML-driven ReAct orchestrator, no hardcoded flow
- `nat run` — run workflow via CLI
- `nat a2a serve` — expose as discoverable A2A agent with Agent Card
- `nat a2a client` — call remote agent via A2A protocol
- File tracing exporter — capture function-level execution traces

---

## Project Structure

-----
nemo-a2a-product-search/
├── product_search_agent/           # NeMo workflow package
│   ├── configs/config.yml          # YAML workflow definition
│   └── src/product_search_agent/
│       ├── product_search_agent.py # NeMo-registered tools
│       ├── register.py             # NeMo plugin entry point
│       └── tools/
│           ├── intent_tool.py
│           ├── search_tool.py
│           └── memory_tool.py
├── agents/orchestrator.py          # Standalone ReAct orchestrator
├── eval/
│   ├── dataset.jsonl               # ESCI evaluation queries
│   ├── evaluator.py                # A2A end-to-end evaluator
│   └── profiler.py                 # NeMo trace profiler
├── .env.example
├── requirements.txt
└── README.md
--------

## Quick Start

### 1. Setup

```bash
conda create -n nemo_a2a python=3.11 -y
conda activate nemo_a2a

git clone https://github.com/your-username/nemo-a2a-product-search.git
cd nemo-a2a-product-search

pip install nvidia-nat-core nvidia-nat-a2a nvidia-nat-langchain \
            nvidia-nat-eval langchain-nvidia-ai-endpoints \
            langchain-text-splitters langchain-classic \
            openai datasets pandas python-dotenv

pip install -e product_search_agent/ --no-deps
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and paste your NVIDIA API key from build.nvidia.com
```

### 3. Run via CLI

```bash
NVIDIA_API_KEY=$(grep NVIDIA_API_KEY .env | cut -d= -f2) \
nat run \
  --config_file product_search_agent/configs/config.yml \
  --input "bathroom fan with light"
```

### 4. Run as A2A Server

Terminal 1:
```bash
NVIDIA_API_KEY=$(grep NVIDIA_API_KEY .env | cut -d= -f2) \
nat a2a serve \
  --config_file product_search_agent/configs/config.yml \
  --host localhost --port 10000 \
  --name "Product Search Agent" \
  --version "1.0.0"
```

Terminal 2:
```bash
nat a2a client discover --url http://localhost:10000 --verbose
nat a2a client call --url http://localhost:10000 --message "bathroom fan with light" --timeout 120
```

### 5. Evaluate

```bash
python eval/evaluator.py
```

### 6. Profile

```bash
python eval/profiler.py
```

---

## Evaluation Results

- Dataset: Amazon ESCI (public)
- Queries evaluated: 5
- Precision@1: 100%
- Avg response time: 28s (free tier NIM)
- LLM: meta/llama-3.1-70b-instruct via NVIDIA NIM

---

## Profiling Results

- intent_classifier: ~1.5s — single focused LLM call
- memory_read_tool: ~0ms — file I/O, negligible
- product_search: ~18s — 2-3 LLM calls for ranking and retry
- memory_write_tool: ~0ms — file I/O, negligible

Product search dominates latency. In production, replacing LLM reranking with a  bi-encoder (embedding model and indexing) reduces this to ms on CPU.

---

## Production Considerations

This prototype uses LLM-based reranking to keep the system self-contained and focus on the agentic orchestration layer.

In production, the retrieval step would use a BGE bi-encoder fine-tuned with hard negative mining, achieving sub-30ms CPU latency via ONNX/FP16 quantization and FAISS ANN search. This is the architecture the author has in production at Lowe's. The NeMo orchestration layer remains identical — only the search_tool.py implementation changes.

For memory, NeMo Agent Toolkit supports Mem0, Redis, and Zep as drop-in backends via nvidia-nat-mem0ai and nvidia-nat-redis plugins. Swap with a single config change — no code changes needed.

---

## Dataset

Amazon ESCI — public product search benchmark released by Amazon with human-annotated relevance labels: Exact, Substitute, Complement, Irrelevant.
https://github.com/amazon-science/esci-data

---

## Requirements

- Python 3.11
- NVIDIA API key (free tier at build.nvidia.com)
- macOS or Linux

---

## Author

Fatemeh vahedian — Senior ML Scientist, Search and Discovery at Lowe's

