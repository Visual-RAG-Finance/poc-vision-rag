# Visual Document RAG — Story 3 PoC (`poc-vision-rag`)

Standalone Proof of Concept for **Group 24's Finance Visual Document RAG Assistant** (Story 3 / Pair C: Saoly Thang & Tiek Chhunhour).

## Goal

Evaluate **Vision-First RAG** (`ColQwen2` / `ColPali` multi-vector page-image retrieval + local `Qwen2.5-VL` QA via Ollama — zero PDF parsing, OCR, or text chunking) on **6–10 financial PDFs (~150–300+ pages)** and **20–25 edge-case financial questions**, measuring:

- Retrieval quality (`Hit@1`, `Hit@3`, `Hit@5`, `Recall@5`, `MRR`)
- End-to-end VLM answer accuracy by question category
- Peak GPU VRAM (**FP16 vs. 4-bit NF4** on 4–12 GB laptops)
- Indexing speed (sec/page) and multi-vector index storage (`vectors/page × pages`)

## Project Structure (`src/`)

```text
src/
├── core/                  # Shared configuration & model/GPU loading
│   ├── config.py          # Settings loaded from .env
│   └── model_loader.py    # ColQwen2 / ColPali loader & GPU VRAM stats
├── indexing/              # Offline PDF preparation & vector indexing
│   ├── render_pages.py    # Step 1: Render PDFs -> PNGs + manifest.json
│   └── index_pages.py     # Step 2: Embed page PNGs -> embeddings.pt + metrics.json
├── retrieval/             # Multi-vector index loading & search
│   └── retriever.py       # Index loader, MaxSim scoring, retrieve_top_k
├── qa/                    # Grounded local VLM QA & interactive query CLI
│   ├── vlm.py             # Grounded prompt & local Ollama VLM client
│   └── retrieve_and_qa.py # Step 3 CLI: retrieve top-k pages + optional VLM answer
└── evaluation/            # Benchmark runner & metrics reporting
    └── benchmark.py       # Step 4 CLI: 20-25 question benchmark + JSON/CSV export
```

## Setup

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and local [Ollama](https://ollama.com/) (for VLM answering).

```powershell
# 1. Create environment and install dependencies (includes CUDA PyTorch cu124)
uv sync

# 2. Copy environment template
Copy-Item .env.example .env

# 3. Pull local VLM in Ollama (for QA step)
ollama pull qwen2.5vl:3b
```

## Step-by-Step Workflow

### Step 1: Add Financial PDFs & Render Pages
Put your 6–10 financial PDFs into `data/pdfs/`, then render them to PNGs:

```powershell
uv run python -m src.indexing.render_pages --pdf-dir data/pdfs --out-dir data/pages --dpi 150 --skip-existing
```

### Step 2: Index Pages with `ColQwen2` (Primary) or `ColPali` (Optional)
On a **4 GB VRAM** laptop (e.g., RTX 3050), start with `4bit`, `batch-size 1`, and a 10-page smoke test:

```powershell
# Quick 10-page GPU smoke test
uv run python -m src.indexing.index_pages --model colqwen2 --quant 4bit --batch-size 1 --max-pages 10 --run-name smoke_colqwen2_4bit

# Full primary baseline on 4 GB VRAM (supports checkpointing & --resume)
uv run python -m src.indexing.index_pages --model colqwen2 --quant 4bit --batch-size 1 --run-name colqwen2_4bit --resume

# Stress-test FP16 ceiling (expected to log high VRAM or OOM on 4 GB GPUs)
uv run python -m src.indexing.index_pages --model colqwen2 --quant fp16 --batch-size 1 --max-pages 20 --run-name colqwen2_fp16_probe

# Optional: Compare against ColPali (requires gated Hugging Face PaliGemma license + HF_TOKEN)
uv run python -m src.indexing.index_pages --model colpali --quant 4bit --batch-size 1 --run-name colpali_4bit --resume
```

### Step 3: Query & Local VLM Answer (Interactive Single Query)
```powershell
uv run python -m src.qa.retrieve_and_qa --run-name colqwen2_4bit --query "What was total revenue in FY2024?" --top-k 3 --ask-vlm
```

### Step 4: Run Full 20–25 Question Benchmark
Copy `data/questions.template.json` to `data/questions.json`, fill in your PDFs' ground-truth pages, and run:

```powershell
uv run python -m src.evaluation.benchmark --run-name colqwen2_4bit --questions data/questions.json --top-k 5
```

Add `--ask-vlm` to also generate and save Ollama VLM answers for every question.

### Step 5: Publish Verdict
Record your final scorecard and Go/No-Go recommendation in [`vision-first-findings.md`](vision-first-findings.md).
