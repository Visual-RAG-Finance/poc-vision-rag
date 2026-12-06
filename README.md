# Visual Document RAG — Story 3 PoC (`poc-vision-rag`)

Standalone Proof of Concept for **Group 24's Finance Visual Document RAG Assistant** (Story 3 / Pair C: Saoly Thang & Tiek Chhunhour).

## Goal

Evaluate **Vision-First RAG** (`ColQwen2` / `ColPali` multi-vector page-image retrieval + local `Qwen2.5-VL` QA via Ollama — zero PDF parsing, OCR, or text chunking) on **6–10 financial PDFs (~150–300+ pages)** and **20–25 edge-case financial questions**, measuring:

- Retrieval quality (`Hit@1`, `Hit@3`, `Hit@5`, `Recall@5`, `MRR`)
- End-to-end VLM answer accuracy by question category
- Peak GPU VRAM (**FP16 vs. 4-bit NF4** on 4–12 GB laptops)
- Indexing speed (sec/page) and multi-vector index storage (`vectors/page × pages`)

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
uv run python -m src.render_pages --pdf-dir data/pdfs --out-dir data/pages --dpi 150
```

### Step 2: Index Pages with `ColQwen2` or `ColPali` (4-bit vs. FP16)
On a **4 GB VRAM** laptop (e.g., RTX 3050), start with `4bit` and `batch-size 1`:

```powershell
# Recommended baseline on 4 GB VRAM
uv run python -m src.index_pages --model colqwen2 --quant 4bit --batch-size 1 --run-name colqwen2_4bit

# Stress-test FP16 ceiling (expected to log high VRAM or OOM on 4 GB GPUs)
uv run python -m src.index_pages --model colqwen2 --quant fp16 --batch-size 1 --run-name colqwen2_fp16

# Compare against ColPali
uv run python -m src.index_pages --model colpali --quant 4bit --batch-size 1 --run-name colpali_4bit
```

### Step 3: Query & Local VLM Answer (Interactive Single Query)
```powershell
uv run python -m src.retrieve_and_qa --run-name colqwen2_4bit --query "What was total revenue in FY2024?" --top-k 3 --ask-vlm
```

### Step 4: Run Full 20–25 Question Benchmark
Copy `data/questions.template.json` to `data/questions.json`, fill in your PDFs' ground-truth pages, and run:

```powershell
uv run python -m src.eval_benchmark --run-name colqwen2_4bit --questions data/questions.json --top-k 5
```

Add `--ask-vlm` to also generate and save Ollama VLM answers for every question.

### Step 5: Publish Verdict
Record your final scorecard and Go/No-Go recommendation in [`vision-first-findings.md`](vision-first-findings.md).
