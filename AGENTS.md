# AGENTS.md — Context & Rules for AI Assistants (`poc-vision-rag`)

This repository is the standalone **Story 3 — Vision-First RAG Feasibility PoC** for **Group 24's Finance Visual Document RAG Assistant** capstone (30 Sep 2026 – 31 Mar 2027).

## 1. Parent Project Context

**Reference Docs (copied from parent repo into `docs/`):**

| Topic | File |
| :--- | :--- |
| Full 3-story PoC plan, edge-case corpus & 20–25 question matrix | [docs/POC_PLAN.md](docs/POC_PLAN.md) |
| Story 3 papers, Tier 1–3 reading order & open financial datasets | [docs/paper-to-read.md](docs/paper-to-read.md) |
| Literature review (ColPali, ColQwen2, FinRAGBench-V, hardware tiers) | [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) |
| Local RAG architecture, models, hardware & no-LangChain decision | [docs/LOCAL_RAG_ARCHITECTURE.md](docs/LOCAL_RAG_ARCHITECTURE.md) |
| Visual RAG & multimodal VLM research notes (SCRUM-189) | [docs/SCRUM-189_RESEARCH_NOTES.md](docs/SCRUM-189_RESEARCH_NOTES.md) |
| Model comparison notes | [docs/model-comparison.md](docs/model-comparison.md) |
| Parent project scope, roles & milestones | [docs/PLAN.md](docs/PLAN.md) |
| Parent tech stack & pipeline | [docs/TECH_STACK.md](docs/TECH_STACK.md) |

- **Parent system:** On-premise financial PDF RAG assistant for one company's employees. Answers questions about financial PDFs with document + page citations. No financial advice or forecasts.
- **Prototype 1 baseline (Stories 1 & 2):** `PyMuPDF + Docling + Tesseract` parsing + `BGE-M3` + `BM25/FTS` + `RRF` + `bge-reranker-v2-m3` + selective `Qwen2.5-VL` crops.
- **This repo's mission (Story 3 — Pair C, SCRUM-197 / SCRUM-206–209):**
  Test whether **Vision-First RAG** (`ColPali` / `ColQwen2` multi-vector page-image retrieval + direct VLM answering — skipping Docling, OCR, and text chunking completely) beats the parsing + text-hybrid stack on accuracy, and whether it can physically survive on our team's **4–12 GB VRAM laptops** across **6–10 financial PDFs (~150–300+ pages)**.

## 2. Non-Negotiable Rules (Inherited from Parent Project)

1. **100% local execution at runtime.** No calls to cloud AI APIs (OpenAI, Anthropic, Gemini, etc.), hosted tracing, or external inference endpoints. Use local Hugging Face checkpoints (`colpali-engine` / `transformers`) and local Ollama (`http://localhost:11434/v1`).
2. **No LangChain / LlamaIndex.** Use `colpali-engine`, `transformers`, `torch`, `pymupdf`, and `httpx`/`openai` client directly.
3. **Config over hardcoding.** Model names, quantization (`4bit`/`fp16`/`bf16`), DPI, `max_pixels`, top-k, and Ollama URL live in `src/core/config.py` / `.env` / CLI flags.
4. **Strict grounding for QA.** The VLM must answer only from the supplied retrieved page images and reply `NOT_COVERED` when evidence is absent (no general-knowledge fallback).
5. **Citations come from page metadata**, never guessed from model text. Every retrieved hit carries `doc_id`, `filename`, `page_num`, and `image_path`.
6. **Never commit secrets, `.env`, rendered PNGs, vector indexes, or model weights** (source PDFs in `data/pdfs/*.pdf` are tracked via Git LFS).

## 3. Story 3 Subtasks & Deliverables

1. **SCRUM-206 (Indexing):** Render 6–10 edge-case financial PDFs (~150–300+ pages) directly to PNGs and index them with `ColQwen2` (`vidore/colqwen2-v1.0`) and `ColPali` (`vidore/colpali-v1.3`).
2. **SCRUM-207 (Hardware & Scaling Stress Test):** Measure indexing minutes/PDF, index disk & RAM footprint (`vectors/page × total pages`), and peak GPU VRAM comparing **FP16 vs. 4-bit NF4 (`bitsandbytes`)** on team laptops (including **4 GB RTX 3050** tier). Document exact OOM ceilings honestly.
3. **SCRUM-208 (Retrieval & VLM QA Benchmark):** Evaluate on the **20–25 edge-case financial questions** across 6 categories:
   - Digital prose & multi-page lookup (4)
   - Complex financial tables — borderless, split, `(1,240)` negatives, mixed units (4)
   - Visual-only charts — bar, line, pie, waterfall (5)
   - Scanned PDF pages — clean & skewed/low-DPI (4)
   - Multi-value calculations with units & reporting period (3)
   - Out-of-scope / near-miss traps — wrong year, wrong company, missing metric, forecast (4–5)
4. **SCRUM-209 (Go/No-Go Verdict):** Publish `vision-first-findings.md` comparing Vision-First (`ColPali`/`ColQwen2`) against Stories 1 & 2 across accuracy, VRAM, storage, and latency.

## 4. Coding Style & Workflow

- Python 3.11+ managed with `uv`.
- Type hints on all functions, Ruff formatting (line length 100).
- Keep scripts small, readable, and easy to explain at the Capstone I defense.
- When running on 4 GB VRAM GPUs, default to `--quant 4bit`, `--batch-size 1`, and `--dpi 150` unless explicitly testing the FP16 OOM ceiling.
