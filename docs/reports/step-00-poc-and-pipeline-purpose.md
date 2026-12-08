# PoC 3 Playbook — How the Vision-First RAG Pipeline & 7-Step Plan Work

> **Project:** Group 24 — On-Premise Financial Visual Document RAG Assistant  
> **Track:** Story 3 — Vision-First RAG Feasibility PoC (`SCRUM-197`, `SCRUM-206`–`SCRUM-209`)  
> **Date:** 2026-12-08  
> **Audience:** Group 24 Team & Capstone Advisor

---

## What PoC 3 Is Testing

- **The Vision-First Idea:** Index and search raw PDF page images directly using `ColQwen2`, then answer questions with a local VLM (`Qwen2.5-VL`) — skipping Docling, OCR, and text chunking completely.
- **The Accuracy Question:** Does skipping text extraction beat our Parse + Hybrid Text stack (Stories 1 & 2) on messy financial tables, visual-only charts, and scanned PDFs?
- **The Hardware Question:** Can this pipeline physically run on **4–12 GB local VRAM** laptops across **6–10 financial PDFs (~150–300+ pages)** without crashing or taking too long?

| Dimension | Traditional Text RAG *(PoC 1 & PoC 2)* | Vision-First RAG *(PoC 3)* |
| :--- | :--- | :--- |
| **Pipeline** | PDF → Docling / Tesseract OCR → text chunks → `BGE-M3` + `BM25` + Reranker → LLM / selective VLM | PDF → 150 DPI page PNGs → `ColQwen2` patch vectors → `MaxSim` top-$k$ → local `Qwen2.5-VL` |
| **Strengths** | Fast indexing, small text index, easy to run on 4 GB VRAM | Zero OCR/parser breakage; sees charts, layout, `(1,240)` negatives, and scans natively |
| **Main Risks** | Parsers and OCR break borderless tables, charts, and skewed scans | Stores hundreds of vectors per page, heavy GPU VRAM during indexing, slower VLM calls per query |

---

## Part 1 — How the Vision-First RAG Pipeline Works (6 Stages)

```mermaid
flowchart TD
    subgraph Offline["Offline Indexing Phase"]
        S1["Stage 1: Render PDFs to 150 DPI PNGs"] --> S2["Stage 2: Index Visual Patches (ColQwen2 4-bit)"]
    end

    subgraph Online["Online Query & QA Phase"]
        S3["Stage 3: MaxSim Page Retrieval"] --> S4["Stage 4: Unload Retriever (4 GB VRAM Guard)"]
        S4 --> S5["Stage 5: Grounded Local VLM QA (Qwen2.5-VL)"]
        S5 --> S6["Stage 6: Metadata Citations & Scoring"]
    end

    S2 -.-> S3
```

---

### Stage 1 — PDF-to-Image Rendering
- **Purpose:** Turn every PDF page into a clean, readable image so downstream models see the exact layout without OCR or parser distortion.
- **Input → Output:** `data/pdfs/*.pdf` → `data/pages/<doc_id>/page_XXXX.png` + `data/pages/manifest.json`
- **How it processes data:**
  1. Opens each PDF in `data/pdfs/` with `PyMuPDF` and scales every page at `150 DPI` (`zoom = dpi / 72`).
  2. Checks `page.get_text("text")` on every page to record whether the page has embedded text or is an image-only scan (`is_scanned_pdf`).
  3. Saves each page as an RGB PNG (`page_XXXX.png`), optionally skipping existing PNGs or capping the longest image side.
  4. Writes `data/pages/manifest.json` containing `page_id` (`<doc_id>::p<N>`), `doc_id`, `filename`, `page_num`, `image_path`, dimensions, and per-PDF scan/timing summaries.
- **Why it matters:** Complex tables, visual-only charts, `(1,240)` negatives, and tilted scans stay 100% visually intact from the very start.
- **Code:** `src/indexing/render_pages.py`

---

### Stage 2 — Visual Patch Indexing
- **Purpose:** Convert each rendered page image into multi-vector visual patch embeddings that can be searched directly by meaning and layout.
- **Input → Output:** `data/pages/manifest.json` + PNGs → `data/index/<run_name>/embeddings.pt` + `metrics.json`
- **How it processes data:**
  1. Loads `ColQwen2` (`vidore/colqwen2-v1.0`) with `use_kernels=False` (for Windows stability) in **4-bit NF4** (`bitsandbytes` double quantization + FP16 compute) or **FP16/BF16/CPU** precision, recording initial `load_vram_mb`.
  2. Reads page PNGs from `manifest.json` in batches (`batch_size=1` on 4 GB VRAM), runs `processor.process_images()` + `model()` under `torch.no_grad()`, and produces a patch tensor `[num_patches, 128]` for each page.
  3. Moves each page tensor to CPU in `float16`, clears CUDA cache after every batch, and saves checkpoints every 50 pages or at each PDF boundary (supporting `--resume` and catching CUDA OOM cleanly).
  4. Logs exact telemetry: per-PDF minutes, `sec_per_page`, `pages_per_min`, `load_vram_mb`, `peak_vram_mb`, `avg_vectors_per_page`, `index_disk_mb`, and `index_ram_mb`.
- **Why it matters:** Dynamic resolution preserves small table digits, while 4-bit NF4 quantization tests whether full-corpus indexing survives on a 4 GB laptop GPU.
- **Code:** `src/indexing/index_pages.py`, `src/core/model_loader.py`

---

### Stage 3 — Multi-Vector Retrieval (`MaxSim`)
- **Purpose:** Find the most relevant PDF pages for a user's question purely from visual-semantic similarity, even on scanned pages with zero text.
- **Input → Output:** Text query + `embeddings.pt` → Ranked top-$k$ page hits (`rank`, `score`, `page_id`, `filename`, `page_num`, `image_path`)
- **How it processes data:**
  1. Loads `embeddings.pt` and `metrics.json` for a run into CPU RAM.
  2. Encodes the text query through `ColQwen2` (`processor.process_queries`) into query token vectors `[Tq, 128]`.
  3. Computes ColBERT **MaxSim** against every indexed page tensor `[Tp, 128]` on CPU: multiplies `q @ d.T`, takes the highest-scoring patch (`max`) per query token, and sums those best matches.
  4. Sorts all pages from highest to lowest score and returns the top-$k$ hits with deterministic metadata and retrieval latency.
- **Why it matters:** Enables cross-company disambiguation and zero-OCR retrieval across hundreds of financial pages in under a second.
- **Code:** `src/retrieval/retriever.py`

---

### Stage 4 — Two-Phase 4 GB VRAM Handoff
- **Purpose:** Prevent Out-of-Memory crashes on 4 GB laptops by ensuring the retriever and the VLM never occupy GPU VRAM at the same time.
- **Input → Output:** Loaded retriever in VRAM → Empty VRAM ready for local Ollama VLM
- **How it processes data:**
  1. Runs **Phase 1** first: retrieves and stores the top-$k$ page hits for all benchmark questions while only `ColQwen2` sits in GPU VRAM.
  2. Inside a `finally:` block, calls `unload_retriever()` (`del model, processor`, `gc.collect()`, `torch.cuda.empty_cache()`) to release GPU memory completely.
  3. Starts **Phase 2** (calling Ollama `qwen2.5vl:3b`) only after the retriever is unloaded.
- **Why it matters:** Makes full end-to-end evaluation possible on a single 4 GB RTX 3050 laptop without manual restarts or OOM crashes.
- **Code:** `src/core/model_loader.py`, `src/evaluation/benchmark.py`

---

### Stage 5 — Grounded Local VLM Answering
- **Purpose:** Read the retrieved page images locally and extract a concise, strictly grounded answer (or refuse with `NOT_COVERED`).
- **Input → Output:** Query + top-$k$ retrieved PNGs → Grounded answer text + VLM latency (`vlm_seconds`)
- **How it processes data:**
  1. Selects the top-$k$ retrieved page images (`--vlm-top-k 3` by default in benchmarks).
  2. Resizes each page image to `vlm_max_image_side=768` px (JPEG quality 88, LANCZOS) and base64-encodes it to avoid multi-GB memory spikes in `qwen2.5vl:3b` (passing `0` disables resizing).
  3. Builds an OpenAI-compatible payload (`temperature=0.0`) with a strict grounding system prompt: answer ONLY from supplied images, show inputs/units/arithmetic for math, give no forecasts/advice, and reply ONLY `NOT_COVERED` when evidence is missing.
  4. Sends the request locally to Ollama (`http://localhost:11434/v1/chat/completions`) with `trust_env=False` so system proxies cannot block `localhost`, and returns the answer + latency.
- **Why it matters:** Keeps sensitive financial filings 100% on-premise while reading charts, borderless tables, and scans natively.
- **Code:** `src/qa/vlm.py`, `src/qa/retrieve_and_qa.py`

---

### Stage 6 — Deterministic Metadata Citations & Benchmark Scoring
- **Purpose:** Guarantee auditable document + page citations and produce reproducible accuracy and latency reports for advisor review.
- **Input → Output:** Retrieved hits + VLM answers + `data/questions.json` → `results/<run_name>_eval.json` & `results/<run_name>_eval.csv`
- **How it processes data:**
  1. Attaches citations (`filename` + `page_num`) strictly from stored page metadata, never parsed or guessed from LLM text.
  2. Scores answerable questions on `Hit@1`, `Hit@3`, `Hit@5`, `Recall@k`, and `MRR`, both overall and per question category.
  3. Scores out-of-scope traps on `NOT_COVERED` refusal rate (checking whether `vlm_answer` starts with `NOT_COVERED`).
  4. Exports every per-question audit row and the aggregate summary to `results/<run_name>_eval.json` and `results/<run_name>_eval.csv`.
- **Why it matters:** Gives the team verifiable numbers to compare PoC 3 directly against Stories 1 & 2 during Capstone I.
- **Code:** `src/evaluation/benchmark.py`

---

## Part 2 — How Our 7-Step PoC Execution Plan Works (Team Playbook)

| Step | Name | Ticket | Status |
| :---: | :--- | :---: | :---: |
| **1** | Reset Old Dataset & Baseline | Prep | Done |
| **2** | Audit New PDF Corpus | `SCRUM-206` | Done |
| **3** | Render Pages to PNGs | `SCRUM-206` | Done |
| **4** | Build & Verify Benchmark Questions | `SCRUM-208` | Done |
| **5** | 4-bit Indexing & FP16 VRAM Probe | `SCRUM-206`, `SCRUM-207` | Done |
| **6** | Retrieval & End-to-End VLM QA Benchmark | `SCRUM-208` | Done |
| **7** | Compile Final Advisor PoC Report | `SCRUM-209` | Done |

---

### Step 1 — Reset Old Dataset & Baseline
- **Purpose:** Ensure experimental hygiene so zero stale PDFs, pages, vectors, or old numbers leak into the new evaluation.
- **Input:** Existing workspace files (`src/`, `tests/`, old `data/` artifacts).
- **How we process this step:**
  1. Delete previous PDFs, rendered pages (`data/pages/`), indexes (`data/index/`), questions (`data/questions.json`), and old draft reports.
  2. Reset `vision-first-findings.md` back to its clean template.
  3. Keep all verified code fixes in `src/` and confirm code quality (`ruff`) and GPU readiness (`nvidia-smi`).
- **Output & Report:** Clean `data/pdfs/` folder + [step-01-reset-and-baseline.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-01-reset-and-baseline.md)
- **Done when:** `data/pdfs/` is empty except `.gitkeep`, linter passes, and Step 1 report is saved.

---

### Step 2 — Audit New PDF Corpus
- **Purpose:** Verify that the new PDF dataset is a fair, realistic financial stress test before spending GPU time indexing it.
- **Input:** New financial PDFs placed inside `data/pdfs/`.
- **How we process this step:**
  1. Run the automated corpus audit CLI with wall-clock timing:
     `uv run python -m src.indexing.audit_corpus`
  2. Review the generated per-PDF page counts, file sizes (`file_size_mb`), `embedded_text_pages` vs. `image_only_pages`, `is_scanned_pdf`, and `audit_seconds`.
  3. Check edge-case diversity against `docs/POC_PLAN.md`: born-digital multi-column filings, complex tables, visual-only charts, clean scans, and skewed/low-DPI scans.
  4. Flag any corrupted PDFs, unexpected page explosions, or missing edge-case categories before rendering.
- **Output & Report:** `results/step2_corpus_audit.json` and `docs/reports/step-02-corpus-audit.md`
- **Done when:** Every PDF's page count, digital/scanned status, and audit timing are logged and corpus coverage is confirmed.

---

### Step 3 — Render Pages to PNGs
- **Purpose:** Convert the audited corpus into 150 DPI page images and verify `manifest.json` metadata before touching GPU VRAM.
- **Input:** Audited PDFs in `data/pdfs/`.
- **How we process this step:**
  1. Run the rendering CLI:
     `uv run python -m src.indexing.render_pages --dpi 150`
  2. Record total render time, seconds per PDF, image dimensions, and `embedded_text_pages` vs. `image_only_pages`.
  3. Spot-check sample rendered PNGs (especially scanned pages and dense tables) to confirm legibility at 150 DPI.
- **Output & Report:** `data/pages/<doc_id>/page_XXXX.png`, `data/pages/manifest.json`, and `docs/reports/step-03-page-rendering.md`
- **Done when:** Total PNG count matches total PDF pages from Step 2 and `manifest.json` has zero errors.

---

### Step 4 — Build & Verify Benchmark Questions
- **Purpose:** Build a trustworthy 20–25 question ground-truth benchmark so every retrieval and VLM accuracy score is 100% verifiable.
- **Input:** Rendered PNGs + `data/pages/manifest.json` + `data/questions.template.json`.
- **How we process this step:**
  1. Author 20–25 questions covering all 6 required categories: digital prose (4), complex tables (4), visual-only charts (5), scanned PDF pages (4), multi-value calculations (3), and out-of-scope traps (4–5).
  2. Open each target PNG directly to verify that `expected_page_ids` (`<doc_id>::p<N>`) and `expected_answer` (exact numbers, signs, and units) match what is visible on the page.
  3. Confirm out-of-scope traps have `expected_page_ids: []` and `expected_answer: "NOT_COVERED"`, then validate with:
     `uv run python -m src.evaluation.validate_questions`
- **Output & Report:** `data/questions.json`, `results/step4_questions_validation.json`, and `docs/reports/step-04-benchmark-questions.md`
- **Done when:** All 6 categories are covered, `validate_questions` passes with 0 errors, and every question's ground-truth page ID and answer are visually verified.

---

### Step 5 — 4-bit Indexing & FP16 VRAM Probe
- **Purpose:** Measure whether 4-bit `ColQwen2` survives indexing the full corpus on a 4 GB RTX 3050, and prove the exact VRAM ceiling of FP16.
- **Input:** `data/pages/manifest.json` and page PNGs.
- **How we process this step:**
  1. Run full **4-bit NF4** indexing with checkpoint/resume:
     `uv run python -m src.indexing.index_pages --model colqwen2 --quant 4bit --batch-size 1 --run-name colqwen2_4bit --resume`
  2. Run a controlled **20-page FP16 probe** on the same GPU to record the FP16 memory/speed ceiling:
     `uv run python -m src.indexing.index_pages --model colqwen2 --quant fp16 --batch-size 1 --max-pages 20 --run-name colqwen2_fp16_probe`
  3. Run a quick retrieval sanity check via `retrieve_and_qa` (`--top-k 3`, no VLM) to verify the 4-bit index retrieves expected pages cleanly.
- **Output & Report:** `data/index/colqwen2_4bit/` (`embeddings.pt`, `metrics.json`), `data/index/colqwen2_fp16_probe/`, and `docs/reports/step-05-indexing-and-vram-stress.md`
- **Done when:** All pages are indexed in 4-bit without crashing, FP16 ceiling telemetry is captured, and per-PDF speed/VRAM/storage metrics are logged.

---

### Step 6 — Retrieval & End-to-End VLM QA Benchmark
- **Purpose:** Measure real retrieval and VLM answering accuracy across all 20–25 questions and catalog exact failure modes.
- **Input:** `data/index/colqwen2_4bit/`, `data/questions.json`, and local Ollama (`qwen2.5vl:3b`).
- **How we process this step:**
  1. Verify local Ollama is running with `qwen2.5vl:3b` ready.
  2. Run the full two-phase evaluation benchmark:
     `uv run python -m src.evaluation.benchmark --run-name colqwen2_4bit --top-k 5 --ask-vlm --vlm-top-k 3`
  3. Grade each VLM answer against `expected_answer` per category, compute `NOT_COVERED` refusal rate on out-of-scope traps, and document specific retrieval or VLM reading errors (e.g., dense table numbers, chart misreads, or false refusals).
- **Output & Report:** `results/colqwen2_4bit_eval.json`, `results/colqwen2_4bit_eval.csv`, and `docs/reports/step-06-retrieval-and-vlm-benchmark.md`
- **Done when:** All 20–25 questions have recorded retrieval metrics, VLM answers, latencies, graded accuracy by category, and failure analysis.

---

### Step 7 — Compile Final Advisor PoC Report
- **Purpose:** Synthesize all evidence from Steps 1–6 into an advisor-ready Go/No-Go recommendation for Capstone I.
- **Input:** Step reports 01–06 + `results/colqwen2_4bit_eval.json` + `data/index/*/metrics.json` (plus Story 1 & 2 numbers if available).
- **How we process this step:**
  1. Populate Sections 1–4 of `vision-first-findings.md` with verified hardware, retrieval, and VLM QA metrics.
  2. Write `docs/POC3_ADVISOR_REPORT.md` presenting the executive summary, methodology, accuracy vs. hardware trade-offs, failure modes, and clear **GO / DEFER / HYBRID** verdict.
  3. Include a plain-English glossary so every team member can defend any metric or technical term during advisor Q&A.
- **Output & Report:** `vision-first-findings.md` and `docs/POC3_ADVISOR_REPORT.md`
- **Done when:** Every number in the final report traces back directly to `metrics.json`, `eval.json`, and step reports 01–06.

---

## Part 3 — Standard Timing & Reporting Template (Used in Every Step)

To make compiling the final Capstone I advisor report effortless, **every step automatically records timing + benchmark telemetry** and follows the **same 5-section Markdown report structure**.

### 3.1 Automatic Timing & Benchmark Telemetry Per Step

| Step | Automated Source / JSON Artifact | Timing & Benchmark Fields Captured |
| :---: | :--- | :--- |
| **1** | [step-01-reset-and-baseline.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-01-reset-and-baseline.md) | Timestamp, environment checks (`ruff`, `pytest`, `nvidia-smi` GPU/VRAM) |
| **2** | `results/step2_corpus_audit.json` (`src/indexing/audit_corpus.py`) | `started_at`, `completed_at`, `audit_seconds`, `num_pdfs`, `total_pages`, `total_size_mb`, `digital_pdfs`, `scanned_pdfs`, per-PDF scan counts & `audit_seconds` |
| **3** | `data/pages/manifest.json` (`src/indexing/render_pages.py`) | `started_at`, `completed_at`, `render_seconds`, `sec_per_page`, `pages_per_sec`, `png_disk_mb`, per-PDF render seconds & `png_disk_mb` |
| **4** | `results/step4_questions_validation.json` (`src/evaluation/validate_questions.py`) | `started_at`, `completed_at`, `validation_seconds`, `counts_by_category`, `counts_by_doc`, `covered_docs`, `uncovered_docs`, `errors` |
| **5** | `data/index/<run>/metrics.json` (`src/indexing/index_pages.py`) | `started_at`, `completed_at`, `load_seconds`, `index_seconds`, `total_wall_seconds`, `sec_per_page`, `pages_per_min`, `load_vram_mb`, `peak_vram_mb`, `avg_vectors_per_page`, `index_disk_mb`, `index_ram_mb`, per-PDF `index_minutes` |
| **6** | `results/<run>_eval.json` & `.csv` (`src/evaluation/benchmark.py`) | `started_at`, `completed_at`, `retriever_load_seconds`, `total_retrieval_seconds`, `total_vlm_seconds`, `total_benchmark_seconds`, min/avg/max retrieval & VLM latency, `avg_end_to_end_seconds`, `Hit@1/3/5`, `MRR`, `out_of_scope_refusal_rate`, full `by_category` breakdown |
| **7** | `vision-first-findings.md` + `docs/POC3_ADVISOR_REPORT.md` | Synthesized end-to-end timeline, hardware ceiling table, accuracy scorecard, failure modes, and Go/No-Go verdict |

### 3.2 Standard 5-Section Step Report Format (`docs/reports/step-0X-*.md`)

Every step report uses the exact same 5 sections so Step 7 can copy verified tables directly with zero rework:

1. **Header & Timing Summary:** Step number, date, owner, status, start/end timestamps, wall-clock duration, and primary command/artifact.
2. **Clear Purpose of This Step:** 1–2 sentences explaining *why* we run this step and what question it answers for the PoC.
3. **How This Step Was Processed:** Exact command(s) run and the numbered workflow executed.
4. **Measured Benchmarks & Metrics:** Clean summary tables pasted directly from the step's JSON/CSV outputs (`audit_seconds`, `render_seconds`, VRAM, `sec_per_page`, Hit@k, VLM latency, accuracy).
5. **Key Findings & Handoff to Next Step:** Short takeaways, any issues or edge cases observed, and exact readiness check for the next step.
