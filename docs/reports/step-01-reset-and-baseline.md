# Step 1 Report — Workspace Reset & Clean Baseline

| Field | Details |
| :--- | :--- |
| **Step** | Step 1 of 7 — Reset Old Dataset & Reports |
| **Date** | 2026-12-08 |
| **Owner** | Tiek Chhunhour (Story 3 / Pair C — `SCRUM-197`) |
| **Status** | Complete — Ready for New PDF Dataset Upload |

### Timing & Execution Summary

| Metric | Recorded Value |
| :--- | :--- |
| **Date** | 2026-12-08 |
| **Started / Completed** | 11:14 – 11:16 (+07:00) *(~2 min cleanup & verification)* |
| **Verification Checks** | `ruff check src tests` (`All checks passed!`), `nvidia-smi` (`RTX 3050 Laptop GPU, 4096 MiB`) |
| **Baseline Readiness** | `data/pdfs/` empty (`.gitkeep`), stale indexes/pages/reports removed |

---

## 1. Clear Purpose of This Step

Ensure **experimental hygiene and reproducibility** before testing a new financial PDF dataset. Deleting all previous PDFs, rendered page PNGs, multi-vector indexes, questions, and draft reports guarantees that **zero stale metrics, cached embeddings, or mismatched page IDs** from the earlier 812-page run can contaminate our new advisor-facing PoC evaluation, while preserving all verified pipeline engineering fixes in `src/` and `tests/`.

---

## 2. Actions Executed

### 2.1 Removed Previous Dataset & Run Artifacts
| Artifact Removed | What Was Deleted | Why |
| :--- | :--- | :--- |
| `data/pdfs/*.pdf` | 8 old financial PDFs (6 born-digital annual reports + 2 scanned filings) | Clear corpus folder for the new dataset |
| `data/pages/` | 812 rendered PNGs + `manifest.json` | Prevent stale page images or page-ID collisions |
| `data/index/` | `colqwen2_4bit/`, `colqwen2_fp16_probe/`, `smoke_colqwen2_4bit/` | Prevent stale embeddings/metrics from mixing with new runs |
| `data/questions.json` | 24 old benchmark questions tied to the previous PDFs | Will be rebuilt and verified against the new corpus in Step 4 |
| `docs/POC3_WORK_REPORT.md` | Previous draft report | Replaced by step-by-step reports under `docs/reports/` + final advisor report |
| `vision-first-findings.md` | Reset to clean template (`commit 24db675`) | Clean slate for new verified tables and Go/No-Go verdict |

### 2.2 Preserved Pipeline Code & Fixes
All hardened pipeline code remains intact:
- **`src/core/model_loader.py`** — Windows `use_kernels=False` guard (prevents Linux-only `triton`/`liger-kernels` crash) and `unload_retriever()` for 4 GB VRAM handoff.
- **`src/indexing/index_pages.py`** — Checkpoint/resume (`--resume`, every 50 pages) and per-PDF telemetry (`minutes/PDF`, VRAM, vectors/page).
- **`src/qa/vlm.py`** — Page image downscaling (`vlm_max_image_side=768`) to prevent local VLM OOM, plus `trust_env=False` so local Ollama (`http://localhost:11434/v1`) bypasses system proxy settings.
- **`src/evaluation/benchmark.py`** — Two-phase retrieval-then-VLM execution with Hit@1/3/5, MRR, and out-of-scope `NOT_COVERED` refusal tracking.
- **`tests/test_pipeline.py`** — 6 CPU-only unit tests verifying rendering, MaxSim scoring, checkpoint/resume, benchmark aggregation, and VLM image encoding.

---

## 3. Clean State & Environment Verification

- **Files remaining inside `data/`:**
  - `data/pdfs/.gitkeep` *(empty folder, ready for new PDFs)*
  - `data/questions.template.json` *(schema template for Step 4)*
- **Code quality check (`ruff check src tests`):** `All checks passed!`
- **Detected GPU (`nvidia-smi`):** `NVIDIA GeForce RTX 3050 Laptop GPU` · `4096 MiB` VRAM · Driver `610.78`

---

## 4. Next Step (Step 2 — Audit New PDF Corpus)

**Action needed from you:** Copy your new financial PDFs into `data/pdfs/` and let me know when they are ready.

Once uploaded, Step 2 will inspect every PDF (page counts, file sizes, born-digital vs. zero-text scanned pages) and verify edge-case coverage against `docs/POC_PLAN.md` before rendering.
