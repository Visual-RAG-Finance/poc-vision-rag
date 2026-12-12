# Evidence Bundle — Pair C Shared Benchmark (`2026-12-08_colqwen2_4bit`)

> **Purpose:** Independent review package for Story 3 / Pair C's existing shared benchmark run (`7` PDFs, `450` pages, `Q01–Q24`) reported in `docs/reports/step-06-retrieval-and-vlm-benchmark.md` and `vision-first-findings.md`.
>
> **Integrity Notice:** This PR publishes verbatim, unmodified copies of the original `2026-12-08` outputs (`results/` and `data/` originals were preserved untouched). **No models were executed, no raw VLM answers were edited, and no benchmark code was changed.**

---

## Provenance Legend

Throughout this document, every statement is tagged by provenance:

- **`[Run-time record]`** — Recorded directly in a `2026-12-08` JSON/CSV artifact or Step 1–6 report written on `2026-12-08`.
- **`[Checked today]`** — Verified read-only on `2026-12-12` against the preserved workspace files, git history, or local host/cache metadata.
- **`[Unknown]`** — Historical run-time detail not logged on `2026-12-08` and not recoverable without re-running or obtaining external notes.

---

## 1. Files Included in This Evidence Bundle

All 11 original run artifacts below are **byte-for-byte identical copies** (verified via SHA-256 on `2026-12-12`) of the preserved originals. Large binary artifacts (`data/pages/*.png`, `data/index/*/embeddings.pt`, `.env`, model weights) are intentionally excluded per `.gitignore` and `AGENTS.md`.

### 1.1 Verbatim Copies of Original `2026-12-08` Artifacts

| Evidence Path | Original Local Path (Preserved) | Original File Mtime (`+07:00`) | Bytes | SHA-256 (`[Checked today]`) | Role |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `colqwen2_4bit_eval.json` | `results/colqwen2_4bit_eval.json` | `2026-12-08 15:09:31` | 33,024 | `dc8e1fe03f16378d2f0117a89a0779e4e0e1a36e04f0a73c9ad18677d5ea8a66` | **Primary Step 6 benchmark output:** all 24 records (`Q01–Q24`), ranked top-5 `top_k_page_ids`, `top_1_score`, per-question metrics/timings, raw `vlm_answer` (incl. failures & refusals), `expected_answer`, and aggregate `summary`. |
| `colqwen2_4bit_eval.csv` | `results/colqwen2_4bit_eval.csv` | `2026-12-08 15:09:31` | 19,618 | `6dc44c371702e97eb12dbcc77b8e3d0554258e3c4386a3c19cf4885c699872fe` | **Primary Step 6 tabular export:** all 24 rows matching `colqwen2_4bit_eval.json`. |
| `indexing/colqwen2_4bit_metrics.json` | `data/index/colqwen2_4bit/metrics.json` | `2026-12-08 13:59:37` | 3,146 | `168dae2efc419c5db481e14d62ef88e10abbf41268af003dd15a3de87dcc6981` | **Step 5 full 4-bit GPU indexing telemetry:** 450/450 pages, load/peak VRAM, wall/index time, vector counts, disk/RAM footprint, per-PDF breakdown. |
| `indexing/colqwen2_fp16_probe_metrics.json` | `data/index/colqwen2_fp16_probe/metrics.json` | `2026-12-08 14:07:01` | 1,362 | `eff40407df7070e7e73e0b0fe71494dcb559b6f70926c1973b03ecbb7f4e5df8` | **Step 5 FP16 VRAM ceiling probe:** 20-page RTX 3050 FP16 overflow telemetry. |
| `indexing/colqwen2_cpu_bf16_apple4p_metrics.json` | `data/index/colqwen2_cpu_bf16_apple4p/metrics.json` | `2026-12-08 14:30:09` | 1,120 | `275b63ada3eaf4bbe3ec3e9d42eaed36e4d932d734368aede404a6ae530817d7` | **Tier C CPU BF16 indexing probe:** 4-page Apple Q4 probe from teammate Saoly's CPU laptop. |
| `supporting/step2_corpus_audit.json` | `results/step2_corpus_audit.json` | `2026-12-08 12:25:16` | 4,304 | `9c701192902ab9f0c197e11ea8ed5a799d3dd3a614c87e2af67d3f9ca0ba8436` | **Step 2 corpus audit:** 7 PDFs, 450 pages, embedded-text vs. image-only & landscape page counts. |
| `supporting/manifest_pages_150dpi.json` | `data/pages/manifest.json` | `2026-12-08 13:18:04` | 175,698 | `a8903dfd4a95ea7d3300666e0d6609ede63d9345af2d3f6e1f09efb1b23fbd14` | **Step 3 page rendering telemetry & manifest:** `150 DPI`, `40.50s`, `142.13 MB` PNG disk footprint, per-PDF timing, and metadata/dimensions for all 450 `page_id`s. |
| `supporting/step4_questions_validation.json` | `results/step4_questions_validation.json` | `2026-12-08 14:57:57` | 1,191 | `720a2a5b6fd716ae3f92a448b0e7ee1f005e1c825ea43d1570fb58d07eaae0f0` | **Step 4 question validation:** schema & manifest coverage check (`0` errors across 24 Qs & 450 pages). |
| `supporting/step5_sanity_retrieval.json` | `results/step5_sanity_retrieval.json` | `2026-12-08 14:08:18` | 4,800 | `0b1bfc63cc4679440fec7f314ba0ab278401cd24619bf0b734e25316fc7f9796` | **Step 5 sanity retrieval:** 4-query `MaxSim` check with ranks 1–3 scores & page IDs. |
| `supporting/vlm_smoke_new_dataset.json` | `results/vlm_smoke_new_dataset.json` | `2026-12-08 14:30:09` | 1,524 | `71042d32419d6081fcf88e920a5a7b6ff1cf14da9b321d35092e6ca88816b96b` | **Tier C CPU VLM smoke test:** 4-question (`Q08, Q09, Q14, Q21`) 1-image CPU reference run. |
| `supporting/questions_snapshot.json` | `data/questions.json` | `2026-12-08 14:57:50` | 12,852 | `0c47506d080a489adb0d9e63a9b4e3633adc479ed08a93116c760c9bc56a6471` | **Shared 24-question file snapshot:** matches commit `b102fee` byte-for-byte. |

### 1.2 Today-Generated Review Files (`2026-12-12`)

| Evidence Path | Provenance | Role |
| :--- | :---: | :--- |
| `README.md` | `[Checked today]` | This audit & provenance document. |
| `verification_checks_2026-12-12.json` | `[Checked today]` | Read-only validation output verifying file parsing, SHA-256 parity, ID completeness, shared-question parity, manifest validity, and recomputed metrics. |

### 1.3 Availability of Grading Ledger, Per-Rank Scores, Selected VLM Pages, and Execution Logs

- **Original Grading Ledger:** **No standalone grading ledger file (`.csv`/`.json`/`.xlsx`) was saved at run time.** Pair C's manual per-question grading verdicts (`Correct` / `Partial` / `Wrong` / `Refused` / `Hallucinated`) and root-cause notes were recorded directly in Section 3.2 of `docs/reports/step-06-retrieval-and-vlm-benchmark.md` (committed in `586a910` at `2026-12-08 16:08:38 +07:00`). Those self-reported grades are kept strictly separate from automated metrics below so independent reviewers can re-grade directly from raw `vlm_answer` strings in `colqwen2_4bit_eval.json`.
- **Saved Ranked Page IDs & Scores:** `colqwen2_4bit_eval.json` saves all 5 ranked `top_k_page_ids` and `top_1_score` for all 24 questions (`[Run-time record]`). **Per-rank MaxSim scores for ranks 2–5 were NOT serialized** by `src/evaluation/benchmark.py` (`[Unknown]`).
- **Selected VLM Pages:** `colqwen2_4bit_eval.json` does **not** serialize an explicit `selected_vlm_page_ids` field or `vlm_top_k` setting (`[Unknown]` in JSON itself). Per `docs/reports/step-06-retrieval-and-vlm-benchmark.md` (`[Run-time record]`), `--vlm-top-k 3` was passed, and `src/evaluation/benchmark.py` (line 241) deterministically slices `hits[:vlm_top_k]` — i.e., `top_k_page_ids[:3]` for each row.
- **Raw Terminal Execution Logs:** **None saved to disk (`[Unknown]`).** No `.log` or stdout/stderr transcript files exist for Steps 2–6; only the structured JSON/CSV outputs and `docs/reports/step-01..06*.md` exist.

---

## 2. Execution Commands, Code Commit & Working-Tree State

### 2.1 Execution Commands (`[Run-time record]` from `docs/reports/step-02..06*.md`)

| Step | Run Window (`2026-12-08`, `+07:00`) | Recorded Command |
| :---: | :--- | :--- |
| Step 2 | `12:25:12` → `12:25:16` | `.\.venv\Scripts\python.exe -m src.indexing.audit_corpus` |
| Step 3 | `13:17:24` → `13:18:04` | `.\.venv\Scripts\python.exe -m src.indexing.render_pages --dpi 150` |
| Step 5a | `13:42:09` → `13:59:37` | `.\.venv\Scripts\python.exe -m src.indexing.index_pages --model colqwen2 --quant 4bit --batch-size 1 --run-name colqwen2_4bit --resume` |
| Step 5b | `14:00:03` → `14:07:01` | `.\.venv\Scripts\python.exe -m src.indexing.index_pages --model colqwen2 --quant fp16 --batch-size 1 --max-pages 20 --run-name colqwen2_fp16_probe` |
| Step 5c | `14:07:34` → `14:08:18` | Ad-hoc 4-query `MaxSim` sanity retrieval script (exact CLI invocation `[Unknown]`; output in `supporting/step5_sanity_retrieval.json`) |
| Step 4 | `14:57:50` → `14:57:57` | `git checkout HEAD -- data/questions.json` followed by `.\.venv\Scripts\python.exe -m src.evaluation.validate_questions` |
| **Step 6** | **`15:00:38` → `15:09:31`** | **`.\.venv\Scripts\python.exe -m src.evaluation.benchmark --run-name colqwen2_4bit --top-k 5 --ask-vlm --vlm-top-k 3 --vlm-max-image-side 768`** |

### 2.2 Actual Code Commit & Working-Tree State During the Run

- **Checked-out `HEAD` commit during Steps 2–6 (`[Checked today]` from git commit timestamps vs. JSON `started_at`/`completed_at`):**
  - `8dbc027d62e1a39e095c25f5e0cb0b5109f99ee7` (`2026-12-08 12:15:57 +07:00`, `Merge branch 'main' of https://github.com/Visual-RAG-Finance/poc-vision-rag`), merging:
    - `a3cfdc9f6e5935852e8a91d9b44c0803038b8dc0` (`2026-12-08 12:13:20 +07:00` — pipeline instrumentation & clean reset), and
    - `b102fee760c196bfacbdc41ed097393db578c714` (`2026-12-08 11:34:45 +07:00` — shared 7-PDF corpus & 24 verified questions).
  - Subsequent commits on `main`:
    - `586a9101b9ddc15d0b974ef36fdab490d3fc2e9d` (`2026-12-08 16:08:38 +07:00` — committed step reports, advisor report, `validate_questions.py`, `audit_corpus.py` updates, and tests).
    - `03e58ac1307c24c16d2b885009fddc3be051cfa2` (`2026-12-08 16:18:54 +07:00` — replaced Windows `file:///` links in markdown reports with relative GitHub links; current `origin/main`).
- **Working-tree state at Step 6 run time (`15:00:38–15:09:31`):**
  - **Dirty (uncommitted non-benchmark additions were present):** File modification times (`[Checked today]`) show `src/indexing/audit_corpus.py` (`12:24:51`), `tests/test_pipeline.py` (`13:34:38`), `src/evaluation/validate_questions.py` (`13:37:12`), and draft reports `docs/reports/step-02..05*.md` were created/edited on disk before being committed in `586a910`.
  - **Benchmark/indexing/retrieval/VLM execution code parity (`[Checked today]`):** `git diff --stat 8dbc027..03e58ac -- src data` shows **only two files changed** (`src/indexing/audit_corpus.py` and `src/evaluation/validate_questions.py`). All core execution modules (`src/core/config.py`, `src/core/model_loader.py`, `src/indexing/render_pages.py`, `src/indexing/index_pages.py`, `src/retrieval/retriever.py`, `src/qa/vlm.py`, `src/evaluation/benchmark.py`), `data/questions.json`, and all 7 PDFs in `data/pdfs/` are **100% identical across `8dbc027`, `586a910`, and `03e58ac`**.
  - **Exact `.env` and shell environment at run time:** `[Unknown]` from run-time JSON (not logged). Checked today on disk: `.env` has mtime `2026-12-06 23:31:00` (prior to the run) and sets only `COLQWEN2_MODEL_ID=vidore/colqwen2-v1.0`, `COLPALI_MODEL_ID=vidore/colpali-v1.3`, `RENDER_DPI=150`, `OLLAMA_BASE_URL=http://localhost:11434/v1`, `OLLAMA_VLM_MODEL=qwen2.5vl:3b`.

---

## 3. Corpus Identity (7 PDFs, 450 Pages) & Shared Questions Identity

### 3.1 Seven Shared Financial PDFs

All 7 PDFs were verified on `2026-12-12` (`[Checked today]`) using `PyMuPDF` and SHA-256. Every file's SHA-256 hash and byte size match its Git LFS pointer in commit `b102fee` (`[Checked today]`), and every page count matches `step2_corpus_audit.json`, `manifest_pages_150dpi.json`, and `colqwen2_4bit_metrics.json` (`[Run-time record]`).

| # | Filename | `doc_id` | Pages | Bytes | SHA-256 (`[Checked today]` = Git LFS `b102fee`) | Corpus Role (`step2_corpus_audit.json`) |
| :-: | :--- | :--- | ---: | ---: | :--- | :--- |
| 1 | `2024-Annual-Comprehensive-Financial-Report.pdf` | `2024-Annual-Comprehensive-Financial-Report` | 136 | 4,226,917 | `951fa11812f5b69b502ad905c559395c76aee110a3b3fe2e35157c32506f6341` | Born-digital (135 text, 1 image-only, 7 landscape) |
| 2 | `2025032701037.pdf` | `2025032701037` | 71 | 296,731 | `baed587307e00089d058c8f83e21e3482be415385c11b194bf6937a7638e92b7` | Born-digital HKEX filing (71 text) |
| 3 | `Annual-Audit-Report-2023-2024.pdf` | `Annual-Audit-Report-2023-2024` | 21 | 7,196,339 | `3d9e2a59bf6f10b3cbd150a2bd34e3212455a57bd65cf4960cbfaea16bfffc76` | Pure zero-text CamScanner scan (0 text, 21 image-only, 9 landscape) |
| 4 | `FY24_Q4_Consolidated_Financial_Statements.pdf` | `FY24_Q4_Consolidated_Financial_Statements` | 4 | 4,919,216 | `af9646018330484238d357f1168ae74194fd768f4ea9921e4b2828c88309320c` | Born-digital Apple Q4 statements (4 text, 1 landscape) |
| 5 | `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4` | 35 | 2,088,220 | `32bf1cd224fbeaf3eeb4cef040d68cf219178cc1b2f29fb799c22241e790ad43` | Born-digital investor deck (35 text, 35 landscape, 27 w/ images) |
| 6 | `MSCI 2024 Annual Report.pdf` | `MSCI 2024 Annual Report` | 128 | 2,724,794 | `bd7b5112b56b0215279e10fb672e43980e2f6f1c65f00c133ab0081992d1a2b3` | Born-digital annual report (126 text, 2 image-only) |
| 7 | `P1648071cc8a050af18c651fbf05a712e93.pdf` | `P1648071cc8a050af18c651fbf05a712e93` | 55 | 30,648,272 | `a484412a657a75b09fa44ab6cd987cdc76b3ad5b8c332a136ea27213ee5aa332` | Image-heavy noisy-OCR scan (55/55 pages w/ images; 50 noisy OCR, 5 image-only) |
| — | **Total** | **7 PDFs** | **450** | **52,100,489** (`49.68 MiB`) | Verified 7/7 against Git LFS `b102fee` | 421 text pages / 29 image-only pages / 52 landscape pages |

### 3.2 Shared Question File Identity

- **Path:** `data/questions.json` (verbatim snapshot copied to `supporting/questions_snapshot.json`).
- **Git provenance (`[Checked today]`):** Committed in `b102fee760c196bfacbdc41ed097393db578c714` (`2026-12-08 11:34:45 +07:00`, author `thangsaoly`); unchanged in `8dbc027`, `586a910`, and `03e58ac`.
- **File size & SHA-256 (`[Checked today]`):** `12,852` bytes · `0c47506d080a489adb0d9e63a9b4e3633adc479ed08a93116c760c9bc56a6471`.
- **Composition (`[Run-time record]` in `step4_questions_validation.json` & `[Checked today]`):** `24` questions (`Q01–Q24`): `20` answerable (`digital_prose`: 4, `complex_table`: 4, `visual_chart`: 5, `scanned_page`: 4, `calculation`: 3) + `4` out-of-scope (`out_of_scope`: 4), covering `7 / 7` PDFs.

---

## 4. Models, Quantization, Image Sizing, Retrieval, VLM Settings & Hardware

| Parameter | Recorded / Verified Value | Provenance & Notes |
| :--- | :--- | :--- |
| **Retriever Model** | `vidore/colqwen2-v1.0` (`colqwen2`) | `[Run-time record]` (`colqwen2_4bit_eval.json`, `colqwen2_4bit_metrics.json`). Local HF cache snapshot commits (`[Checked today]`, mtime `2026-12-03`): `vidore/colqwen2-v1.0` = `2b6ac8fb37f46a49e4841e599583d00ae8a20117`, `vidore/colqwen2-base` = `9fe8a713422a7cb4ef79ca77a09b381ee2243101`. |
| **Retriever Quantization (Primary)** | `4bit` (`bitsandbytes` NF4, double quant, `torch.float16` compute, `use_kernels=False`, `device_map="auto"`, `batch_size=1`) | `[Run-time record]` (`quant="4bit"`, `batch_size=1` in `metrics.json`) + `src/core/model_loader.py` at `8dbc027`. |
| **Retriever Quantization (Probes)** | FP16 GPU (`20` pages, `torch.float16`) · BF16 CPU (`4` pages, `torch.bfloat16`) | `[Run-time record]` (`colqwen2_fp16_probe_metrics.json`, `colqwen2_cpu_bf16_apple4p_metrics.json`). |
| **Rendered Page Image Size** | `150 DPI`, `max_image_side=null` (native aspect ratio; `1238×1613` to `1755×1240` px PNGs) | `[Run-time record]` (`manifest_pages_150dpi.json`). |
| **Embedding Storage Format** | `339,142` vectors (`753.6` avg/page), `128-dim`, saved as CPU `float16` in `embeddings.pt` | `[Run-time record]` (`colqwen2_4bit_metrics.json`, `src/indexing/index_pages.py`). |
| **Retrieval Scoring & Depth** | ColBERT `MaxSim` (CPU `float32`), `--top-k 5` | `[Run-time record]` (`step-06` report, `top_k_page_ids` len=5 on all 24 rows, `src/retrieval/retriever.py`). |
| **VLM Pages Passed** | `--vlm-top-k 3` → `top_k_page_ids[:3]` | `[Run-time record]` in `step-06` report + `src/evaluation/benchmark.py` L241. **Not explicitly serialized in `colqwen2_4bit_eval.json`.** |
| **VLM Model & Endpoint** | Local Ollama `qwen2.5vl:3b` at `http://localhost:11434/v1/chat/completions` | `[Run-time record]` (`step-06` report, `src/core/config.py`, `src/qa/vlm.py`). Local Ollama manifest (`[Checked today]`, mtime `2026-12-03`): GGUF `qwen25vl` `3.8B`, `file_type: Q4_K_M`, model layer `sha256:e9758e589d443f653821b7be9bb9092c1bf7434522b70ec6e83591b1320fdb4d` (`3,200,614,720` bytes). Exact Ollama server build running on `2026-12-08`: `[Unknown]` (client checked today is `0.40.15`). |
| **VLM Image Preprocessing** | `--vlm-max-image-side 768` → RGB `PIL.Image.thumbnail((768, 768), LANCZOS)`, JPEG `quality=88` base64 data URL | `[Run-time record]` (`step-06` report) + `src/qa/vlm.py` L28–52 (`8dbc027`). **Not explicitly serialized in `colqwen2_4bit_eval.json`.** |
| **VLM Sampling & Prompt** | `temperature=0.0`, `GROUNDED_SYSTEM_PROMPT` (`NOT_COVERED` rule), HTTP timeout `180.0s`; `seed` / `num_ctx` / `max_tokens` unset (Ollama defaults) | Code at `8dbc027` (`src/qa/vlm.py` L16–25, L84–95). Effective Ollama default `num_ctx` / `seed`: `[Unknown]`. |
| **Primary Hardware (Tier B — Chhunhour)** | GPU: `NVIDIA GeForce RTX 3050 Laptop GPU` (`4,095.5 MiB` VRAM), Driver `610.78`; OS/CPU/RAM checked today on same host: Windows 11 Home Single Language (`10.0.26300`), Intel Core i7-12650H (10C/16T), `16,868,970,496` bytes (~15.71 GiB) RAM | GPU name & `4,095.5 MiB`: `[Run-time record]` (`metrics.json`); Driver `610.78`: `[Run-time record]` (`step-01`). OS build, CPU, RAM, Python `3.12.8`, and `.venv` packages (`torch==2.6.0+cu124`, `transformers==5.26.0`, `colpali-engine==0.3.18`, `bitsandbytes==0.50.2`, `pymupdf==2.2`, `pillow==13.0.0`, `httpx==0.29.0`): `[Checked today]`. |
| **Secondary Hardware (Tier C — Saoly CPU probes)** | `"gpu_name": "CPU"` (`Ubuntu Linux, CPU-only`) | `[Run-time record]` (`colqwen2_cpu_bf16_apple4p_metrics.json`, `vision-first-findings.md`). Exact CPU model, core count, RAM, OS version, Ollama version, and run timestamps: **`[Unknown]`**. |

---

## 5. Measurement Traceability (Timing, Memory & Storage)

Every quantitative claim in `docs/reports/step-02..06*.md`, `docs/POC3_ADVISOR_REPORT.md`, and `vision-first-findings.md` maps to the following supporting files:

| Measurement Category | Reported Value(s) | Supporting Evidence File & Keys | Provenance / Gaps |
| :--- | :--- | :--- | :--- |
| **Corpus audit timing & page stats** | `4.224s` · 7 PDFs · 450 pages · `49.68 MB` | `supporting/step2_corpus_audit.json` (`audit_seconds`, `num_pdfs`, `total_pages`, `total_size_mb`, `per_pdf`) | `[Run-time record]` |
| **150 DPI PNG render timing & disk size** | `40.50s` (`0.090 s/p`, `11.11 p/s`) · `142.13 MB` PNGs | `supporting/manifest_pages_150dpi.json` (`render_seconds`, `sec_per_page`, `pages_per_sec`, `png_disk_mb`, `per_pdf`) | `[Run-time record]` |
| **Question validation timing** | `0.019s` (`0` errors, 24 Qs, 7/7 PDFs) | `supporting/step4_questions_validation.json` (`validation_seconds`, `errors`, `counts_by_category`, `counts_by_doc`) | `[Run-time record]` |
| **4-bit GPU indexing timing (450p)** | `45.89s` load · `1,001.22s` (`16.69 min`) index · `1,047.11s` wall · `2.225 s/p` (`26.97 p/m`) | `indexing/colqwen2_4bit_metrics.json` (`load_seconds`, `index_seconds`, `total_wall_seconds`, `index_minutes`, `sec_per_page`, `pages_per_min`, `per_pdf`) | `[Run-time record]` |
| **4-bit GPU indexing VRAM** | Load `1,954.05 / 2,178.00 MiB` · Peak `2,717.80 / 2,926.00 MiB` (alloc/res) · `oom_error: null` | `indexing/colqwen2_4bit_metrics.json` (`load_vram_mb`, `peak_vram_mb`, `oom_error`) | `[Run-time record]` (`torch.cuda` stats) |
| **4-bit index storage & vector count** | `339,142` vectors (`753.6`/p, `128-dim`) · `83.02 MB` disk · `82.80 MB` RAM | `indexing/colqwen2_4bit_metrics.json` (`total_vectors`, `avg_vectors_per_page`, `vector_dim`, `index_disk_mb`, `index_ram_mb`); `embeddings.pt` verified `87,055,872` bytes (`83.02 MiB`) `[Checked today]` | `[Run-time record]` + `[Checked today]` |
| **FP16 GPU VRAM probe (20p)** | Load `4,285.22 / 4,488.00 MiB` · Peak `4,714.56 / 4,970.00 MiB` · `19.502 s/p` (`390.03s` index, `416.91s` wall) | `indexing/colqwen2_fp16_probe_metrics.json` (`load_vram_mb`, `peak_vram_mb`, `sec_per_page`, `index_seconds`, `total_wall_seconds`) | `[Run-time record]` (450p time `~2.44 hrs` is a linear projection) |
| **CPU BF16 indexing probe (4p)** | `41.18s` load · `551.83s` (`9.20 min`) index · `137.956 s/p` (`0.43 p/m`) · `0.74 MB` | `indexing/colqwen2_cpu_bf16_apple4p_metrics.json` (`load_seconds`, `index_seconds`, `sec_per_page`, `pages_per_min`, `index_disk_mb`) | `[Run-time record]` (timestamps & CPU RAM `[Unknown]`; 450p time `~17.24 hrs` is projected) |
| **Step 6 benchmark wall & phase timing** | `533.39s` total · `44.38s` load · `30.98s` retrieval (`1.291s/q` avg) · `457.41s` VLM phase (`18.830s/q` avg) · `20.121s/q` E2E avg | `colqwen2_4bit_eval.json` (`summary` timing fields + per-row `retrieval_seconds`, `vlm_seconds`) | `[Run-time record]` (note: row `vlm_seconds` sum is `451.915s`; `457.41s` includes ~`5.50s` client-side image resize/JPEG encode) |
| **CPU VLM smoke timing (1 image/query)** | `67.671s – 86.489s` across `Q08, Q09, Q14, Q21` | `supporting/vlm_smoke_new_dataset.json` (`vlm_seconds`) | `[Run-time record]` (run timestamp & host specs `[Unknown]`) |
| **Phase 2 VLM peak GPU VRAM & host system RAM** | Not measured | *No supporting file* | **`[Unknown]`** — `benchmark.py` did not poll `nvidia-smi` or `psutil` during Ollama Phase 2 |

---

## 6. Lightweight Verification Checks (`2026-12-12`, Read-Only)

Full machine-readable check output is saved in `verification_checks_2026-12-12.json` (`[Checked today]`).

### 6.1 Structural & Data Integrity Checks

- **File validity & original parity:** **PASS** — All 11 copied JSON/CSV files parse cleanly and match preserved originals byte-for-byte (`11/11` SHA-256 identical).
- **Question ID completeness:** **PASS** — Exactly `24` rows (`Q01–Q24`) in `questions_snapshot.json`, `colqwen2_4bit_eval.json`, and `colqwen2_4bit_eval.csv`; `0` missing IDs, `0` duplicate IDs, identical order across all three files.
- **Shared question parity (`data/questions.json`, commit `b102fee`):** **PASS** — `0` mismatches in `id`, `category`, `question`, `expected_answer`, or `set(expected_page_ids)`. *(Minor formatting note: `benchmark.py` sorts `expected_page_ids` lexicographically, so `Q16` appears as `["...::p10", "...::p9"]` in `eval.json`/`.csv` vs. `["...::p9", "...::p10"]` in `questions.json`.)*
- **JSON vs. CSV parity:** **PASS** — `0` field mismatches across all 24 rows × 16 columns (including exact raw `vlm_answer` strings).
- **Manifest & corpus parity:** **PASS** — All `expected_page_ids` and all `120` ranked `top_k_page_ids` (`5` per question × `24` questions) exist in `supporting/manifest_pages_150dpi.json` (`450` pages across `7` PDFs, matching PDFs on disk, Step 2 audit, and Step 5 index metrics).

### 6.2 Strictly Separated Metric Summary

> Retrieval metrics, automated refusals, Pair C self-reported strict QA, and Pair C self-reported partial answers are reported in **separate tables** below and never blended.

#### A. Retrieval Performance (Automated, Recomputed from Saved Rows — Answerable `Q01–Q20`, `n = 20`)

| Metric | Recomputed (`[Checked today]`) | Reported in `eval.json` (`[Run-time record]`) | Exact Count / Breakdown |
| :--- | :---: | :---: | :--- |
| **Hit@1** | `0.9000` (`90.0%`) | `0.9` | `18 / 20` (missed Rank #1: `Q15` at #2, `Q19` miss) |
| **Hit@3** | `0.9500` (`95.0%`) | `0.95` | `19 / 20` (missed Top-3: `Q19`) |
| **Hit@5** | `0.9500` (`95.0%`) | `0.95` | `19 / 20` (missed Top-5: `Q19`) |
| **Avg Recall@5** | `0.9250` (`92.5%`) | `0.925` | `18.5 / 20` (`Q02` = `0.5` [1 of 2 pages], `Q19` = `0.0`, other 18 = `1.0`) |
| **MRR** | `0.9250` | `0.925` | `(18 × 1.0 + 1 × 0.5 + 1 × 0.0) / 20` |

*Row-level retrieval mismatches vs. `colqwen2_4bit_eval.json`: `0`.*

#### B. Automated `NOT_COVERED` Refusal Counts (Strictly Separated: Out-of-Scope vs. Answerable)

| Subset | Count | Rate | Question IDs | Interpretation |
| :--- | :---: | :---: | :--- | :--- |
| **Out-of-Scope (`Q21–Q24`, `n = 4`) — Refused (`NOT_COVERED`)** | **3 / 4** | **75.0%** | `Q21, Q22, Q23` | Correct OOS refusal (matches `summary.out_of_scope_refusal_rate = 0.75`) |
| **Out-of-Scope (`Q21–Q24`, `n = 4`) — Non-Refusal** | **1 / 4** | **25.0%** | `Q24` | Failed near-miss year trap (returned FY2024 `12.08%` for asked FY2025) |
| **Answerable (`Q01–Q20`, `n = 20`) — False `NOT_COVERED` despite Hit@3** | **7 / 20** | **35.0%** | `Q05, Q07, Q08, Q12, Q16, Q17, Q20` | Target page was in `top_k_page_ids[:3]`, yet VLM replied `NOT_COVERED` |
| **Answerable (`Q01–Q20`, `n = 20`) — `NOT_COVERED` after Retrieval Miss** | **1 / 20** | **5.0%** | `Q19` | Target page absent from Top-5 (`hit_at_5 = 0`); VLM replied `NOT_COVERED` |
| **Answerable (`Q01–Q20`, `n = 20`) — Non-Refusal Answers Produced** | **12 / 20** | **60.0%** | `Q01–Q04, Q06, Q09–Q11, Q13–Q15, Q18` | Substantive VLM text outputs subject to QA grading |

#### C. Pair C Self-Reported Manual QA Grades (`docs/reports/step-06-retrieval-and-vlm-benchmark.md` §3.2 — Awaiting Independent Re-Grading)

> **Important:** The counts below reflect **Pair C's own manual grading** from `step-06-retrieval-and-vlm-benchmark.md` §3.2 (commit `586a910`), NOT independent re-grading. Reviewers should grade the raw `vlm_answer` fields in `colqwen2_4bit_eval.json` under the shared Pair A/B/C rubric.

| Bucket (Answerable `Q01–Q20`, `n = 20`) | Count | Rate | Question IDs |
| :--- | :---: | :---: | :--- |
| **Strict Correct** | **6 / 20** | **30.0%** | `Q01, Q02, Q04, Q06, Q10, Q15` |
| **Partial** *(separate from Strict Correct)* | **4 / 20** | **20.0%** | `Q03, Q09, Q13, Q14` |
| **Wrong — Substantive Reading/Math Error** | **2 / 20** | **10.0%** | `Q11, Q18` |
| **Wrong — `NOT_COVERED` Refusal** *(7 false + 1 retrieval miss)* | **8 / 20** | **40.0%** | `Q05, Q07, Q08, Q12, Q16, Q17, Q19, Q20` |

*(Out-of-scope `Q21–Q24` are kept separate in Table B above: `3/4` refused, `1/4` hallucinated on `Q24`.)*

---

## 7. Remaining Gaps & Smallest Recovery Steps

Per instructions, no models were re-run for this PR. If independent reviewers require any missing historical fields below, here is the smallest recovery step for each gap:

| # | Missing Evidence / Gap | Impact on Review | Smallest Recovery Step (Only If Requested) |
| :-: | :--- | :--- | :--- |
| 1 | **Ranks 2–5 MaxSim scores** not saved in `colqwen2_4bit_eval.json` (only `top_1_score` + all 5 `top_k_page_ids` saved). | Reviewers can verify rankings, Hit@k, Recall@5, and MRR, but cannot inspect score margins between ranks 1–5. | Run a **retrieval-only** pass (`--top-k 5` without `--ask-vlm`, ~`75s` total on RTX 3050 using the preserved `data/index/colqwen2_4bit/embeddings.pt`) after adding `top_k_scores` logging to a separate diagnostic script — without touching the original `2026-12-08` eval files. |
| 2 | **`selected_vlm_page_ids`, `vlm_model`, `vlm_top_k`, `vlm_max_image_side`, and Ollama model digest** not serialized inside `colqwen2_4bit_eval.json`. | Inferred from `step-06` CLI command + `src/evaluation/benchmark.py` (`hits[:vlm_top_k]`) and local cache files (`mtime 2026-12-03`), rather than directly logged in JSON. | Accept code+report traceability for the `2026-12-08` run; for any future rerun, log run CLI args, `selected_vlm_page_ids`, and `ollama show` digest into `summary` and per-row JSON. |
| 3 | **No standalone original grading ledger file** (manual grades exist only in `docs/reports/step-06-retrieval-and-vlm-benchmark.md` §3.2). | Reviewers can already cross-check §3.2 against `colqwen2_4bit_eval.json`, or grade raw `vlm_answer` directly under the shared rubric. | Independent reviewer creates a shared cross-pair grading CSV directly from `colqwen2_4bit_eval.csv` (`id`, `vlm_answer`, `expected_answer`). No model run needed. |
| 4 | **No raw stdout/stderr terminal logs** from Steps 2–6. | Structured JSON timestamps/metrics exist for every step, but verbatim console output is unrecoverable. | Unrecoverable retroactively; for any future run, pipe stdout/stderr via `Tee-Object` into `evidence/<run-id>/execution.log`. |
| 5 | **Phase 2 VLM peak GPU VRAM & host system RAM** not logged during Step 6. | Indexing VRAM (`2,926 MiB` peak) is fully logged, but Ollama Phase 2 VRAM/RAM peak is `[Unknown]`. | Only if needed: sample `nvidia-smi` during a 1–3 question local Ollama `qwen2.5vl:3b` (`768 px`, 3 images) probe and record as a separate dated hardware note. |
| 6 | **Tier C (Saoly CPU laptop) hardware specs & timestamps** not recorded in `colqwen2_cpu_bf16_apple4p_metrics.json` or `vlm_smoke_new_dataset.json`. | Does not affect the primary RTX 3050 24-question benchmark, only the secondary CPU reference numbers. | Ask Saoly to share `lscpu`, `free -h`, `lsb_release -a`, and `ollama --version` from that laptop and append them to a dated note. |
