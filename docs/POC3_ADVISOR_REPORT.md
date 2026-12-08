# PoC 3 Advisor Report — Vision-First RAG Feasibility (`ColQwen2`)

| Field | Details |
| :--- | :--- |
| **Project** | Group 24 — On-Premise Financial Visual Document RAG Assistant |
| **Story / Tickets** | Story 3 (Pair C) — `SCRUM-197`, `SCRUM-206`, `SCRUM-207`, `SCRUM-208`, `SCRUM-209` |
| **Authors** | Saoly Thang & Tiek Chhunhour |
| **Date** | 2026-12-08 |
| **Hardware Tested** | Tier B: RTX 3050 Laptop (`4,095.5 MiB` VRAM, Win 11) · Tier C: CPU-only Laptop (Ubuntu) |

---

## Executive Summary

> **Final Recommendation (`SCRUM-209`):** **DEFER pure end-to-end Vision-First RAG to Phase 2; adopt a Hybrid Architecture (Stories 1 + 2 core + selective visual routing).**
>
> Our empirical test on **7 financial PDFs (450 pages)** and **24 edge-case questions** uncovered a sharp split between **retrieval** and **answer generation** on 4 GB hardware:
> - **`ColQwen2` (4-bit NF4) visual retrieval succeeded:** Indexed all 450 pages in **16.69 min** under **2.93 GB peak VRAM** (`83.02 MB` disk) and achieved **`90.0% Hit@1` / `95.0% Hit@3` (`MRR 0.925`)** in **`1.29s/query`** — including `100%` Hit@3 on zero-text scanned audits.
> - **`qwen2.5vl:3b` @ `768 px` full-page reading was the bottleneck:** Even though the retriever put the right page in Top-3 **`19 / 20` times (`95%`)**, strict answer accuracy was only **`30.0%` (`6 / 20`)** because 4 GB VRAM constraints force full pages to be downscaled to `768 px`, blurring small table rows and chart labels (**`7` false `NOT_COVERED` refusals + `6` chart/column/math errors**).

| PoC 3 Key Metric | Verified Measurement |
| :--- | :--- |
| **Corpus & Benchmark** | **7 PDFs · 450 pages** (`49.68 MB`) · **24 verified questions** (6 categories) |
| **Stage 1 — 150 DPI Rendering** | **40.50 seconds** (`0.090 s/p`, `142.13 MB` PNGs, zero OCR) |
| **Stage 2 — 4-bit GPU Indexing** | **16.69 minutes** (`2.225 s/p`, `2.93 GB` peak VRAM, `83.02 MB` index, `0` OOM) |
| **FP16 & CPU Indexing Ceilings** | FP16 GPU: `4.97 GB` peak (**8.76× slower**, `~2.44 hrs`) · CPU: `137.96 s/p` (**62.0× slower**, `~17.24 hrs`) |
| **Stage 3 — `ColQwen2` Retrieval** | **90.0% Hit@1 · 95.0% Hit@3/5 · MRR 0.925** in **1.291s/query** |
| **Stages 4–6 — `qwen2.5vl:3b` QA** | **30.0% strict (`6/20`)** · **20.0% partial (`4/20`)** · **75.0% OOS refusal (`3/4`)** · **18.83s/q** GPU VLM |

---

## 1. Research Question & Pipeline Architecture

PoC 3 evaluated **Paradigm B (Vision-First RAG)** — indexing raw PDF page images directly without Docling, Tesseract OCR, or text chunking — against our team's planned **Paradigm A (Stories 1 & 2: Parse + Hybrid Text + Selective Visual Crops)**:

1. **Stage 1 (`render_pages.py`):** Convert PDFs directly to 150 DPI PNGs (`manifest.json`).
2. **Stage 2 (`index_pages.py`):** Encode pages via `ColQwen2` (`vidore/colqwen2-v1.0`) 4-bit NF4 into multi-vector patch embeddings (`~754 × 128-dim` vectors/page).
3. **Stage 3 (`retriever.py`):** Rank pages using ColBERT late-interaction `MaxSim`.
4. **Stage 4 (`model_loader.py`):** Unload `ColQwen2` (`torch.cuda.empty_cache()`) so retriever and VLM never share 4 GB VRAM simultaneously.
5. **Stage 5 (`vlm.py`):** Downscale top-3 retrieved pages (`768 px` JPEG) and query local Ollama `qwen2.5vl:3b` (`temperature=0.0`, strict `NOT_COVERED` grounding).
6. **Stage 6 (`benchmark.py`):** Attach deterministic metadata citations (`filename` + `page_num`) and export per-category accuracy & latency metrics.

---

## 2. End-to-End Pipeline Timing Budget (450 Pages / 24 Questions)

Every stage was instrumented with wall-clock timestamps and JSON telemetry:

| Step | Pipeline Stage | Wall-Clock Time | Throughput / Latency | Artifact |
| :---: | :--- | :---: | :---: | :--- |
| **Step 2** | Corpus Audit | `4.224s` | `0.009 s/page` | [step2_corpus_audit.json](file:///d:/Projects/poc-vision-rag/results/step2_corpus_audit.json) |
| **Step 3** | 150 DPI Page Rendering | `40.50s` | `0.090 s/page` (`11.11 p/s`) | [manifest.json](file:///d:/Projects/poc-vision-rag/data/pages/manifest.json) |
| **Step 4** | Question Validation | `0.019s` | 24 Qs · 450 pages | [step4_questions_validation.json](file:///d:/Projects/poc-vision-rag/results/step4_questions_validation.json) |
| **Step 5** | 4-bit `ColQwen2` Indexing | `1,047.11s` (`17.45m` wall; `16.69m` index) | `2.225 s/page` (`26.97 p/m`) | [colqwen2_4bit/metrics.json](file:///d:/Projects/poc-vision-rag/data/index/colqwen2_4bit/metrics.json) |
| **Step 6a** | Phase 1 Retrieval (24 Qs) | `44.38s` load + `30.98s` search | **`1.291s/query`** (`0.70–3.22s`) | [colqwen2_4bit_eval.json](file:///d:/Projects/poc-vision-rag/results/colqwen2_4bit_eval.json) |
| **Step 6b** | Phase 2 Local VLM QA (24 Qs) | `457.41s` (`7.62m`) | **`18.830s/query`** (`15.53s` warm) | [colqwen2_4bit_eval.json](file:///d:/Projects/poc-vision-rag/results/colqwen2_4bit_eval.json) |

---

## 3. 3-Tier Hardware Feasibility Proof (`SCRUM-207`)

| Metric | `colqwen2_4bit` *(RTX 3050 4 GB)* | `colqwen2_fp16_probe` *(RTX 3050 4 GB)* | `colqwen2_cpu_bf16_apple4p` *(CPU-Only)* |
| :--- | :---: | :---: | :---: |
| **Pages Indexed** | **450 / 450** | 20 *(probe)* | 4 *(probe)* |
| **Fits 4 GB Physical VRAM?** | **Yes** (`~1.17 GiB` headroom) | **No — exceeds 4 GB at load** | N/A (CPU) |
| **Peak VRAM (Alloc / Reserved)** | **`2,717.8` / `2,926.0 MiB`** | **`4,714.6` / `4,970.0 MiB`** | `0` / `0 MiB` |
| **Indexing Speed (`sec/page`)** | **`2.225 s/p`** | **`19.502 s/p`** (**8.76× slower**) | **`137.956 s/p`** (**62.0× slower**) |
| **450-Page Time (Actual / Proj.)** | **`16.69 minutes`** *(actual)* | **`~2.44 hours`** *(projected)* | **`~17.24 hours`** *(projected)* |
| **Index Storage (`float16` CPU)** | **`83.02 MB`** (`339,142` vectors) | ~83 MB projected | ~83 MB projected |

**Hardware Conclusion:** 4-bit NF4 quantization is strictly required for `ColQwen2` on 4 GB laptops. Unquantized FP16 overflows 4 GB VRAM immediately (`4,488 MiB` at load → Windows shared-RAM spill or Linux CUDA OOM), and CPU-only indexing is unworkable for multi-hundred-page corpora.

---

## 4. Accuracy & Root-Cause Failure Analysis (`SCRUM-208`)

### 4.1 Per-Category Scorecard (`24` Shared Questions)

| Category | Qs | Hit@1 | Hit@5 | MRR | VLM Strict | VLM Partial | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `digital_prose` | 4 | **100%** | **100%** | `1.000` | **75.0%** (`3/4`) | 1 (`Q03`) | Strongest end-to-end category; `Q03` missed partial drivers |
| `complex_table` | 4 | **100%** | **100%** | `1.000` | **25.0%** (`1/4`) | 0 | **3 false `NOT_COVERED`** (`Q05, Q07, Q08`) from 768 px blur |
| `visual_chart` | 5 | **100%** | **100%** | `1.000` | **20.0%** (`1/5`) | 2 (`Q09, Q13`) | `Q10` exact; `Q09`/`Q11` swapped slices/cols; `Q12` false refusal |
| `scanned_page` | 4 | **75.0%** | **100%** | `0.875` | **25.0%** (`1/4`) | 1 (`Q14`) | `Q15` exact (`0`-OCR scan); `Q16, Q17` false `NOT_COVERED` |
| `calculation` | 3 | **66.7%** | **66.7%** | `0.667` | **0.0%** (`0/3`) | 0 | `Q18` wrong column + math error; `Q19` only Retrieval Miss; `Q20` false refusal |
| `out_of_scope` | 4 | — | — | — | **75.0% refusal** (`3/4`) | — | `Q21–Q23` refused; `Q24` answered FY2024 `12.08%` for FY2025 |
| **Overall** | **24** | **90.0%** | **95.0%** | **`0.925`** | **30.0%** (`6/20` ans.) | **20.0%** (`4/20`) | **`95%` retrieval succeeded; 3B VLM @ 768 px caused 13/14 misses** |

### 4.2 Why `qwen2.5vl:3b` Failed Despite `95%` Hit@3 Retrieval

Across the `14` imperfect answerable questions (`4` partial + `10` wrong), **only 1 (`Q19`) was a retrieval failure**. The remaining **`13` (`92.9%` of failures)** had the exact right page inside `top_k_page_ids[:3]`:
1. **7 False `NOT_COVERED` Refusals (`Q05, Q07, Q08, Q12, Q16, Q17, Q20`):** Resizing full financial pages to `768 px` (to protect 4 GB VRAM / 16 GB RAM) shrinks dense multi-column table text below what `qwen2.5vl:3b` can reliably read, triggering its strict grounding refusal.
2. **6 Visual Reading / Arithmetic Errors (`Q03, Q09, Q11, Q13, Q14, Q18`):** Notably `Q09` (donut color-legend swap), `Q11` (pyramid column inversion), `Q14` (wrong scan balance-sheet rows), and `Q18` (picking 3-month `$22,314M` instead of 12-month `$85,200M`, plus miscomputing `96,169/391,035 = 24.68%` instead of `24.59%`).
3. **Confirmed Across Both Devices:** Saoly's CPU smoke test (`vlm_smoke_new_dataset.json`, 1 image/query, `68–86s/q`) reproduced the exact same failures on `Q08`, `Q09`, and `Q14` — proving the bottleneck is the **3B VLM at full-page `768 px`**, not GPU retrieval or `vlm_top_k=3`.

---

## 5. Capstone I Decision & Team Comparison

| Dimension | Story 1 *(Parse + Text / Crops)* | Story 2 *(Hybrid Text + Rerank)* | Story 3 *(Vision-First `ColQwen2`)* |
| :--- | :---: | :---: | :--- |
| **Retrieval Hit@5 / MRR** | *Pending Pair A* | *Pending Pair B* | **`95.0%` Hit@5 · `0.925` MRR** *(across 450p)* |
| **End-to-End QA Accuracy** | *Pending Pair A* | *Pending Pair B* | **`30.0%` strict (`50.0%` w/ partial)** on 3B VLM @ 768 px |
| **4 GB VRAM Indexing** | Lightweight | Lightweight | **`2.93 GB` peak (4-bit)** · `16.69 min` / 450p (`83 MB`) |
| **Avg Query Latency** | Fast on text | Fast on text | **`20.12s/q`** (`1.29s` retrieval + `18.83s` VLM) |
| **Role in Final System** | **Core Parser & Crop Router** | **Core Hybrid Retriever** | **Defer full-page VLM; borrow selective scan/chart routing** |

**Concrete Action for Capstone I:**
1. **Do NOT replace Stories 1 & 2 with full Vision-First RAG** on 4 GB laptops (`30%` VLM accuracy and `20s/q` latency are unsuitable as the sole production path).
2. **Use Story 1 + Story 2 as the primary pipeline** so digital prose, clean tables, and arithmetic run on exact extracted text/Markdown (`Qwen3`), preserving exact numerals and fast response times.
3. **Apply Story 3's key lesson via targeted visual routing:** Use **high-resolution region crops** (rather than `768 px` full pages) for visual-only charts and zero-text scanned pages, and keep `ColQwen2` 4-bit documented as our Phase 2 upgrade path once 8–12+ GB VRAM servers are available.

---

## 6. Advisor Defense Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **`ColQwen2` (`4-bit NF4`)** | Open-source (Apache-2.0) vision retriever compressed to 4 bits so it indexes raw PDF page images inside 2.93 GB VRAM (`0` OOM). |
| **`MaxSim` (Late Interaction)** | Fast similarity matching where every query word finds its best-matching visual patch on each page (`1.29s/q` across 450 pages). |
| **Two-Phase VRAM Handoff** | Unloading `ColQwen2` from GPU before running `Qwen2.5-VL` in Ollama so two large models never collide in 4 GB VRAM. |
| **768 px Downscale Bottleneck** | Shrinking full pages to `768 px` prevents VLM OOM on 4 GB laptops, but blurs small table digits—proving why **cropped regions** (Story 1) beat full-page 3B VLM reading. |
| **WDDM Shared-RAM Spill** | Windows overflowing >4 GB FP16 VRAM into slow system RAM over PCIe (`8.76×` slowdown), which crashes immediately on Linux. |

---

### Full Step-by-Step Audit Trail (`docs/reports/`)
- [step-00-poc-and-pipeline-purpose.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-00-poc-and-pipeline-purpose.md) — Pipeline & 7-step playbook
- [step-01-reset-and-baseline.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-01-reset-and-baseline.md) — Clean baseline reset
- [step-02-corpus-audit.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-02-corpus-audit.md) — 7-PDF / 450-page audit
- [step-03-page-rendering.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-03-page-rendering.md) — 150 DPI rendering (`40.50s`, `142.13 MB`)
- [step-04-benchmark-questions.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-04-benchmark-questions.md) — 24 shared questions (`b102fee`) validated
- [step-05-indexing-and-vram-stress.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-05-indexing-and-vram-stress.md) — 4-bit vs. FP16 vs. CPU stress test
- [step-06-retrieval-and-vlm-benchmark.md](file:///d:/Projects/poc-vision-rag/docs/reports/step-06-retrieval-and-vlm-benchmark.md) — 24-question Retrieval & VLM QA scorecard
