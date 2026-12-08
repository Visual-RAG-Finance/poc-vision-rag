# Vision-First RAG Feasibility Findings (`ColPali` / `ColQwen2`)

> **Story:** Story 3 — Pair C (Saoly Thang, Tiek Chhunhour)  
> **Tickets:** `SCRUM-197`, `SCRUM-206`, `SCRUM-207`, `SCRUM-208`, `SCRUM-209`  
> **Date:** 2026-12-08  
> **Status:** Complete PoC 3 Empirical Findings *(Story 1 & Story 2 comparison slots ready for Capstone I)*

---

## Executive Summary

> **Verdict (`SCRUM-209`):** **DEFER FULL VISION-FIRST TO PHASE 2 / ADOPT HYBRID SELECTIVE ROUTING**  
> `ColQwen2` 4-bit retrieval worked reliably inside 4 GB VRAM (`95.0%` Hit@3/5 across 450 messy pages), **but** the 4 GB-compatible VLM (`qwen2.5vl:3b` @ `768 px`) dropped strict answer accuracy to `30.0%` (`6/20`) because full-page downscaling blurs dense financial tables and scans.

| Metric | Verified Result |
| :--- | :--- |
| **Shared Corpus** | **7 PDFs · 450 pages** (`49.68 MB`) rendered at `150 DPI` in `40.50s` (`142.13 MB` PNGs) |
| **4-bit Indexing (`RTX 3050 4 GB`)** | **`16.69 min`** (`2.225 s/p`, `26.97 p/m`) · **`2.93 GB`** peak VRAM (`0` OOM) · **`83.02 MB`** disk |
| **`ColQwen2` Retrieval (`20` Qs)** | **`90.0%` Hit@1 (`18/20`) · `95.0%` Hit@3/5 (`19/20`) · `0.925` MRR** (`1.291s/query`) |
| **`qwen2.5vl:3b` QA (`768 px`)** | **`30.0%` strict (`6/20`)** · `20.0%` partial (`4/20`) · **`75.0%` OOS refusal (`3/4`)** |
| **End-to-End Query Latency** | **`20.12s/query`** avg (`1.29s` retrieval + `18.83s` GPU VLM; `533.39s` total for 24 Qs) |

---

## 1. Test Hardware & Shared Corpus

### 1.1 Hardware Tiers Tested
- **Tier B — 4 GB Laptop GPU (Chhunhour):** NVIDIA GeForce RTX 3050 Laptop GPU (`4,095.5 MiB` physical VRAM), Windows 11, CUDA + `bitsandbytes` 4-bit NF4, local Ollama `qwen2.5vl:3b`.
- **Tier C — CPU-Only Laptop (Saoly):** Ubuntu Linux, CPU-only (`colqwen2_cpu_bf16_apple4p` indexing probe + `qwen2.5vl:3b` CPU smoke test).

### 1.2 Shared 7-PDF / 450-Page Corpus & 24 Questions

| Document Type | Files Included | Pages | Role in Stress Test |
| :--- | :--- | ---: | :--- |
| **Born-Digital Filings & Deck** *(5)* | El Paso ACFR (`136`), MSCI (`128`), BeiGene (`71`), MSC Deck (`35`, landscape), Apple Q4 (`4`) | 374 | Multi-entity prose, split/complex tables, and visual-only charts |
| **Zero-Text CamScanner PDF** *(1)* | `Annual-Audit-Report-2023-2024.pdf` (`0` text pages, `9` landscape) | 21 | True zero-OCR scanned financial statements |
| **Image-Heavy Noisy-OCR Scan** *(1)* | `P1648071cc8a050af18c651fbf05a712e93.pdf` (`55/55` image pages, `5` zero-text) | 55 | Degraded/noisy OCR audit tables & text |
| **Total** | **7 Financial PDFs** | **450** | Rendered at 150 DPI in `40.50s` (zero Docling, zero OCR) |

- **Benchmark Questions (`data/questions.json`, commit `b102fee`):** **24 shared questions** (`20` answerable + `4` out-of-scope traps) across all 6 `POC_PLAN.md` categories, covering `7 / 7` PDFs.
- **Retriever Scope:** `ColQwen2` (`vidore/colqwen2-v1.0`, Apache-2.0, dynamic resolution) served as the primary retriever; `ColPali` (`vidore/colpali-v1.3`) requires gated `google/paligemma-3b-mix-448` and was unnecessary after `ColQwen2` hit `95.0%` Hit@3.

---

## 2. Indexing Speed, Storage & VRAM Ceiling (`SCRUM-206` / `SCRUM-207`)

### 2.1 3-Tier Hardware Comparison (`vidore/colqwen2-v1.0`, Batch Size = 1)

| Metric | 4-bit GPU (`colqwen2_4bit`) | FP16 GPU (`20p` probe) | BF16 CPU (`4p` probe) |
| :--- | :---: | :---: | :---: |
| **Hardware / Precision** | RTX 3050 4 GB · **4-bit NF4** | RTX 3050 4 GB · **FP16** | CPU-only · **BF16** |
| **Pages Indexed** | **450 / 450** *(100%)* | 20 *(probe)* | 4 *(probe)* |
| **Fits 4 GB Physical VRAM?** | **Yes** (`~1.17 GiB` headroom) | **No — exceeds 4 GB at load** | N/A *(CPU)* |
| **Load VRAM (Alloc / Res.)** | `1,954.1 / 2,178.0 MiB` | **`4,285.2 / 4,488.0 MiB`** | `0.0 / 0.0 MiB` |
| **Peak VRAM (Alloc / Res.)** | **`2,717.8 / 2,926.0 MiB`** | **`4,714.6 / 4,970.0 MiB`** | `0.0 / 0.0 MiB` |
| **Indexing Speed** | **`2.225 sec/page`** | **`19.502 sec/page`** *(8.76× slower)* | **`137.956 sec/page`** *(62.0× slower)* |
| **Throughput** | **`26.97 pages/min`** | `3.08 pages/min` | `0.43 pages/min` |
| **450-Page Time** | **`16.69 minutes`** *(actual)* | `~2.44 hours` *(projected)* | `~17.24 hours` *(projected)* |
| **Index Size (Disk / RAM)** | **`83.02 MB` / `82.80 MB`** | `3.70 MB` *(~83 MB @ 450p)* | `0.74 MB` *(~83 MB @ 450p)* |

**Hardware Takeaways:**
- **4-bit NF4 fits cleanly on 4 GB VRAM:** Steady peak at `2,926 MiB` reserved across all 450 pages (`0` OOM errors).
- **FP16 exceeds 4 GB at model load (`4,488 MiB`):** Windows WDDM spills overflow to system RAM (**8.76×** slower); Linux 4 GB GPUs fail immediately with CUDA OOM.
- **CPU-only indexing is impractical:** At `137.96 sec/page`, indexing 450 pages takes ~`17.24 hours` (**62.0×** slower than 4-bit GPU).

### 2.2 Per-PDF Indexing Breakdown (`colqwen2_4bit`, 150 DPI)

| Source PDF | Type | Pages | Time (min) | Sec / Page |
| :--- | :---: | ---: | ---: | ---: |
| `2024-Annual-Comprehensive-Financial-Report.pdf` | Digital | 136 | 4.74 | 2.093 |
| `2025032701037.pdf` | Digital | 71 | 2.45 | 2.070 |
| `Annual-Audit-Report-2023-2024.pdf` | **SCANNED (`0` text)** | 21 | 0.71 | 2.035 |
| `FY24_Q4_Consolidated_Financial_Statements.pdf` | Digital | 4 | 0.14 | 2.118 |
| `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` | Digital (landscape) | 35 | 1.41 | 2.417 |
| `MSCI 2024 Annual Report.pdf` | Digital | 128 | 4.58 | 2.147 |
| `P1648071cc8a050af18c651fbf05a712e93.pdf` | Digital* (`55/55` image) | 55 | 1.85 | 2.018 |
| **Total (`colqwen2_4bit`)** | **6 Digital / 1 Scan** | **450** | **16.69** | **2.225** |

> **Storage Scaling:** `339,142` total `128-dim` vectors (`753.6` avg vectors/page) = **`83.02 MB`** on disk (**`~0.184 MB/page`** in `float16`).

---

## 3. Retrieval & VLM QA Accuracy (`SCRUM-208`)

Run config: `colqwen2_4bit` + local Ollama `qwen2.5vl:3b` (`--top-k 5`, `--vlm-top-k 3`, `--vlm-max-image-side 768`).

### 3.1 Per-Category Accuracy Scorecard

| Category | Qs | Hit@1 / Hit@5 | MRR | VLM Strict Accuracy |
| :--- | :---: | :---: | :---: | :--- |
| Digital prose & multi-page | 4 | **100% / 100%** | `1.000` | **75.0%** (`3/4`, `1` partial: `Q03`) |
| Complex financial tables | 4 | **100% / 100%** | `1.000` | **25.0%** (`1/4`, `3` false refusals) |
| Visual-only charts | 5 | **100% / 100%** | `1.000` | **20.0%** (`1/5`, `2` partial: `Q09, Q13`) |
| Scanned PDF pages | 4 | **75.0% / 100%** | `0.875` | **25.0%** (`1/4`, `1` partial: `Q14`) |
| Multi-value calculations | 3 | **66.7% / 66.7%** | `0.667` | **0.0%** (`0/3`) |
| Out-of-scope traps | 4 | — | — | **75.0% refusal** (`3/4`; `Q24` failed) |
| **Overall** | **24** | **90.0% / 95.0%** | **`0.925`** | **30.0% answerable (`6/20`) · 37.5% total (`9/24`)** |

### 3.2 Latency Breakdown (`533.39s` Total Wall Time)
- **Retrieval (`MaxSim`):** **`1.291s/query`** avg (`0.697s–3.216s`; `30.98s` total + `44.38s` one-time load).
- **Local VLM (`qwen2.5vl:3b`, 3 images @ `768 px`):** **`18.830s/query`** avg on RTX 3050 GPU (`15.53s` warm avg excl. Q01's `94.73s` cold load) — ~4× faster than Saoly's CPU smoke test (`67.7–86.5s/query` for 1 image).
- **End-to-End Query Time:** **`20.121s/query`** average across all 24 questions.

### 3.3 Failure-Mode Attribution (`14` Imperfect Answerable Questions)
Out of 20 answerable questions, `ColQwen2` placed the exact right page in Top-3 **`19 / 20` times (`95.0%`)**, leaving **`13 / 14` failures (`92.9%`)** inside the VLM stage:
- **Retrieval Miss (`1`):** `Q19` missed both target pages (`Hit@5 = 0`), and the VLM appropriately refused.
- **False `NOT_COVERED` Refusals (`7`):** `Q05, Q07, Q08, Q12, Q16, Q17, Q20` — downscaling full pages to `768 px` (mandatory to avoid OOM on 4 GB VRAM) blurs dense tables and scan rows so `qwen2.5vl:3b` refuses.
- **VLM Reading, Chart & Math Errors (`6`):** `Q03` (omitted 3 of 4 revenue drivers), `Q09` (swapped donut colors), `Q11` (inverted pyramid columns), `Q13` (`$241` vs `$244`), `Q14` (wrong scan balance rows), and `Q18` (picked 3-month `$22,314M` instead of 12-month `$85,200M` + `24.68%` arithmetic error).
- **Out-of-Scope Near-Miss Trap (`1 / 4`):** `Q24` returned FY2024's `12.08%` when asked for FY2025.

---

## 4. Go / No-Go Verdict vs. Stories 1 & 2 (`SCRUM-209`)

### Recommendation: `DEFER FULL VISION-FIRST TO PHASE 2 / ADOPT HYBRID SELECTIVE ROUTING`

- **Why:**
  1. **`ColQwen2` 4-bit retrieval succeeded** (`90.0%` Hit@1, `95.0%` Hit@3/5, `MRR 0.925`, `2.93 GB` peak VRAM, `83.02 MB` index) — proving visual page indexing works on 4 GB laptops, including zero-text scans.
  2. **End-to-end 3B VLM QA failed the accuracy bar (`30.0%` strict)** because 4 GB VRAM forces `768 px` full-page downscaling, destroying fine table/scan legibility.
  3. **Query latency (`20.1s` GPU / `~75s` CPU) and lost cell-level traceability** make running a VLM on every single query too slow and error-prone as the main production path.
- **Recommended Capstone I Architecture:**
  1. Keep **Story 1 + Story 2 (`Docling + Tesseract + BGE-M3 + BM25 + Reranker + Qwen3`)** as the fast, exact backbone for digital prose, tables, and financial math.
  2. Route **only scanned pages and visual-only charts (as high-resolution cropped regions, not `768 px` full pages)** to `Qwen2.5-VL`.
  3. Reserve `ColQwen2` 4-bit as a **Phase 2 upgrade** once 8–12+ GB VRAM hardware supports higher-resolution / 7B+ VLM reading.

### Capstone I Cross-Story Comparison (`450`-Page Shared Corpus)

| Dimension | Story 1 *(Pair A — Visual Crops)* | Story 2 *(Pair B — Hybrid Text)* | Story 3 *(Pair C — Vision-First)* |
| :--- | :---: | :---: | :--- |
| **Retrieval Hit@5 / MRR** | *TBD (Pair A)* | *TBD (Pair B)* | **`95.0%` Hit@5 · `0.925` MRR** |
| **QA Accuracy (Answerable)** | *TBD (Pair A)* | *TBD (Pair B)* | **`30.0%` strict** (`50.0%` w/ partial) |
| **OOS Refusal Rate** | *TBD (Pair A)* | *TBD (Pair B)* | **`75.0%` (`3/4`)** |
| **Peak VRAM / Index Size** | *TBD (Pair A)* | *TBD (Pair B)* | **`2.93 GB` (4-bit)** · **`83.02 MB`** |
| **Avg Query Latency** | *TBD (Pair A)* | *TBD (Pair B)* | **`20.12s/query`** (`1.29s` ret + `18.83s` VLM) |
| **Role in Final System** | Core parser & crop router | Core hybrid retriever | **Deferred to Phase 2 (selective routing)** |

---

*Full executive narrative & step-by-step audit trail:* [POC3_ADVISOR_REPORT.md](file:///d:/Projects/poc-vision-rag/docs/POC3_ADVISOR_REPORT.md) · [step-00](file:///d:/Projects/poc-vision-rag/docs/reports/step-00-poc-and-pipeline-purpose.md) · [step-01](file:///d:/Projects/poc-vision-rag/docs/reports/step-01-reset-and-baseline.md) · [step-02](file:///d:/Projects/poc-vision-rag/docs/reports/step-02-corpus-audit.md) · [step-03](file:///d:/Projects/poc-vision-rag/docs/reports/step-03-page-rendering.md) · [step-04](file:///d:/Projects/poc-vision-rag/docs/reports/step-04-benchmark-questions.md) · [step-05](file:///d:/Projects/poc-vision-rag/docs/reports/step-05-indexing-and-vram-stress.md) · [step-06](file:///d:/Projects/poc-vision-rag/docs/reports/step-06-retrieval-and-vlm-benchmark.md)
