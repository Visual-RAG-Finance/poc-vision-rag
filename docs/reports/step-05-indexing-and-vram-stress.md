# Step 5 Report — 4-bit Indexing & FP16 VRAM Probe (`SCRUM-206` & `SCRUM-207`)

| Field | Details |
| :--- | :--- |
| **Step** | Step 5 of 7 — 4-bit Indexing & FP16 VRAM Probe (`SCRUM-206`, `SCRUM-207`, Pipeline Stage 2) |
| **Date** | 2026-12-08 |
| **Owner** | Tiek Chhunhour (Story 3 / Pair C — `SCRUM-197`) |
| **Test Machine** | NVIDIA GeForce RTX 3050 Laptop GPU (`4,095.5 MiB` physical VRAM) · Windows 11 |
| **Status** | Complete — All 450 Pages Indexed in 4-bit NF4 & FP16 Ceiling Measured |

### Timing & Execution Summary

| Run | Started → Completed (`+07:00`) | Load (s) | Index (s / min) | Total Wall (s) | Outcome |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`colqwen2_4bit`** *(450 pages)* | `13:42:09` → `13:59:37` | 45.89 | `1,001.22s` (**16.69 min**) | **1,047.11s** | **Passed (`450/450`, `0` OOM)** |
| **`colqwen2_fp16_probe`** *(20 pages)* | `14:00:03` → `14:07:01` | 26.88 | `390.03s` (**6.50 min**) | **416.91s** | **Ceiling Hit (`4,970 MiB` peak, 8.76× slower)** |
| **4-Query `MaxSim` Sanity Check** | `14:07:34` → `14:08:18` | ~43s | `2.438s` *(4 queries)* | **~46s** | **4/4 in Top-2 (`2/4` Rank #1, `0.29–0.37s` warm)** |

- **Artifacts:** [colqwen2_4bit/metrics.json](file:///d:/Projects/poc-vision-rag/data/index/colqwen2_4bit/metrics.json) · [colqwen2_fp16_probe/metrics.json](file:///d:/Projects/poc-vision-rag/data/index/colqwen2_fp16_probe/metrics.json) · [colqwen2_cpu_bf16_apple4p/metrics.json](file:///d:/Projects/poc-vision-rag/data/index/colqwen2_cpu_bf16_apple4p/metrics.json) · [step5_sanity_retrieval.json](file:///d:/Projects/poc-vision-rag/results/step5_sanity_retrieval.json)

---

## 1. Clear Purpose of This Step

Execute **Pipeline Stage 2 (Visual Patch Indexing)** and the **4 GB VRAM hardware stress test (`SCRUM-207`)** on the 450-page corpus to prove:
1. Whether **4-bit NF4 `ColQwen2`** can index all 450 pages (including zero-text scans and landscape slides) on a 4 GB laptop GPU without Out-of-Memory failures.
2. What exact VRAM ceiling and throughput collapse occur when running unquantized **FP16 `ColQwen2`** on the same 4 GB GPU.
3. Whether the resulting multi-vector index retrieves expected pages cleanly before running Step 6's 24-question VLM QA benchmark.

---

## 2. How This Step Was Processed

1. **Full 4-bit NF4 Index (`colqwen2_4bit`):**
   - Command: `.\.venv\Scripts\python.exe -m src.indexing.index_pages --model colqwen2 --quant 4bit --batch-size 1 --run-name colqwen2_4bit --resume`
   - Loaded `vidore/colqwen2-v1.0` with `bitsandbytes` 4-bit NF4 double quantization (`fp16` compute, `use_kernels=False`), saved checkpoints every 50 pages and at each PDF boundary, stored CPU patch embeddings in `float16`, and cleared CUDA cache after every page.
2. **Controlled FP16 Ceiling Probe (`colqwen2_fp16_probe`):**
   - Command: `.\.venv\Scripts\python.exe -m src.indexing.index_pages --model colqwen2 --quant fp16 --batch-size 1 --max-pages 20 --run-name colqwen2_fp16_probe`
   - Indexed the first 20 pages in unquantized FP16 to measure exact model-load VRAM, peak VRAM, and per-page slowdown without stalling the machine for ~2.4 hours.
3. **4-Query `MaxSim` Retrieval Sanity Check:**
   - Loaded `colqwen2_4bit` once into VRAM, ran 4 queries spanning Apple Q4, BeiGene balance sheet, MSC capital allocation donut chart, and zero-text CamScanner MDF statements, then unloaded the retriever cleanly.

---

## 3. Measured Hardware & Indexing Benchmarks

### 3.1 3-Tier Hardware Stress Test: 4-bit GPU vs. FP16 GPU vs. BF16 CPU

| Metric | `colqwen2_4bit` *(Tier B — RTX 3050 4 GB)* | `colqwen2_fp16_probe` *(Tier B — RTX 3050 4 GB)* | `colqwen2_cpu_bf16_apple4p` *(Tier C — Saoly CPU)* |
| :--- | :---: | :---: | :---: |
| **Precision / Device** | **4-bit NF4 / CUDA** | **FP16 / CUDA** | **BF16 / CPU** |
| **Pages Indexed** | **450 / 450** *(100%)* | **20** *(probe)* | **4** *(Apple Q4 probe)* |
| **Fits 4 GB Physical VRAM?** | **Yes** (`~1,170 MiB` free headroom) | **No — exceeds 4 GB at load** | N/A *(CPU-only)* |
| **Load VRAM (Alloc / Reserved)** | `1,954.05` / `2,178.00 MiB` | **`4,285.22` / `4,488.00 MiB`** *(> 4,095.5 MiB)* | `0` / `0 MiB` |
| **Peak VRAM (Alloc / Reserved)** | **`2,717.80` / `2,926.00 MiB`** | **`4,714.56` / `4,970.00 MiB`** *(+874.5 MiB over)* | `0` / `0 MiB` |
| **Load Time** | `45.89s` | `26.88s` | `41.18s` |
| **Indexing Speed (`sec/page`)** | **`2.225 sec/page`** | **`19.502 sec/page`** *(**8.76× slower**)* | **`137.956 sec/page`** *(**62.0× slower**)* |
| **Throughput (`pages/min`)** | **`26.97 pages/min`** | **`3.08 pages/min`** | **`0.43 pages/min`** |
| **Indexing Time (450 Pages)** | **`16.69 minutes`** *(actual)* | **`~146.3 min` (~2.44 hrs)** *(projected)* | **`~1,034.7 min` (~17.24 hrs)** *(projected)* |
| **Avg Vectors / Page (`128-dim`)** | **753.6** (`339,142` total) | **755.0** (`15,100` in 20p) | **755.0** (`3,020` in 4p) |
| **Index Footprint (Disk / RAM)** | **`83.02 MB` / `82.80 MB`** | `3.70 MB` / `3.69 MB` *(~83 MB @ 450p)* | `0.74 MB` / `0.74 MB` *(~83 MB @ 450p)* |

### 3.2 Per-PDF Indexing Breakdown (`colqwen2_4bit`, 150 DPI)

| # | Source PDF | Type | Pages | Index Time (min) | Sec / Page | Total Vectors | Avg Vec / Page |
| :-: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2024-Annual-Comprehensive-Financial-Report.pdf` | Digital | 136 | 4.74 | 2.093 | 102,680 | 755.0 |
| 2 | `2025032701037.pdf` | Digital | 71 | 2.45 | 2.070 | 53,605 | 755.0 |
| 3 | `Annual-Audit-Report-2023-2024.pdf` | **SCANNED** | 21 | 0.71 | 2.035 | 15,687 | 747.0 |
| 4 | `FY24_Q4_Consolidated_Financial_Statements.pdf` | Digital | 4 | 0.14 | 2.118 | 3,020 | 755.0 |
| 5 | `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` | Digital | 35 | 1.41 | 2.417 | 26,425 | 755.0 |
| 6 | `MSCI 2024 Annual Report.pdf` | Digital | 128 | 4.58 | 2.147 | 96,640 | 755.0 |
| 7 | `P1648071cc8a050af18c651fbf05a712e93.pdf` | Digital* | 55 | 1.85 | 2.018 | 41,085 | 747.0 |
| — | **Total / Overall** | **6 Digital / 1 Scan** | **450** | **16.69** *(incl. ckpt overhead)* | **2.225** | **339,142** | **753.6** |

### 3.3 4-Query `MaxSim` Retrieval Sanity Check (`colqwen2_4bit`, No VLM)

| # | Sanity Query | Expected Page | Top-1 Retrieved | Expected Rank | Top-1 Score | Latency |
| :-: | :--- | :--- | :--- | :---: | ---: | ---: |
| 1 | Apple Inc. FY2024 total net sales and gross margin | `FY24_Q4...::p1` | `MSC_General...pdf p.25` *(FY24 Results slide)* | **#2** (`13.4025`) | `13.9914` | `1.451s` *(cold)* |
| 2 | BeiGene Consolidated Balance Sheets cash and total assets Dec 31 2024 | `2025032701037::p2` | `2025032701037.pdf p.40` *(intra-doc note)* | **#2** (`17.0069`) | `17.4761` | `0.366s` *(warm)* |
| 3 | MSC Clear Capital Allocation Priorities donut chart capital deployed | `MSC_General...::p14` | **`MSC_General...pdf p.14`** | **#1** | `15.9779` | `0.331s` *(warm)* |
| 4 | MDF Statement of Financial Activities Funds Utilized June 2024 | `Annual-Audit...::p5` | **`Annual-Audit-Report-2023-2024.pdf p.5`** | **#1** *(0-OCR scan)* | `16.8962` | `0.290s` *(warm)* |

---

## 4. Key Findings & Handoff to Step 6

### Key Hardware & Retrieval Findings
1. **4-bit NF4 is mandatory and reliable on 4 GB GPUs:** All 450 pages indexed with **`0` OOM errors** at a flat **`2,717.8 MiB` peak allocated / `2,926.0 MiB` peak reserved VRAM** (~1.17 GiB free headroom) in **16.69 minutes** (`83.02 MB` index on disk).
2. **FP16 fails the 4 GB hardware gate:** Unquantized FP16 exceeded physical 4 GB VRAM at load (`4,488 MiB` reserved, peaking at `4,970 MiB`). On Windows 11, WDDM spilled the overflow into system RAM over PCIe, collapsing speed **8.76×** to `19.502 sec/page` (~`2.44 hrs` projected for 450 pages); on Linux 4 GB GPUs, FP16 triggers an immediate CUDA OOM crash.
3. **CPU-only indexing is impractical at corpus scale:** Saoly's Tier C CPU probe (`colqwen2_cpu_bf16_apple4p`) required `137.956 sec/page` (`9.20 min` for just 4 pages → **`~17.24 hours`** projected for 450 pages, **62.0× slower** than 4-bit NF4 GPU).
4. **Realistic multi-company retrieval signal:** Even in the quick sanity check, `ColQwen2` hit Rank #1 on the MSC donut chart and the zero-text CamScanner PDF (`0.29–0.33s` warm), while Queries 1–2 surfaced real cross-company/intra-doc distractors at Rank #1 with the true page at Rank #2 — reinforcing why `vlm_top_k=3` (and measuring Hit@1 vs. Hit@5 in Step 6) matters.

### Readiness for Step 6 (Retrieval & End-to-End VLM QA Benchmark)
- The full 450-page `colqwen2_4bit` index is saved and ready, and GPU VRAM has been cleanly unloaded.
- **Next:** `/plan` **Step 6** to verify local Ollama (`qwen2.5vl:3b`), run `src.evaluation.benchmark` across all 24 questions (`--top-k 5 --ask-vlm --vlm-top-k 3`), grade VLM accuracy per category, and analyze retrieval/reading errors.
