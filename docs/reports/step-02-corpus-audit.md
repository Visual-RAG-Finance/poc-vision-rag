# Step 2 Report — Audit New PDF Corpus

| Field | Details |
| :--- | :--- |
| **Step** | Step 2 of 7 — Audit New PDF Corpus (`SCRUM-206`) |
| **Date** | 2026-12-08 |
| **Owner** | Tiek Chhunhour (Story 3 / Pair C — `SCRUM-197`) |
| **Status** | Complete — Ready for Review Before Step 3 (Rendering) |

### Timing & Execution Summary

| Metric | Recorded Value |
| :--- | :--- |
| **Started / Completed** | `2026-12-08T12:25:12+07:00` → `2026-12-08T12:25:16+07:00` |
| **Wall-Clock Audit Time** | **`4.224 seconds`** across all 7 PDFs (`450` pages, `49.68 MB`) |
| **Command Run** | `.\.venv\Scripts\python.exe -m src.indexing.audit_corpus` |
| **JSON Artifact** | [step2_corpus_audit.json](file:///d:/Projects/poc-vision-rag/results/step2_corpus_audit.json) |
| **Est. Step 5 GPU Time** | **~21.0 minutes** *(estimated at `2.8 sec/page` in 4-bit NF4 on RTX 3050 4 GB)* |

---

## 1. Clear Purpose of This Step

Verify that our newly uploaded PDF dataset is a **fair, diverse, and hardware-feasible financial stress test** *before* spending disk/CPU time rendering 150 DPI PNGs (Step 3) or GPU time indexing visual patches (Step 5). Auditing first confirms exact page counts, distinguishes born-digital text from image-only or OCR-corrupted scans, detects landscape tables/presentations, and gives an upfront GPU time budget.

---

## 2. How This Step Was Processed

1. Placed the **7 new financial PDFs** inside `data/pdfs/`.
2. Executed `src.indexing.audit_corpus`, which opened every PDF with `PyMuPDF` (`pymupdf.open`), timed each file, and inspected every page for:
   - `page_count` and `file_size_mb`
   - `embedded_text_pages` vs. `image_only_pages` (`page.get_text("text").strip()`)
   - `is_scanned_pdf` (`0` embedded-text pages)
   - `pages_with_images` (`len(page.get_images()) > 0`)
   - `landscape_pages` (`width > height`)
   - `pdf_title` and `first_page_snippet` to identify opaque filenames
3. Exported full telemetry to [step2_corpus_audit.json](file:///d:/Projects/poc-vision-rag/results/step2_corpus_audit.json) and checked edge-case coverage against [POC_PLAN.md](file:///d:/Projects/poc-vision-rag/docs/POC_PLAN.md).

---

## 3. Measured Corpus Metrics & Edge-Case Coverage Audit

### 3.1 Per-PDF Audit Breakdown

| # | Filename | Identified Document / Entity | Size (MB) | Pages | Type | Text Pages | Image-Only Pages | Landscape Pages | Pages w/ Images | Audit (s) | Est. 4-bit Index (min) |
| :-: | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2024-Annual-Comprehensive-Financial-Report.pdf` | City of El Paso, Texas — 2024 ACFR | 4.03 | 136 | Digital | 135 | 1 | 7 | 63 | 0.288 | 6.35 |
| 2 | `2025032701037.pdf` | Hong Kong Exchanges (HKEX) Filing | 0.28 | 71 | Digital | 71 | 0 | 0 | 1 | 0.128 | 3.31 |
| 3 | `Annual-Audit-Report-2023-2024.pdf` | CamScanner Scanned Audit Report (`2023–2024`) | 6.86 | 21 | **SCANNED** | **0** | **21** | 9 | 21 | 0.439 | 0.98 |
| 4 | `FY24_Q4_Consolidated_Financial_Statements.pdf` | Apple Inc. Q4 FY2024 Financial Statements | 4.69 | 4 | Digital | 4 | 0 | 1 | 0 | 0.089 | 0.19 |
| 5 | `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` | MSC Industrial Supply Co. Q4 FY2024 Investor Deck | 1.99 | 35 | Digital | 35 | 0 | **35** | 27 | 0.069 | 1.63 |
| 6 | `MSCI 2024 Annual Report.pdf` | MSCI Inc. 2024 Annual Report | 2.60 | 128 | Digital | 126 | 2 | 0 | 2 | 0.489 | 5.97 |
| 7 | `P1648071cc8a050af18c651fbf05a712e93.pdf` | World Bank / Rwanda OAG Audit *(image-heavy + noisy OCR)* | 29.23 | 55 | Digital* | 50 | 5 | 0 | **55** | 2.723 | 2.57 |
| — | **Total** | **7 Diverse Financial Documents** | **49.68** | **450** | **6 Digital / 1 Scan** | **421** | **29** | **52** | **169** | **4.224** | **21.0** |

*\*Note on #7 (`P1648071cc8a050af18c651fbf05a712e93.pdf`): Every single page (`55/55`) is a scanned page image with a noisy embedded OCR text layer (e.g., `"Office of the Auditor General e of Rwanda OAG ww. oaq.qov. I'"`) and 5 pages with zero embedded text.*

### 3.2 `POC_PLAN.md` Edge-Case Coverage Checklist

| Requirement (`docs/POC_PLAN.md`) | Target | Observed in New Corpus | Status |
| :--- | :---: | :--- | :---: |
| **Document & Page Scale** | 6–10 PDFs (~150–300+ pages) | **7 PDFs / 450 pages** (~21 min est. 4-bit GPU indexing) | **Met** |
| **Born-Digital Multi-Entity Filings** | 2–3+ entities | City of El Paso (136p), MSCI (128p), HKEX filing (71p), Apple Q4 (4p) | **Met** |
| **Complex & Landscape Tables** | Borderless, split, landscape, negatives | **52 landscape pages** across El Paso, Apple Q4, MSC deck, and CamScanner audit | **Met** |
| **Chart-Heavy Investor Reports** | Bar/line/pie/waterfall visuals | `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` (35/35 landscape slides, 27 w/ images) + El Paso ACFR (63 pages w/ images) | **Met** |
| **Image-Only / Scanned Financial PDFs** | Clean + degraded/skewed scans | **1 pure zero-text CamScanner PDF** (`21p`, 9 landscape) + **1 noisy-OCR scanned World Bank audit** (`55/55` image pages, `5` zero-text pages) | **Met** |

---

## 4. Key Findings, Risks & Handoff to Step 3

### Key Findings
1. **Ideal PoC scale (450 pages):** Fits comfortably above the 150–300+ page minimum while cutting estimated RTX 3050 4-bit indexing time down to **~21 minutes** (vs. 38 minutes on 812 pages).
2. **Strong real-world scan stress test:** We have both a **pure zero-text CamScanner PDF** (`Annual-Audit-Report-2023-2024.pdf`, 21 pages) *and* a **garbled-OCR scanned World Bank audit** (`P1648071cc8a050af18c651fbf05a712e93.pdf`, 55/55 image pages). That lets us test both zero-OCR retrieval and OCR-noise resilience.
3. **Rich landscape & chart coverage:** 52 landscape pages and 169 image-bearing pages ensure strong coverage for visual-only charts and wide financial tables.

### Pre-Step 3 Review Notes (Decide Before Rendering PNGs)
- **Filename clarity (optional cleanup before Step 3):** Step 3 generates `page_id`s from PDF filenames. Right now:
  - `MSCI 2024 Annual Report.pdf` contains spaces.
  - `2025032701037.pdf` and `P1648071cc8a050af18c651fbf05a712e93.pdf` have opaque IDs.
  - `FY24_Q4_Consolidated_Financial_Statements.pdf` omits `Apple` in the filename.
  - Keeping filenames as-is works cleanly in code, **or** you can rename them cleanly before Step 3 so citations in `questions.json` and the advisor report are immediately readable.
- **No PNGs rendered yet:** `data/pages/` has not been created. Once you confirm filenames (keep as-is or rename), we are ready to run **Step 3 — Render Pages to 150 DPI PNGs** (`uv run python -m src.indexing.render_pages --dpi 150`).
