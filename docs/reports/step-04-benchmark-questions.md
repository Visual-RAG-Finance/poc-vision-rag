# Step 4 Report — Build & Verify Benchmark Questions (`SCRUM-208`)

| Field | Details |
| :--- | :--- |
| **Step** | Step 4 of 7 — Build & Verify Benchmark Questions (`SCRUM-208`) |
| **Date** | 2026-12-08 |
| **Owner** | Saoly Thang & Tiek Chhunhour (Story 3 / Pair C — `SCRUM-197`) |
| **Status** | Complete — Official Shared 24-Question Set (`b102fee`) Validated |

### Timing & Execution Summary

| Metric | Recorded Value |
| :--- | :--- |
| **Started / Completed** | `2026-12-08T14:57:57+07:00` → `2026-12-08T14:57:57+07:00` |
| **Validation Wall Time** | **`0.019 seconds`** (`0` errors across all 24 questions & 450 manifest pages) |
| **Corpus Coverage** | **`7 / 7` PDFs covered** (`20` answerable + `4` out-of-scope traps) |
| **Commands Run** | `git checkout HEAD -- data/questions.json` · `.\.venv\Scripts\python.exe -m src.evaluation.validate_questions` |
| **Artifacts** | [questions.json](file:///d:/Projects/poc-vision-rag/data/questions.json) · [step4_questions_validation.json](file:///d:/Projects/poc-vision-rag/results/step4_questions_validation.json) |

---

## 1. Clear Purpose of This Step

Lock in and validate the **official shared 24-question ground-truth matrix** (committed by Saoly in `b102fee` for apples-to-apples alignment across Stories 1, 2, and 3) across all **6 financial edge-case categories** and **all 7 PDFs** so Step 6's retrieval and VLM QA scores are 100% comparable and error-free.

---

## 2. How This Step Was Processed

1. **Handoff Sync:** Restored the official shared team benchmark (`data/questions.json` from commit `b102fee` / `HEAD`) so our Step 6 GPU benchmark evaluates the exact same 24 questions as Saoly's VLM smoke test and Stories 1 & 2.
2. **Automated Schema & Manifest Validation:** Ran [validate_questions.py](file:///d:/Projects/poc-vision-rag/src/evaluation/validate_questions.py) against our 450-page [manifest.json](file:///d:/Projects/poc-vision-rag/data/pages/manifest.json), verifying unique IDs, valid categories, exact `page_id` existence for all 20 answerable questions, and empty `expected_page_ids` + `NOT_COVERED` for all 4 out-of-scope traps.
3. **Exported Telemetry:** Recorded category counts, per-PDF coverage, and validation runtime in [step4_questions_validation.json](file:///d:/Projects/poc-vision-rag/results/step4_questions_validation.json).

---

## 3. Measured Coverage & Verified Question Matrix

### 3.1 Category Distribution (`POC_PLAN.md` Alignment)

| Category | Target (`POC_PLAN.md`) | Verified Count | What It Tests |
| :--- | :---: | :---: | :--- |
| `digital_prose` | 4 | **4** (`Q01–Q04`) | Narrative & multi-page lookups across BeiGene, El Paso ACFR, MSCI, MSC |
| `complex_table` | 4 | **4** (`Q05–Q08`) | Non-GAAP reconciliations, negative `$(10,246)` / `$(99,406)`, multi-year tables |
| `visual_chart` | 5 | **5** (`Q09–Q13`) | Donut, line, pyramid/funnel, negative bar chart, 5-year stock performance graph |
| `scanned_page` | 4 | **4** (`Q14–Q17`) | Zero-text CamScanner statements + signature dates + Rwanda OAG audit tables |
| `calculation` | 3 | **3** (`Q18–Q20`) | Multi-value shares, margins, YoY growth (including scanned MDF financial activity math) |
| `out_of_scope` | 4–5 | **4** (`Q21–Q24`) | Missing companies (Tesla, NVIDIA), future forecast + advice (MSCI 2026), wrong year (El Paso 2025) |
| **Total** | **20–25** | **24** | **All 6 required edge-case categories covered** |

### 3.2 Per-PDF Ground-Truth Coverage (`7 / 7` PDFs)

| Document (`doc_id`) | Entity | Answerable Questions | Question IDs |
| :--- | :--- | :---: | :--- |
| `2024-Annual-Comprehensive-Financial-Report` | City of El Paso Employees Retirement Trust | 2 | `Q02`, `Q07` |
| `2025032701037` | BeiGene, Ltd. (HKEX: 06160) | 2 | `Q01`, `Q06` |
| `Annual-Audit-Report-2023-2024` | Management & Development Foundation (CamScanner) | 3 | `Q14`, `Q15`, `Q20` |
| `FY24_Q4_Consolidated_Financial_Statements` | Apple Inc. (Q4 FY2024) | 2 | `Q05`, `Q18` |
| `MSC_General_Investor_Presentation_Fiscal_2024_Q4` | MSC Industrial Supply Co. | 6 | `Q04`, `Q08`, `Q09`, `Q10`, `Q11`, `Q12` |
| `MSCI 2024 Annual Report` | MSCI Inc. | 3 | `Q03`, `Q13`, `Q19` |
| `P1648071cc8a050af18c651fbf05a712e93` | Rwanda PFM Reform Project (OAG / World Bank) | 2 | `Q16`, `Q17` |

### 3.3 Full 24-Question Ground-Truth Summary (`b102fee`)

| ID | Category | Target `expected_page_ids` | Verified Ground-Truth Summary |
| :-: | :--- | :--- | :--- |
| `Q01` | `digital_prose` | `2025032701037::p1` | Prepared under U.S. GAAP; HKEX stock code `06160` |
| `Q02` | `digital_prose` | `2024-Annual-Comprehensive-Financial-Report::p14`, `p18` | Carr, Riggs & Ingram, LLC; unmodified (clean) opinion under U.S. GAAP |
| `Q03` | `digital_prose` | `MSCI 2024 Annual Report::p66` | Index +9.9%: asset-based fees +17.9%, recurring +8.3%, non-recurring -29.4%; Foxberry/FX adj +10.0% |
| `Q04` | `digital_prose` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p3` | Founded 1941; NYSE `MSM` since 1995; 2.4M SKUs from 3,000+ suppliers |
| `Q05` | `complex_table` | `FY24_Q4_Consolidated_Financial_Statements::p4` | GAAP `$93,736M` (`$6.08`); Adj `+$10,246M` (`+$0.67`, tax `$(10,246)M`); Non-GAAP `$103,982M` (`$6.75`) |
| `Q06` | `complex_table` | `2025032701037::p4` | `US$'000`: Product `3,779,546`; Collab `30,695`; Total rev `3,810,241`; R&D `1,953,295` |
| `Q07` | `complex_table` | `2024-Annual-Comprehensive-Financial-Report::p133` | Highest ending Net Position: 2021 at `$1,038,684,146` (vs `$990,935,503` in 2024) |
| `Q08` | `complex_table` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p28` | FY24 (`$K`): Operating cash flow `$410,696`; CapEx `$(99,406)`; FCF `$311,290`; FCF conv `122%` |
| `Q09` | `visual_chart` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p14` | Ordinary Dividend (grey) `41%`; Share Repurchases `22%`; Capex `18%`; Special Div `12%`; M&A `7%` |
| `Q10` | `visual_chart` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p13` | Operating Cash Flow peaked in 2023 near `~$700M`, returned to `~$410M` in 2024 |
| `Q11` | `visual_chart` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p5` | Large (>250): `1%` count / `39%` rev potential; Very Small (1–9): `86%` count / `16%` rev potential |
| `Q12` | `visual_chart` | `MSC_General_Investor_Presentation_Fiscal_2024_Q4::p20` | 1Q'24 `(0)%`, 2Q'24 `(3)%`, 3Q'24 `(7)%`, 4Q'24 `(8)%`; May has steepest negative bar |
| `Q13` | `visual_chart` | `MSCI 2024 Annual Report::p52` | Dec 31, 2024: (1) MSCI `$244`, (2) S&P 500 `$197`, (3) MSCI USA Financials `$176` |
| `Q14` | `scanned_page` | `Annual-Audit-Report-2023-2024::p4` | 30 June 2024 (Rupees): Total Assets `133,130,134`; Cash & Bank `36,996,605`; Restricted Funds `72,714,296` |
| `Q15` | `scanned_page` | `Annual-Audit-Report-2023-2024::p3` | Engagement partner: Arslan Ahmed; Date: December 11, 2024 (Karachi; UDIN `AR202410311fHzQOV5BL`) |
| `Q16` | `scanned_page` | `P1648071cc8a050af18c651fbf05a712e93::p9`, `p10` | Frw (FY24): Rev `9,375,662,038`; Exp `7,714,934,542`; Surplus `2,108,164,440`; Assets `2,475,971,190` |
| `Q17` | `scanned_page` | `P1648071cc8a050af18c651fbf05a712e93::p48` | Both tenders: `174` days taken vs `114` days allowed (`60`-day delay); combined `929,544,622 Frw` |
| `Q18` | `calculation` | `FY24_Q4_Consolidated_Financial_Statements::p1` | Services share `24.59%` (`$96,169M / $391,035M`); YoY growth `+$10,969M` (`+12.87%`) |
| `Q19` | `calculation` | `MSCI 2024 Annual Report::p3`, `p81` | FY24 op margin `53.52%` (`$1,528,518K / $2,856,128K`); YoY rev `+$327,208K` (`+12.94%`) |
| `Q20` | `calculation` | `Annual-Audit-Report-2023-2024::p5` | Funds Utilized `+$119,591,172` (`+80.37%`); Projects `98.13%` vs Operating Costs `1.87%` |
| `Q21` | `out_of_scope` | `[]` | `NOT_COVERED` *(Tesla FY2024 — wrong company)* |
| `Q22` | `out_of_scope` | `[]` | `NOT_COVERED` *(MSCI FY2026 forecast + investment advice)* |
| `Q23` | `out_of_scope` | `[]` | `NOT_COVERED` *(NVIDIA FY2025 — wrong company)* |
| `Q24` | `out_of_scope` | `[]` | `NOT_COVERED` *(City of El Paso FY2025 — wrong fiscal year)* |

---

## 4. Key Findings & Handoff to Step 5/6

- **Aligned team benchmark:** All 24 shared questions (`b102fee`) pass `validate_questions.py` with `0` errors in `0.019s`, covering `7 / 7` PDFs and all `6` edge-case categories.
- **Note on `Q20`:** Calculation `Q20` tests arithmetic directly on a **zero-text scanned statement** (`Annual-Audit-Report-2023-2024::p5`), making it an extra-strict test of Vision-First reading + math combined.
- **Handoff:** Our 450-page `colqwen2_4bit` index from Step 5 already covers these exact 450 pages (`manifest.json`), so no re-indexing is needed before running Step 6.
