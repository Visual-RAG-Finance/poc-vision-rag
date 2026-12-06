# Vision-First RAG Feasibility Findings (`ColPali` / `ColQwen2`)

**Story:** Story 3 — Pair C (Saoly Thang, Tiek Chhunhour)  
**Tickets:** SCRUM-197, SCRUM-206, SCRUM-207, SCRUM-208, SCRUM-209  
**Date:** TBD  

---

## 1. Test Hardware & Corpus

- **GPU / VRAM Tested:** e.g., NVIDIA RTX 3050 Laptop (4 GB VRAM) / ...
- **Corpus:** 6–10 financial PDFs (`___` total pages)
- **Question Set:** 20–25 edge-case financial questions across 6 categories

---

## 2. Indexing Speed, Storage & VRAM Ceiling (`SCRUM-206` / `SCRUM-207`)

| Run | Model | Quant | Batch | Pages Indexed | OOM? | Peak VRAM (MB) | Sec / Page | Avg Vectors / Page | Index Disk (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `colqwen2_4bit` | `vidore/colqwen2-v1.0` | 4-bit NF4 | 1 | | | | | | |
| `colqwen2_fp16` | `vidore/colqwen2-v1.0` | FP16 | 1 | | | | | | |
| `colpali_4bit` | `vidore/colpali-v1.3` | 4-bit NF4 | 1 | | | | | | |

---

## 3. Retrieval & VLM QA Accuracy by Category (`SCRUM-208`)

| Category | Count | Hit@1 | Hit@5 | MRR | VLM Answer Accuracy | Notes / Failure Modes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Digital prose & multi-page | 4 | | | | | |
| Complex financial tables | 4 | | | | | |
| Visual-only charts | 5 | | | | | |
| Scanned PDF pages | 4 | | | | | |
| Multi-value calculations | 3 | | | | | |
| Out-of-scope / near-miss traps | 4–5 | — | — | — | *(Refusal rate)* | |
| **Overall** | **20–25** | | | | | |

---

## 4. Go / No-Go Verdict vs. Stories 1 & 2 (`SCRUM-209`)

- **Recommendation:** `[GO / DEFER TO PHASE 2 / HYBRID]`
- **Why (Accuracy vs. Hardware Reality):**
  - ...
- **Key Risks & Mitigations:**
  - ...
