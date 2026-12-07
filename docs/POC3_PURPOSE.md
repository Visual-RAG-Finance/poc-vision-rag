# Purpose of PoC 3 — Vision-First RAG Feasibility (`ColQwen2`)

*Advisor Presentation Summary — Group 24 (Finance Visual Document RAG Assistant)*

## 1. The One-Sentence Pitch

> **PoC 3 tests whether a "Vision-First RAG" pipeline (`ColQwen2` indexing raw PDF page images directly + local VLM answering—skipping Docling, OCR, and text chunking completely) beats our text-hybrid pipeline on messy financial PDFs, and whether it can physically run on realistic 4–12 GB local hardware.**

---

## 2. Why We Need This PoC (The Research Tension)

In our literature review (`docs/LITERATURE_REVIEW.md` & `docs/SCRUM-189_RESEARCH_NOTES.md`), there are **two competing paradigms** for financial PDFs:

| Paradigm | How It Works | What Literature Shows | Open Risk |
| :--- | :--- | :--- | :--- |
| **Paradigm A — Parse + Hybrid Text + Selective VLM** *(PoC 1 & PoC 2)* | `PyMuPDF + Docling + Tesseract` → `BGE-M3 + BM25 + Reranker` → text LLM + VLM only on visual crops | Fast, small index, fits 4–12 GB GPUs easily | **Can miss visual-only information:** On *FinRAGBench-V* (EMNLP 2025), text retrieval (`BGE-M3`) got only **36.36 Recall@10** on English financial pages because parsers break borderless tables, charts, and degraded scans. |
| **Paradigm B — Vision-First RAG** *(PoC 3)* | Render every PDF page to an image → `ColQwen2` multi-vector patch index → retrieve top-k page images → local `Qwen2.5-VL` answers directly | **Zero OCR/parsing breakage:** On *FinRAGBench-V*, `ColQwen2` jumped to **85.86 Recall@10** (+49.5 points over `BGE-M3`) because it sees charts, layout, `(1,240)` negatives, and scans natively. | **Hardware & scaling cost:** Stores hundreds of patch vectors *per page* (large disk/RAM index), requires heavy GPU VRAM to index, and forces a slow VLM call on *every* query—plus page-level (not cell-level) citations. |

**Why this matters to the advisor:**  
If an advisor asks *"Why did you build a complex Docling + OCR + BGE-M3 + BM25 + Reranker pipeline instead of just using modern Vision-First RAG (`ColQwen2`)?"* (or the reverse: *"Why didn't you use Vision-First RAG?"*), **PoC 3 gives us real empirical proof instead of guessing.**

---

## 3. The 4 Concrete Questions PoC 3 Answers

1. **Accuracy Gain:** Across our 6 financial edge-case categories (prose, complex tables, visual-only charts, clean/skewed scans, multi-value math, out-of-scope traps), how much better—or worse—is Vision-First retrieval & QA compared to PoC 1 & PoC 2 on the **exact same PDFs and questions**?
2. **Hardware Survival (4–12 GB Local Constraint):** Can `ColQwen2` actually index **150–300+ financial pages** on our team's 4 GB RTX 3050 laptop (`4-bit NF4` vs. `FP16`), or where is the exact OOM ceiling?
3. **Storage & Latency Cost:** How many minutes per PDF does indexing take, how many MB of disk/RAM does the multi-vector index consume (`vectors/page × pages`), and what is the end-to-end query latency when every answer requires a VLM?
4. **Architecture Decision (`SCRUM-209` Go / No-Go):** Based on measured evidence, should Group 24:
   - **GO** with Vision-First RAG as our core production pipeline,
   - **DEFER** Vision-First to Phase 2 (proving with numbers why Paradigm A from PoC 1 + PoC 2 is the right production choice for on-premise 4–12 GB hardware), or
   - **HYBRID** (use Vision-First selectively for chart/scan-heavy pages)?

---

## 4. Why Starting with `ColQwen2` Alone Is Scientifically Defensible

If the advisor asks why we tested `ColQwen2` instead of `ColPali`:

- **`ColQwen2` is Apache-2.0 (open, enterprise-safe)** for on-premise corporate deployment, whereas `ColPali` (`PaliGemma-3B`) uses a gated Google Gemma license.
- **`ColQwen2` is the exact model benchmarked in *FinRAGBench-V*** (85.86 Recall@10) and uses dynamic image resolution (`Qwen2-VL`), which preserves dense financial table typography better than `ColPali`'s fixed square resize.
