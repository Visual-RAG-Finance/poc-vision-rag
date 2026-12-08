"""Step 4: Run the 20-25 edge-case financial question benchmark and export JSON + CSV."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.core.config import settings
from src.core.model_loader import load_retriever, unload_retriever
from src.core.progress import log_progress
from src.qa.vlm import ask_local_vlm
from src.retrieval.retriever import load_index, retrieve_top_k


def summarize_benchmark_rows(
    rows: list[dict],
    *,
    run_name: str,
    model_id: str,
    quant: str,
    started_at: str | None = None,
    completed_at: str | None = None,
    retriever_load_seconds: float | None = None,
    total_retrieval_seconds: float | None = None,
    total_vlm_seconds: float | None = None,
    total_benchmark_seconds: float | None = None,
) -> dict:
    """Compute aggregate retrieval, latency, and VLM refusal metrics from per-question rows."""
    answerable = [r for r in rows if not r["is_out_of_scope"]]
    out_of_scope = [r for r in rows if r["is_out_of_scope"]]
    cat_stats: dict[str, list[float]] = defaultdict(list)
    cat_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        cat_rows[r["category"]].append(r)
        if not r["is_out_of_scope"]:
            cat_stats[r["category"]].append(float(r["hit_at_5"]))

    n = len(answerable)
    oos_n = len(out_of_scope)
    vlm_answered_oos = [r for r in out_of_scope if r.get("vlm_answer")]
    refusals = sum(
        1 for r in vlm_answered_oos if r["vlm_answer"].strip().upper().startswith("NOT_COVERED")
    )
    ret_times = [r["retrieval_seconds"] for r in rows if r.get("retrieval_seconds") is not None]
    vlm_times = [r["vlm_seconds"] for r in rows if r.get("vlm_seconds") is not None]
    e2e_times = [
        r["retrieval_seconds"] + r["vlm_seconds"]
        for r in rows
        if r.get("retrieval_seconds") is not None and r.get("vlm_seconds") is not None
    ]

    by_category: dict[str, dict] = {}
    for cat, crows in cat_rows.items():
        c_ans = [r for r in crows if not r["is_out_of_scope"]]
        c_oos = [r for r in crows if r["is_out_of_scope"]]
        c_oos_answered = [r for r in c_oos if r.get("vlm_answer")]
        c_refusals = sum(
            1 for r in c_oos_answered if r["vlm_answer"].strip().upper().startswith("NOT_COVERED")
        )
        c_ret = [r["retrieval_seconds"] for r in crows if r.get("retrieval_seconds") is not None]
        c_vlm = [r["vlm_seconds"] for r in crows if r.get("vlm_seconds") is not None]
        cn = len(c_ans)
        by_category[cat] = {
            "count": len(crows),
            "hit_at_1": round(sum(r["hit_at_1"] for r in c_ans) / cn, 4) if cn else None,
            "hit_at_3": round(sum(r["hit_at_3"] for r in c_ans) / cn, 4) if cn else None,
            "hit_at_5": round(sum(r["hit_at_5"] for r in c_ans) / cn, 4) if cn else None,
            "mrr": round(sum(r["mrr"] for r in c_ans) / cn, 4) if cn else None,
            "avg_retrieval_seconds": round(sum(c_ret) / len(c_ret), 3) if c_ret else None,
            "avg_vlm_seconds": round(sum(c_vlm) / len(c_vlm), 3) if c_vlm else None,
            "out_of_scope_refusal_rate": (
                round(c_refusals / len(c_oos_answered), 4) if c_oos_answered else None
            ),
        }

    return {
        "started_at": started_at,
        "completed_at": completed_at,
        "run_name": run_name,
        "model_id": model_id,
        "quant": quant,
        "total_questions": len(rows),
        "answerable_questions": n,
        "out_of_scope_questions": oos_n,
        "hit_at_1": round(sum(r["hit_at_1"] for r in answerable) / n, 4) if n else None,
        "hit_at_3": round(sum(r["hit_at_3"] for r in answerable) / n, 4) if n else None,
        "hit_at_5": round(sum(r["hit_at_5"] for r in answerable) / n, 4) if n else None,
        "avg_recall_at_k": round(sum(r["recall_at_k"] for r in answerable) / n, 4) if n else None,
        "mrr": round(sum(r["mrr"] for r in answerable) / n, 4) if n else None,
        "retriever_load_seconds": retriever_load_seconds,
        "total_retrieval_seconds": total_retrieval_seconds,
        "total_vlm_seconds": total_vlm_seconds,
        "total_benchmark_seconds": total_benchmark_seconds,
        "avg_retrieval_seconds": round(sum(ret_times) / len(ret_times), 3) if ret_times else None,
        "min_retrieval_seconds": round(min(ret_times), 3) if ret_times else None,
        "max_retrieval_seconds": round(max(ret_times), 3) if ret_times else None,
        "avg_vlm_seconds": round(sum(vlm_times) / len(vlm_times), 3) if vlm_times else None,
        "min_vlm_seconds": round(min(vlm_times), 3) if vlm_times else None,
        "max_vlm_seconds": round(max(vlm_times), 3) if vlm_times else None,
        "avg_end_to_end_seconds": round(sum(e2e_times) / len(e2e_times), 3) if e2e_times else None,
        "out_of_scope_refusal_rate": round(refusals / len(vlm_answered_oos), 4)
        if vlm_answered_oos
        else None,
        "hit_at_5_by_category": {
            cat: round(sum(vals) / len(vals), 4) for cat, vals in cat_stats.items()
        },
        "by_category": by_category,
    }


def evaluate_run(
    run_name: str,
    questions_path: Path,
    top_k: int,
    ask_vlm: bool,
    vlm_top_k: int,
    vlm_model: str,
    vlm_max_image_side: int | None = None,
) -> dict:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t_total = time.perf_counter()

    metrics, pages, doc_embs = load_index(run_name)
    questions: list[dict] = json.loads(questions_path.read_text(encoding="utf-8"))
    log_progress(
        f"Step 6 (Benchmark): run='{run_name}' | {len(questions)} questions | "
        f"top_k={top_k} | ask_vlm={ask_vlm} (vlm={vlm_model}, vlm_top_k={vlm_top_k})"
    )

    # Phase 1: Retrieve top-k pages for all questions while only the retriever is in VRAM.
    log_progress(
        f"Phase 1 (Retrieval): loading {metrics['model_family']} ({metrics['model_id']}, "
        f"quant={metrics['quant']})..."
    )
    t_load = time.perf_counter()
    model, processor, device = load_retriever(
        model_family=metrics["model_family"],
        quant=metrics["quant"],
        model_id_override=metrics["model_id"],
    )
    retriever_load_seconds = round(time.perf_counter() - t_load, 2)
    log_progress(f"Loaded retriever in {retriever_load_seconds}s")

    retrieved_per_question: list[list[dict]] = []
    rows: list[dict] = []
    total_retrieval_seconds = 0.0

    t_ret = time.perf_counter()
    try:
        for idx, q in enumerate(questions, start=1):
            hits, ret_s = retrieve_top_k(
                query=q["question"],
                model=model,
                processor=processor,
                device=device,
                pages=pages,
                doc_embs=doc_embs,
                top_k=top_k,
            )
            retrieved_per_question.append(hits)

            expected = set(q.get("expected_page_ids", []))
            retrieved_ids = [h["page_id"] for h in hits]

            is_out_of_scope = len(expected) == 0
            hit_at_1 = (
                int(bool(expected) and retrieved_ids[:1][0] in expected) if retrieved_ids else 0
            )
            hit_at_3 = int(bool(expected.intersection(retrieved_ids[:3])))
            hit_at_5 = int(bool(expected.intersection(retrieved_ids[:5])))
            recall_at_k = (
                round(len(expected.intersection(retrieved_ids)) / len(expected), 4)
                if expected
                else None
            )

            mrr = 0.0
            if expected:
                for rank, pid in enumerate(retrieved_ids, start=1):
                    if pid in expected:
                        mrr = round(1.0 / rank, 4)
                        break

            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "is_out_of_scope": is_out_of_scope,
                    "expected_page_ids": sorted(expected),
                    "top_k_page_ids": retrieved_ids,
                    "top_1_score": hits[0]["score"] if hits else None,
                    "hit_at_1": None if is_out_of_scope else hit_at_1,
                    "hit_at_3": None if is_out_of_scope else hit_at_3,
                    "hit_at_5": None if is_out_of_scope else hit_at_5,
                    "recall_at_k": recall_at_k,
                    "mrr": None if is_out_of_scope else mrr,
                    "retrieval_seconds": ret_s,
                    "vlm_seconds": None,
                    "vlm_answer": "",
                    "expected_answer": q.get("expected_answer", ""),
                }
            )
            top1_label = f"{hits[0]['filename']} p.{hits[0]['page_num']}" if hits else "none"
            top1_score = hits[0]["score"] if hits else 0.0
            hit_status = (
                "OOS"
                if is_out_of_scope
                else ("HIT@1" if hit_at_1 else ("HIT@5" if hit_at_5 else "MISS"))
            )
            log_progress(
                f"[Phase 1 | Retrieval {idx}/{len(questions)}] {q['id']} ({q['category']}) -> "
                f"top-1: {top1_label} (score={top1_score}) | {hit_status} | {ret_s}s"
            )
    finally:
        total_retrieval_seconds = round(time.perf_counter() - t_ret, 2)
        log_progress(
            f"Phase 1 complete in {total_retrieval_seconds}s — unloading retriever from VRAM..."
        )
        # Release retriever GPU memory before invoking Ollama VLM on 4 GB VRAM GPUs.
        unload_retriever(model, processor)
        model = None
        processor = None

    # Phase 2: Run local Ollama VLM QA with full VRAM available.
    total_vlm_seconds: float | None = None
    if ask_vlm:
        log_progress(
            f"Phase 2 (VLM QA): running {vlm_model} on {len(rows)} questions "
            f"(vlm_top_k={vlm_top_k}, max_image_side={vlm_max_image_side})..."
        )
        t_vlm = time.perf_counter()
        for idx, (row, hits) in enumerate(zip(rows, retrieved_per_question, strict=True), start=1):
            answer, vlm_s = ask_local_vlm(
                row["question"],
                hits[:vlm_top_k],
                vlm_model=vlm_model,
                max_image_side=vlm_max_image_side,
            )
            row["vlm_answer"] = answer
            row["vlm_seconds"] = vlm_s
            single_line = " ".join(answer.split())
            preview = single_line[:77] + "..." if len(single_line) > 80 else single_line
            log_progress(
                f"[Phase 2 | VLM {idx}/{len(rows)}] {row['id']} ({row['category']}) | "
                f"{vlm_s}s | answer: {preview}"
            )
        total_vlm_seconds = round(time.perf_counter() - t_vlm, 2)
        log_progress(f"Phase 2 complete in {total_vlm_seconds}s")

    total_benchmark_seconds = round(time.perf_counter() - t_total, 2)
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")

    summary = summarize_benchmark_rows(
        rows,
        run_name=run_name,
        model_id=metrics["model_id"],
        quant=metrics["quant"],
        started_at=started_at,
        completed_at=completed_at,
        retriever_load_seconds=retriever_load_seconds,
        total_retrieval_seconds=total_retrieval_seconds,
        total_vlm_seconds=total_vlm_seconds,
        total_benchmark_seconds=total_benchmark_seconds,
    )

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.results_dir / f"{run_name}_eval.json"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    csv_path = settings.results_dir / f"{run_name}_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    log_progress(f"Benchmark complete in {total_benchmark_seconds}s -> {json_path} & {csv_path}")
    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Vision-First retrieval + VLM QA benchmark."
    )
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--questions", type=Path, default=settings.data_dir / "questions.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ask-vlm", action="store_true")
    parser.add_argument("--vlm-top-k", type=int, default=3)
    parser.add_argument("--vlm-model", type=str, default=settings.ollama_vlm_model)
    parser.add_argument(
        "--vlm-max-image-side",
        type=int,
        default=settings.vlm_max_image_side,
        help="Max pixel length for page images sent to Ollama VLM (0 disables resizing).",
    )
    args = parser.parse_args()

    evaluate_run(
        run_name=args.run_name,
        questions_path=args.questions,
        top_k=args.top_k,
        ask_vlm=args.ask_vlm,
        vlm_top_k=args.vlm_top_k,
        vlm_model=args.vlm_model,
        vlm_max_image_side=args.vlm_max_image_side,
    )


if __name__ == "__main__":
    main()
