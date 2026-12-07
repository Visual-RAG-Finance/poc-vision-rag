"""Step 4: Run the 20-25 edge-case financial question benchmark and export JSON + CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.core.config import settings
from src.core.model_loader import load_retriever, unload_retriever
from src.qa.vlm import ask_local_vlm
from src.retrieval.retriever import load_index, retrieve_top_k


def summarize_benchmark_rows(
    rows: list[dict],
    *,
    run_name: str,
    model_id: str,
    quant: str,
) -> dict:
    """Compute aggregate retrieval and VLM refusal metrics from per-question rows."""
    answerable = [r for r in rows if not r["is_out_of_scope"]]
    out_of_scope = [r for r in rows if r["is_out_of_scope"]]
    cat_stats: dict[str, list[float]] = defaultdict(list)
    for r in answerable:
        cat_stats[r["category"]].append(float(r["hit_at_5"]))

    n = len(answerable)
    oos_n = len(out_of_scope)
    vlm_answered_oos = [r for r in out_of_scope if r.get("vlm_answer")]
    refusals = sum(
        1 for r in vlm_answered_oos if r["vlm_answer"].strip().upper().startswith("NOT_COVERED")
    )
    vlm_times = [r["vlm_seconds"] for r in rows if r.get("vlm_seconds") is not None]

    return {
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
        "avg_retrieval_seconds": round(sum(r["retrieval_seconds"] for r in rows) / len(rows), 3)
        if rows
        else None,
        "avg_vlm_seconds": round(sum(vlm_times) / len(vlm_times), 3) if vlm_times else None,
        "out_of_scope_refusal_rate": round(refusals / len(vlm_answered_oos), 4)
        if vlm_answered_oos
        else None,
        "hit_at_5_by_category": {
            cat: round(sum(vals) / len(vals), 4) for cat, vals in cat_stats.items()
        },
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
    metrics, pages, doc_embs = load_index(run_name)
    questions: list[dict] = json.loads(questions_path.read_text(encoding="utf-8"))

    # Phase 1: Retrieve top-k pages for all questions while only the retriever is in VRAM.
    model, processor, device = load_retriever(
        model_family=metrics["model_family"],
        quant=metrics["quant"],
        model_id_override=metrics["model_id"],
    )

    retrieved_per_question: list[list[dict]] = []
    rows: list[dict] = []

    try:
        for q in questions:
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
    finally:
        # Release retriever GPU memory before invoking Ollama VLM on 4 GB VRAM GPUs.
        unload_retriever(model, processor)
        model = None
        processor = None

    # Phase 2: Run local Ollama VLM QA with full VRAM available.
    if ask_vlm:
        for row, hits in zip(rows, retrieved_per_question, strict=True):
            answer, vlm_s = ask_local_vlm(
                row["question"],
                hits[:vlm_top_k],
                vlm_model=vlm_model,
                max_image_side=vlm_max_image_side,
            )
            row["vlm_answer"] = answer
            row["vlm_seconds"] = vlm_s

    summary = summarize_benchmark_rows(
        rows,
        run_name=run_name,
        model_id=metrics["model_id"],
        quant=metrics["quant"],
    )

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.results_dir / f"{run_name}_eval.json"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    csv_path = settings.results_dir / f"{run_name}_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved detailed results -> {json_path} & {csv_path}")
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
