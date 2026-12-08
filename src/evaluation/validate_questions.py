"""Step 4: Validate benchmark questions against manifest.json with coverage & timing."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.config import settings
from src.core.progress import log_progress

ALLOWED_CATEGORIES = {
    "digital_prose",
    "complex_table",
    "visual_chart",
    "scanned_page",
    "calculation",
    "out_of_scope",
}


def validate_questions(
    questions_path: Path,
    manifest_path: Path,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Validate benchmark question schema, page_ids, and corpus coverage."""
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    log_progress(f"Step 4 (Validate Questions): checking {questions_path} against {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid_page_ids: dict[str, dict[str, Any]] = {p["page_id"]: p for p in manifest["pages"]}
    all_doc_ids = set(manifest["per_pdf"].keys())

    questions: list[dict[str, Any]] = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError(f"Expected a JSON list in {questions_path}")

    errors: list[str] = []
    seen_ids: set[str] = set()
    counts_by_category: Counter[str] = Counter()
    counts_by_doc: Counter[str] = Counter()
    answerable_count = 0
    oos_count = 0

    required_keys = {"id", "category", "question", "expected_page_ids", "expected_answer"}

    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            errors.append(f"Item {idx}: expected object, got {type(q).__name__}")
            continue

        missing = required_keys - set(q.keys())
        if missing:
            errors.append(f"Item {idx} ({q.get('id', '?')}): missing keys {sorted(missing)}")
            continue

        qid = str(q["id"]).strip()
        cat = str(q["category"]).strip()
        qtext = str(q["question"]).strip()
        ans = str(q["expected_answer"]).strip()
        page_ids = q["expected_page_ids"]

        if not qid:
            errors.append(f"Item {idx}: empty id")
        elif qid in seen_ids:
            errors.append(f"{qid}: duplicate question id")
        seen_ids.add(qid)

        if cat not in ALLOWED_CATEGORIES:
            errors.append(f"{qid}: invalid category '{cat}'")
        counts_by_category[cat] += 1

        if not qtext:
            errors.append(f"{qid}: empty question text")
        if not ans:
            errors.append(f"{qid}: empty expected_answer")
        if not isinstance(page_ids, list):
            errors.append(f"{qid}: expected_page_ids must be a list")
            continue

        if cat == "out_of_scope":
            oos_count += 1
            if page_ids:
                errors.append(f"{qid}: out_of_scope must have empty expected_page_ids")
            if not ans.upper().startswith("NOT_COVERED"):
                errors.append(f"{qid}: out_of_scope expected_answer must start with NOT_COVERED")
        else:
            answerable_count += 1
            if not page_ids:
                errors.append(f"{qid}: answerable question must have >= 1 expected_page_ids")
            referenced_docs: set[str] = set()
            for pid in page_ids:
                if pid not in valid_page_ids:
                    errors.append(f"{qid}: unknown page_id '{pid}' (not in manifest.json)")
                else:
                    referenced_docs.add(valid_page_ids[pid]["doc_id"])
            for doc_id in referenced_docs:
                counts_by_doc[doc_id] += 1

    if errors:
        for err in errors:
            log_progress(f"Validation ERROR: {err}")
        raise ValueError(f"Question validation failed with {len(errors)} error(s): {errors}")

    covered_docs = sorted(counts_by_doc.keys())
    uncovered_docs = sorted(all_doc_ids - set(covered_docs))
    validation_seconds = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")

    report: dict[str, Any] = {
        "started_at": started_at,
        "completed_at": completed_at,
        "validation_seconds": validation_seconds,
        "questions_path": str(questions_path.as_posix()),
        "manifest_path": str(manifest_path.as_posix()),
        "total_questions": len(questions),
        "answerable_questions": answerable_count,
        "out_of_scope_questions": oos_count,
        "counts_by_category": dict(sorted(counts_by_category.items())),
        "counts_by_doc": {doc_id: counts_by_doc.get(doc_id, 0) for doc_id in sorted(all_doc_ids)},
        "covered_docs": covered_docs,
        "uncovered_docs": uncovered_docs,
        "errors": [],
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_progress(
        f"Validated {len(questions)} questions "
        f"(answerable={answerable_count}, out_of_scope={oos_count}, "
        f"covered_docs={len(covered_docs)}/{len(all_doc_ids)}) in {validation_seconds}s"
    )
    if out_path is not None:
        log_progress(f"Saved validation report -> {out_path}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate data/questions.json against data/pages/manifest.json."
    )
    parser.add_argument("--questions", type=Path, default=settings.data_dir / "questions.json")
    parser.add_argument(
        "--manifest", type=Path, default=settings.data_dir / "pages" / "manifest.json"
    )
    parser.add_argument(
        "--out", type=Path, default=settings.results_dir / "step4_questions_validation.json"
    )
    args = parser.parse_args()
    validate_questions(
        questions_path=args.questions,
        manifest_path=args.manifest,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
