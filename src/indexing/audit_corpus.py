"""Step 2: Audit financial PDFs (page counts, size, digital vs. zero-text scans) with timing."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pymupdf

from src.core.config import settings
from src.core.progress import log_progress

ESTIMATED_4BIT_SEC_PER_PAGE = 2.8


def audit_corpus(pdf_dir: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Inspect all PDFs in ``pdf_dir`` and return corpus telemetry + wall-clock timing."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir.resolve()}")

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    log_progress(f"Step 2 (Audit Corpus): scanning {len(pdf_files)} PDFs in {pdf_dir}")

    per_pdf: dict[str, dict[str, Any]] = {}
    total_pages = 0
    total_size_mb = 0.0
    digital_pdfs = 0
    scanned_pdfs = 0
    total_embedded_text_pages = 0
    total_image_only_pages = 0
    total_landscape_pages = 0

    for idx, pdf_path in enumerate(pdf_files, start=1):
        t_pdf = time.perf_counter()
        doc_id = pdf_path.stem
        file_size_mb = round(pdf_path.stat().st_size / (1024**2), 2)

        embedded_text_pages = 0
        pages_with_images = 0
        landscape_pages = 0
        pdf_title = ""
        first_page_snippet = ""
        with pymupdf.open(pdf_path) as doc:
            page_count = len(doc)
            pdf_title = (doc.metadata.get("title") or "").strip() if doc.metadata else ""
            for page_idx, page in enumerate(doc):
                text = page.get_text("text").strip()
                if text:
                    embedded_text_pages += 1
                    if page_idx == 0:
                        normalized = " ".join(text.split())
                        first_page_snippet = normalized[:120]
                if len(page.get_images(full=False)) > 0:
                    pages_with_images += 1
                if page.rect.width > page.rect.height:
                    landscape_pages += 1

        image_only_pages = page_count - embedded_text_pages
        is_scanned = embedded_text_pages == 0 and page_count > 0
        pdf_seconds = round(time.perf_counter() - t_pdf, 3)
        est_4bit_min = round((page_count * ESTIMATED_4BIT_SEC_PER_PAGE) / 60.0, 2)

        if is_scanned:
            scanned_pdfs += 1
        else:
            digital_pdfs += 1

        total_pages += page_count
        total_size_mb = round(total_size_mb + file_size_mb, 2)
        total_embedded_text_pages += embedded_text_pages
        total_image_only_pages += image_only_pages
        total_landscape_pages += landscape_pages

        per_pdf[doc_id] = {
            "filename": pdf_path.name,
            "pdf_title": pdf_title,
            "first_page_snippet": first_page_snippet,
            "page_count": page_count,
            "file_size_mb": file_size_mb,
            "embedded_text_pages": embedded_text_pages,
            "image_only_pages": image_only_pages,
            "is_scanned_pdf": is_scanned,
            "pages_with_images": pages_with_images,
            "landscape_pages": landscape_pages,
            "estimated_4bit_index_minutes": est_4bit_min,
            "audit_seconds": pdf_seconds,
        }
        doc_type = "SCANNED" if is_scanned else "digital"
        log_progress(
            f"[{idx}/{len(pdf_files)}] {pdf_path.name} -> {page_count} pages | "
            f"{file_size_mb:.2f} MB | {doc_type} (text={embedded_text_pages}, "
            f"image_only={image_only_pages}, landscape={landscape_pages}) | {pdf_seconds}s"
        )

    audit_seconds = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    total_est_4bit_min = round((total_pages * ESTIMATED_4BIT_SEC_PER_PAGE) / 60.0, 1)

    report: dict[str, Any] = {
        "started_at": started_at,
        "completed_at": completed_at,
        "audit_seconds": audit_seconds,
        "num_pdfs": len(pdf_files),
        "total_pages": total_pages,
        "total_size_mb": total_size_mb,
        "digital_pdfs": digital_pdfs,
        "scanned_pdfs": scanned_pdfs,
        "embedded_text_pages": total_embedded_text_pages,
        "image_only_pages": total_image_only_pages,
        "landscape_pages": total_landscape_pages,
        "estimated_4bit_index_minutes": total_est_4bit_min,
        "per_pdf": per_pdf,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_progress(
        f"Audited {len(pdf_files)} PDFs ({total_pages} pages, {total_size_mb} MB) "
        f"[digital={digital_pdfs}, scanned={scanned_pdfs}] in {audit_seconds}s"
    )
    if out_path is not None:
        log_progress(f"Saved corpus audit -> {out_path}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit financial PDFs before rendering.")
    parser.add_argument("--pdf-dir", type=Path, default=settings.data_dir / "pdfs")
    parser.add_argument(
        "--out", type=Path, default=settings.results_dir / "step2_corpus_audit.json"
    )
    args = parser.parse_args()
    audit_corpus(pdf_dir=args.pdf_dir, out_path=args.out)


if __name__ == "__main__":
    main()
