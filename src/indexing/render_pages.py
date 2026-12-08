"""Step 1: Render financial PDFs directly into page PNGs + manifest.json (zero OCR/parsing)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pymupdf
from PIL import Image
from tqdm import tqdm

from src.core.config import settings
from src.core.progress import log_progress


def render_pdfs(
    pdf_dir: Path,
    out_dir: Path,
    dpi: int,
    skip_existing: bool = False,
    max_image_side: int | None = None,
) -> list[dict]:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir.resolve()}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    per_pdf_summary: dict[str, dict] = {}
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    total_png_bytes = 0
    t0 = time.perf_counter()
    log_progress(f"Step 3 (Render Pages): {len(pdf_files)} PDFs at {dpi} DPI -> {out_dir}")
    for idx, pdf_path in enumerate(pdf_files, start=1):
        doc_id = pdf_path.stem
        doc_out = out_dir / doc_id
        doc_out.mkdir(parents=True, exist_ok=True)

        t_pdf = time.perf_counter()
        embedded_text_pages = 0
        skipped_pages = 0
        pdf_png_bytes = 0

        with pymupdf.open(pdf_path) as doc:
            page_count = len(doc)
            for page_idx in tqdm(range(page_count), desc=f"Rendering {pdf_path.name}", unit="page"):
                page = doc[page_idx]
                page_num = page_idx + 1
                img_path = doc_out / f"page_{page_num:04d}.png"
                has_text = bool(page.get_text("text").strip())
                if has_text:
                    embedded_text_pages += 1

                if skip_existing and img_path.exists():
                    with Image.open(img_path) as existing_img:
                        width, height = existing_img.size
                    skipped_pages += 1
                else:
                    pix = page.get_pixmap(matrix=matrix, alpha=False)
                    if max_image_side and max(pix.width, pix.height) > max_image_side:
                        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        img.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
                        img.save(img_path)
                        width, height = img.size
                    else:
                        pix.save(img_path)
                        width, height = pix.width, pix.height

                pdf_png_bytes += img_path.stat().st_size

                manifest.append(
                    {
                        "page_id": f"{doc_id}::p{page_num}",
                        "doc_id": doc_id,
                        "filename": pdf_path.name,
                        "page_num": page_num,
                        "image_path": str(img_path.as_posix()),
                        "width": width,
                        "height": height,
                        "dpi": dpi,
                        "has_embedded_text": has_text,
                    }
                )

        pdf_elapsed = round(time.perf_counter() - t_pdf, 2)
        total_png_bytes += pdf_png_bytes
        sec_per_page = round(pdf_elapsed / page_count, 3) if page_count else None
        png_disk_mb = round(pdf_png_bytes / (1024**2), 2)
        is_scanned = embedded_text_pages == 0 and page_count > 0
        per_pdf_summary[doc_id] = {
            "filename": pdf_path.name,
            "page_count": page_count,
            "embedded_text_pages": embedded_text_pages,
            "image_only_pages": page_count - embedded_text_pages,
            "is_scanned_pdf": is_scanned,
            "skipped_existing_pages": skipped_pages,
            "render_seconds": pdf_elapsed,
            "sec_per_page": sec_per_page,
            "png_disk_mb": png_disk_mb,
        }
        doc_type = "SCANNED" if is_scanned else "digital"
        log_progress(
            f"[{idx}/{len(pdf_files)}] {pdf_path.name}: {page_count} pages in {pdf_elapsed}s "
            f"({sec_per_page}s/p, {png_disk_mb:.2f} MB PNGs, {doc_type})"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    total_sec_per_page = round(elapsed / len(manifest), 3) if manifest else None
    total_png_mb = round(total_png_bytes / (1024**2), 2)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "started_at": started_at,
                "completed_at": completed_at,
                "dpi": dpi,
                "max_image_side": max_image_side,
                "num_pdfs": len(pdf_files),
                "num_pages": len(manifest),
                "render_seconds": elapsed,
                "sec_per_page": total_sec_per_page,
                "pages_per_sec": round(len(manifest) / elapsed, 2) if elapsed > 0 else None,
                "png_disk_mb": total_png_mb,
                "per_pdf": per_pdf_summary,
                "pages": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log_progress(
        f"Rendered {len(manifest)} pages from {len(pdf_files)} PDFs in {elapsed}s "
        f"({total_sec_per_page}s/p, {total_png_mb:.2f} MB) -> {manifest_path}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDFs to page PNGs for Vision-First RAG.")
    parser.add_argument("--pdf-dir", type=Path, default=settings.data_dir / "pdfs")
    parser.add_argument("--out-dir", type=Path, default=settings.data_dir / "pages")
    parser.add_argument("--dpi", type=int, default=settings.render_dpi)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing page PNGs instead of re-rendering them.",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=settings.max_image_side,
        help="Optional max pixel dimension for the longest page side.",
    )
    args = parser.parse_args()
    render_pdfs(
        pdf_dir=args.pdf_dir,
        out_dir=args.out_dir,
        dpi=args.dpi,
        skip_existing=args.skip_existing,
        max_image_side=args.max_image_side,
    )


if __name__ == "__main__":
    main()
