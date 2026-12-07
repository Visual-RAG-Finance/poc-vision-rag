"""Step 1: Render financial PDFs directly into page PNGs + manifest.json (zero OCR/parsing)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pymupdf
from tqdm import tqdm

from src.core.config import settings


def render_pdfs(pdf_dir: Path, out_dir: Path, dpi: int) -> list[dict]:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir.resolve()}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    t0 = time.perf_counter()
    for pdf_path in pdf_files:
        doc_id = pdf_path.stem
        doc_out = out_dir / doc_id
        doc_out.mkdir(parents=True, exist_ok=True)

        with pymupdf.open(pdf_path) as doc:
            for page_idx in tqdm(range(len(doc)), desc=f"Rendering {pdf_path.name}", unit="page"):
                page = doc[page_idx]
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                page_num = page_idx + 1
                img_path = doc_out / f"page_{page_num:04d}.png"
                pix.save(img_path)

                manifest.append(
                    {
                        "page_id": f"{doc_id}::p{page_num}",
                        "doc_id": doc_id,
                        "filename": pdf_path.name,
                        "page_num": page_num,
                        "image_path": str(img_path.as_posix()),
                        "width": pix.width,
                        "height": pix.height,
                        "dpi": dpi,
                    }
                )

    elapsed = round(time.perf_counter() - t0, 2)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dpi": dpi,
                "num_pdfs": len(pdf_files),
                "num_pages": len(manifest),
                "render_seconds": elapsed,
                "pages": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Rendered {len(manifest)} pages from {len(pdf_files)} PDFs "
        f"in {elapsed}s -> {manifest_path}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDFs to page PNGs for Vision-First RAG.")
    parser.add_argument("--pdf-dir", type=Path, default=settings.data_dir / "pdfs")
    parser.add_argument("--out-dir", type=Path, default=settings.data_dir / "pages")
    parser.add_argument("--dpi", type=int, default=settings.render_dpi)
    args = parser.parse_args()
    render_pdfs(args.pdf_dir, args.out_dir, args.dpi)


if __name__ == "__main__":
    main()
