"""Step 2: Index rendered page PNGs with ColQwen2 or ColPali and log VRAM/time/storage metrics."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from tqdm import tqdm

from src.core.config import settings
from src.core.model_loader import (
    ModelFamily,
    QuantMode,
    get_gpu_stats_mb,
    is_cuda_oom_error,
    load_retriever,
    resolve_model_id,
    unload_retriever,
)
from src.core.progress import log_progress


def build_per_pdf_metrics(
    indexed_pages: list[dict[str, Any]],
    embeddings: list[torch.Tensor],
    per_pdf_seconds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Aggregate indexed page count, vectors, and indexing time per source PDF."""
    grouped_pages: dict[str, int] = defaultdict(int)
    grouped_vectors: dict[str, int] = defaultdict(int)
    doc_filenames: dict[str, str] = {}

    for meta, emb in zip(indexed_pages, embeddings, strict=True):
        doc_id = meta["doc_id"]
        grouped_pages[doc_id] += 1
        grouped_vectors[doc_id] += int(emb.shape[0])
        doc_filenames[doc_id] = meta.get("filename", f"{doc_id}.pdf")

    per_pdf: dict[str, dict[str, Any]] = {}
    for doc_id in grouped_pages:
        count = grouped_pages[doc_id]
        vecs = grouped_vectors[doc_id]
        secs = round(per_pdf_seconds.get(doc_id, 0.0), 2)
        per_pdf[doc_id] = {
            "filename": doc_filenames[doc_id],
            "pages_indexed": count,
            "index_seconds": secs,
            "index_minutes": round(secs / 60.0, 2),
            "sec_per_page": round(secs / count, 3) if count else None,
            "total_vectors": vecs,
            "avg_vectors_per_page": round(vecs / count, 1) if count else 0.0,
        }
    return per_pdf


def _save_checkpoint(
    out_dir: Path,
    indexed_pages: list[dict[str, Any]],
    embeddings: list[torch.Tensor],
    per_pdf_seconds: dict[str, float],
    *,
    model_family: ModelFamily,
    model_id: str,
    quant: QuantMode,
    batch_size: int,
    render_dpi: int | None,
    total_pages_requested: int,
    oom_error: str | None,
    load_seconds: float,
    index_seconds: float,
    load_vram: dict[str, float],
    peak_vram: dict[str, float],
    started_at: str | None = None,
) -> dict[str, Any]:
    emb_path = out_dir / "embeddings.pt"
    torch.save({"pages": indexed_pages, "embeddings": embeddings}, emb_path)

    total_vectors = sum(int(e.shape[0]) for e in embeddings)
    vector_dim = int(embeddings[0].shape[1]) if embeddings else 0
    disk_mb = round(emb_path.stat().st_size / (1024**2), 2)
    ram_mb = round(sum(e.element_size() * e.nelement() for e in embeddings) / (1024**2), 2)
    num_indexed = len(indexed_pages)
    per_pdf = build_per_pdf_metrics(indexed_pages, embeddings, per_pdf_seconds)

    metrics: dict[str, Any] = {
        "started_at": started_at,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model_family": model_family,
        "model_id": model_id,
        "quant": quant,
        "batch_size": batch_size,
        "render_dpi": render_dpi,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_pages_requested": total_pages_requested,
        "pages_indexed": num_indexed,
        "oom_error": oom_error,
        "load_seconds": load_seconds,
        "index_seconds": round(index_seconds, 2),
        "total_wall_seconds": round(load_seconds + index_seconds, 2),
        "index_minutes": round(index_seconds / 60.0, 2),
        "sec_per_page": round(index_seconds / num_indexed, 3) if num_indexed else None,
        "pages_per_min": round((num_indexed / index_seconds) * 60, 2)
        if index_seconds > 0
        else None,
        "load_vram_mb": load_vram,
        "peak_vram_mb": peak_vram,
        "total_vectors": total_vectors,
        "avg_vectors_per_page": round(total_vectors / num_indexed, 1) if num_indexed else 0.0,
        "vector_dim": vector_dim,
        "index_disk_mb": disk_mb,
        "index_ram_mb": ram_mb,
        "per_pdf": per_pdf,
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def index_pages(
    manifest_path: Path,
    out_dir: Path,
    model_family: ModelFamily,
    quant: QuantMode,
    batch_size: int,
    max_pages: int | None = None,
    model_id_override: str | None = None,
    resume: bool = False,
    checkpoint_every: int = settings.checkpoint_every_pages,
    doc_filter: list[str] | None = None,
) -> dict[str, Any]:
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = manifest_data["pages"]
    render_dpi: int | None = manifest_data.get("dpi")

    if doc_filter:
        lowered = [f.lower() for f in doc_filter]
        pages = [
            p
            for p in pages
            if any(
                flt in p["doc_id"].lower() or flt in p.get("filename", "").lower()
                for flt in lowered
            )
        ]

    if max_pages is not None:
        pages = pages[:max_pages]

    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = resolve_model_id(model_family, model_id_override)

    embeddings: list[torch.Tensor] = []
    indexed_pages: list[dict[str, Any]] = []
    per_pdf_seconds: dict[str, float] = defaultdict(float)
    prior_index_seconds = 0.0
    indexed_ids: set[str] = set()

    emb_path = out_dir / "embeddings.pt"
    metrics_path = out_dir / "metrics.json"
    if resume and emb_path.exists():
        saved = torch.load(emb_path, map_location="cpu", weights_only=False)
        indexed_pages = list(saved.get("pages", []))
        embeddings = list(saved.get("embeddings", []))
        indexed_ids = {p["page_id"] for p in indexed_pages}
        if metrics_path.exists():
            prior_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            prior_index_seconds = float(prior_metrics.get("index_seconds", 0.0))
            for doc_id, stats in prior_metrics.get("per_pdf", {}).items():
                per_pdf_seconds[doc_id] = float(stats.get("index_seconds", 0.0))
        log_progress(
            f"Resuming run '{out_dir.name}': loaded {len(indexed_pages)} already-indexed pages."
        )

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    remaining_pages = [p for p in pages if p["page_id"] not in indexed_ids]

    log_progress(
        f"Step 5 (Index Pages): run='{out_dir.name}' | model={model_family} ({model_id}) | "
        f"quant={quant} | batch_size={batch_size} | "
        f"pages={len(remaining_pages)}/{len(pages)} remaining"
    )
    t_load = time.perf_counter()
    model: Any = None
    processor: Any = None
    oom_error: str | None = None
    load_vram: dict[str, float] = get_gpu_stats_mb()

    try:
        model, processor, device = load_retriever(model_family, quant, model_id_override)
    except Exception as exc:
        if is_cuda_oom_error(exc):
            load_seconds = round(time.perf_counter() - t_load, 2)
            oom_error = f"CUDA OOM during model load ({model_id}, quant={quant}): {exc}"
            log_progress(f"[OOM CEILING HIT DURING LOAD] {oom_error}")
            metrics = _save_checkpoint(
                out_dir,
                indexed_pages,
                embeddings,
                per_pdf_seconds,
                model_family=model_family,
                model_id=model_id,
                quant=quant,
                batch_size=batch_size,
                render_dpi=render_dpi,
                total_pages_requested=len(pages),
                oom_error=oom_error,
                load_seconds=load_seconds,
                index_seconds=prior_index_seconds,
                load_vram=get_gpu_stats_mb(),
                peak_vram=get_gpu_stats_mb(),
                started_at=started_at,
            )
            log_progress(
                f"Indexing aborted (OOM during load): {metrics['pages_indexed']}/{len(pages)} "
                f"pages -> {out_dir}"
            )
            print("\n=== Indexing Metrics ===")
            print(json.dumps(metrics, indent=2))
            return metrics
        raise

    load_seconds = round(time.perf_counter() - t_load, 2)
    load_vram = get_gpu_stats_mb()
    log_progress(f"Loaded retriever in {load_seconds}s | VRAM: {load_vram}")

    t_index = time.perf_counter()
    pages_since_checkpoint = 0
    prev_doc_id: str | None = None

    try:
        for start in tqdm(
            range(0, len(remaining_pages), batch_size), desc="Indexing pages", unit="batch"
        ):
            batch_meta = remaining_pages[start : start + batch_size]
            t_batch = time.perf_counter()
            images = [Image.open(p["image_path"]).convert("RGB") for p in batch_meta]

            batch_inputs = processor.process_images(images).to(device)
            with torch.no_grad():
                batch_embs = model(**batch_inputs)

            batch_elapsed = time.perf_counter() - t_batch
            per_item_elapsed = batch_elapsed / len(batch_meta)

            for emb, meta in zip(batch_embs, batch_meta, strict=True):
                # Store as float16 on CPU to keep disk/RAM measurements realistic and consistent
                embeddings.append(emb.detach().to(device="cpu", dtype=torch.float16))
                indexed_pages.append(meta)
                per_pdf_seconds[meta["doc_id"]] += per_item_elapsed

            pages_since_checkpoint += len(batch_meta)
            current_doc_id = batch_meta[-1]["doc_id"]
            doc_changed = prev_doc_id is not None and current_doc_id != prev_doc_id
            prev_doc_id = current_doc_id

            del batch_inputs, batch_embs, images
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if checkpoint_every > 0 and (pages_since_checkpoint >= checkpoint_every or doc_changed):
                elapsed_s = prior_index_seconds + (time.perf_counter() - t_index)
                ckpt_peak = get_gpu_stats_mb()
                _save_checkpoint(
                    out_dir,
                    indexed_pages,
                    embeddings,
                    per_pdf_seconds,
                    model_family=model_family,
                    model_id=model_id,
                    quant=quant,
                    batch_size=batch_size,
                    render_dpi=render_dpi,
                    total_pages_requested=len(pages),
                    oom_error=None,
                    load_seconds=load_seconds,
                    index_seconds=elapsed_s,
                    load_vram=load_vram,
                    peak_vram=ckpt_peak,
                    started_at=started_at,
                )
                pct = (len(indexed_pages) / len(pages)) * 100 if pages else 100.0
                sec_p = elapsed_s / len(indexed_pages) if indexed_pages else 0.0
                log_progress(
                    f"Checkpoint: {len(indexed_pages)}/{len(pages)} pages ({pct:.1f}%) | "
                    f"last={batch_meta[-1]['filename']} p.{batch_meta[-1]['page_num']} | "
                    f"elapsed={elapsed_s:.1f}s ({sec_p:.2f}s/p) | "
                    f"peak VRAM={ckpt_peak['peak_allocated_mb']:.0f}/"
                    f"{ckpt_peak['peak_reserved_mb']:.0f} MiB",
                    use_tqdm=True,
                )
                pages_since_checkpoint = 0
    except Exception as exc:
        if is_cuda_oom_error(exc):
            oom_error = f"CUDA OOM at page {len(indexed_pages) + 1}/{len(pages)}: {exc}"
            log_progress(f"[OOM CEILING HIT] {oom_error}", use_tqdm=True)
        else:
            raise
    finally:
        total_index_seconds = prior_index_seconds + (time.perf_counter() - t_index)
        peak_vram = get_gpu_stats_mb()
        unload_retriever(model, processor)

    metrics = _save_checkpoint(
        out_dir,
        indexed_pages,
        embeddings,
        per_pdf_seconds,
        model_family=model_family,
        model_id=model_id,
        quant=quant,
        batch_size=batch_size,
        render_dpi=render_dpi,
        total_pages_requested=len(pages),
        oom_error=oom_error,
        load_seconds=load_seconds,
        index_seconds=total_index_seconds,
        load_vram=load_vram,
        peak_vram=peak_vram,
        started_at=started_at,
    )
    log_progress(
        f"Indexing finished: {metrics['pages_indexed']}/{len(pages)} pages in "
        f"{metrics['total_wall_seconds']}s wall ({metrics['sec_per_page']}s/p, "
        f"{metrics['index_disk_mb']} MB) -> {out_dir}"
    )
    print("\n=== Indexing Metrics ===")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Index page PNGs with ColQwen2 or ColPali.")
    parser.add_argument(
        "--manifest", type=Path, default=settings.data_dir / "pages" / "manifest.json"
    )
    parser.add_argument("--model", choices=["colqwen2", "colpali"], default="colqwen2")
    parser.add_argument("--quant", choices=["4bit", "fp16", "bf16", "cpu"], default="4bit")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--max-pages", type=int, default=None, help="Optional limit for quick smoke tests."
    )
    parser.add_argument(
        "--run-name", type=str, required=True, help="Subfolder name under data/index/."
    )
    parser.add_argument("--model-id", type=str, default=None, help="Optional HF model ID override.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing checkpoint in data/index/<run-name>/.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=settings.checkpoint_every_pages,
        help="Save checkpoint every N pages (0 disables periodic checkpoints).",
    )
    parser.add_argument(
        "--doc-filter",
        type=str,
        default=None,
        help="Optional comma-separated substrings to filter doc_id/filename.",
    )
    args = parser.parse_args()

    doc_filter = (
        [item.strip() for item in args.doc_filter.split(",") if item.strip()]
        if args.doc_filter
        else None
    )
    out_dir = settings.data_dir / "index" / args.run_name
    index_pages(
        manifest_path=args.manifest,
        out_dir=out_dir,
        model_family=args.model,
        quant=args.quant,
        batch_size=args.batch_size,
        max_pages=args.max_pages,
        model_id_override=args.model_id,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        doc_filter=doc_filter,
    )


if __name__ == "__main__":
    main()
