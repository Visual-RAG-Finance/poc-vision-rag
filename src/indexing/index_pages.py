"""Step 2: Index rendered page PNGs with ColQwen2 or ColPali and log VRAM/time/storage metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from src.core.config import settings
from src.core.model_loader import (
    ModelFamily,
    QuantMode,
    get_gpu_stats_mb,
    load_retriever,
    resolve_model_id,
)


def index_pages(
    manifest_path: Path,
    out_dir: Path,
    model_family: ModelFamily,
    quant: QuantMode,
    batch_size: int,
    max_pages: int | None = None,
    model_id_override: str | None = None,
) -> dict:
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages: list[dict] = manifest_data["pages"]
    if max_pages is not None:
        pages = pages[:max_pages]

    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = resolve_model_id(model_family, model_id_override)

    print(f"Loading {model_family} ({model_id}) in quant={quant}...")
    t_load = time.perf_counter()
    model, processor, device = load_retriever(model_family, quant, model_id_override)
    load_seconds = round(time.perf_counter() - t_load, 2)
    load_vram = get_gpu_stats_mb()
    print(f"Loaded in {load_seconds}s | VRAM: {load_vram}")

    embeddings: list[torch.Tensor] = []
    indexed_pages: list[dict] = []
    oom_error: str | None = None

    t_index = time.perf_counter()
    try:
        for start in tqdm(range(0, len(pages), batch_size), desc="Indexing pages", unit="batch"):
            batch_meta = pages[start : start + batch_size]
            images = [Image.open(p["image_path"]).convert("RGB") for p in batch_meta]

            batch_inputs = processor.process_images(images).to(device)
            with torch.no_grad():
                batch_embs = model(**batch_inputs)

            for emb, meta in zip(batch_embs, batch_meta, strict=True):
                # Store as float16 on CPU to keep disk/RAM measurements realistic and consistent
                embeddings.append(emb.detach().to(device="cpu", dtype=torch.float16))
                indexed_pages.append(meta)

            del batch_inputs, batch_embs, images
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError as exc:
        oom_error = f"CUDA OOM at page {len(indexed_pages) + 1}/{len(pages)}: {exc}"
        print(f"\n[OOM CEILING HIT] {oom_error}")

    index_seconds = round(time.perf_counter() - t_index, 2)
    peak_vram = get_gpu_stats_mb()

    emb_path = out_dir / "embeddings.pt"
    torch.save({"pages": indexed_pages, "embeddings": embeddings}, emb_path)

    total_vectors = sum(int(e.shape[0]) for e in embeddings)
    vector_dim = int(embeddings[0].shape[1]) if embeddings else 0
    disk_mb = round(emb_path.stat().st_size / (1024**2), 2)
    ram_mb = round(sum(e.element_size() * e.nelement() for e in embeddings) / (1024**2), 2)
    num_indexed = len(indexed_pages)

    metrics = {
        "model_family": model_family,
        "model_id": model_id,
        "quant": quant,
        "batch_size": batch_size,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_pages_requested": len(pages),
        "pages_indexed": num_indexed,
        "oom_error": oom_error,
        "load_seconds": load_seconds,
        "index_seconds": index_seconds,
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
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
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
    args = parser.parse_args()

    out_dir = settings.data_dir / "index" / args.run_name
    index_pages(
        manifest_path=args.manifest,
        out_dir=out_dir,
        model_family=args.model,
        quant=args.quant,
        batch_size=args.batch_size,
        max_pages=args.max_pages,
        model_id_override=args.model_id,
    )


if __name__ == "__main__":
    main()
