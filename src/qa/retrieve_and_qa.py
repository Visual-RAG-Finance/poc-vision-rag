"""Step 3: Interactive CLI for MaxSim page retrieval + optional local Ollama VLM answering."""

from __future__ import annotations

import argparse

from src.core.config import settings
from src.core.model_loader import load_retriever, unload_retriever
from src.core.progress import log_progress
from src.qa.vlm import ask_local_vlm
from src.retrieval.retriever import load_index, retrieve_top_k


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve top-k pages and optionally ask local VLM."
    )
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--ask-vlm", action="store_true")
    parser.add_argument("--vlm-model", type=str, default=settings.ollama_vlm_model)
    parser.add_argument(
        "--vlm-max-image-side",
        type=int,
        default=settings.vlm_max_image_side,
        help="Max pixel length for page images sent to Ollama VLM (0 disables resizing).",
    )
    args = parser.parse_args()

    log_progress(f"Loading index '{args.run_name}'...")
    metrics, pages, doc_embs = load_index(args.run_name)
    log_progress(
        f"Loading retriever {metrics['model_family']} "
        f"({metrics['model_id']}, quant={metrics['quant']})..."
    )
    model, processor, device = load_retriever(
        model_family=metrics["model_family"],
        quant=metrics["quant"],
        model_id_override=metrics["model_id"],
    )

    try:
        log_progress(f"Retrieving top-{args.top_k} pages across {len(pages)} indexed pages...")
        hits, ret_s = retrieve_top_k(
            query=args.query,
            model=model,
            processor=processor,
            device=device,
            pages=pages,
            doc_embs=doc_embs,
            top_k=args.top_k,
        )
    finally:
        log_progress("Unloading retriever from VRAM...")
        unload_retriever(model, processor)
        model = None
        processor = None

    print(f"\nTop-{args.top_k} pages (retrieval: {ret_s}s):")
    for h in hits:
        print(f"  #{h['rank']} [{h['score']:.4f}] {h['filename']} p.{h['page_num']}")

    if args.ask_vlm:
        log_progress(
            f"Calling local Ollama VLM ({args.vlm_model}, "
            f"max_image_side={args.vlm_max_image_side})..."
        )
        answer, vlm_s = ask_local_vlm(
            args.query,
            hits,
            vlm_model=args.vlm_model,
            max_image_side=args.vlm_max_image_side,
        )
        print(f"\nVLM Answer ({args.vlm_model}, {vlm_s}s):\n{answer}")


if __name__ == "__main__":
    main()
