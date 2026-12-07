"""Index loading and ColBERT MaxSim multi-vector page retrieval."""

from __future__ import annotations

import json
import time
from typing import Any

import torch

from src.core.config import settings


def load_index(run_name: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[torch.Tensor]]:
    """Load saved indexing metrics, page metadata, and embeddings for a run."""
    index_dir = settings.data_dir / "index" / run_name
    metrics = json.loads((index_dir / "metrics.json").read_text(encoding="utf-8"))
    saved = torch.load(index_dir / "embeddings.pt", map_location="cpu", weights_only=False)
    return metrics, saved["pages"], saved["embeddings"]


def maxsim_score(query_emb: torch.Tensor, doc_embs: list[torch.Tensor]) -> list[float]:
    """Compute ColBERT MaxSim between query [Tq, D] and each page tensor [Tp, D]."""
    q = query_emb.to(dtype=torch.float32, device="cpu")
    scores: list[float] = []
    for doc_emb in doc_embs:
        d = doc_emb.to(dtype=torch.float32, device="cpu")
        sim_matrix = torch.matmul(q, d.T)  # [Tq, Tp]
        score = float(sim_matrix.max(dim=1).values.sum().item())
        scores.append(score)
    return scores


def retrieve_top_k(
    query: str,
    model: Any,
    processor: Any,
    device: torch.device,
    pages: list[dict],
    doc_embs: list[torch.Tensor],
    top_k: int = 5,
) -> tuple[list[dict], float]:
    """Encode a query and return the top-k matching pages with MaxSim scores."""
    t0 = time.perf_counter()
    batch_queries = processor.process_queries([query]).to(device)
    with torch.no_grad():
        q_emb = model(**batch_queries)[0].detach().cpu()

    scores = maxsim_score(q_emb, doc_embs)
    ranked = sorted(zip(scores, pages, strict=True), key=lambda x: x[0], reverse=True)[:top_k]
    latency_s = round(time.perf_counter() - t0, 3)

    hits = [
        {
            "rank": rank,
            "score": round(score, 4),
            "page_id": page["page_id"],
            "doc_id": page["doc_id"],
            "filename": page["filename"],
            "page_num": page["page_num"],
            "image_path": page["image_path"],
        }
        for rank, (score, page) in enumerate(ranked, start=1)
    ]
    return hits, latency_s
