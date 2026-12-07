"""Multi-vector index loading and ColBERT MaxSim page retrieval."""

from src.retrieval.retriever import load_index, maxsim_score, retrieve_top_k

__all__ = ["load_index", "maxsim_score", "retrieve_top_k"]
