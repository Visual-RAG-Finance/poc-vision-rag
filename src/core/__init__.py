"""Core configuration and model/GPU loading utilities."""

from src.core.config import Settings, settings
from src.core.model_loader import (
    ModelFamily,
    QuantMode,
    get_gpu_stats_mb,
    load_retriever,
    resolve_model_id,
)

__all__ = [
    "ModelFamily",
    "QuantMode",
    "Settings",
    "get_gpu_stats_mb",
    "load_retriever",
    "resolve_model_id",
    "settings",
]
