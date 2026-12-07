"""Shared loader for ColQwen2 and ColPali with 4-bit NF4 / FP16 / BF16 support."""

from __future__ import annotations

import gc
from typing import Any, Literal

import torch
from transformers import BitsAndBytesConfig

from src.core.config import settings

ModelFamily = Literal["colqwen2", "colpali"]
QuantMode = Literal["4bit", "fp16", "bf16", "cpu"]


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if exc represents a CUDA out-of-memory or allocation failure."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cublas_status_alloc_failed" in msg


def get_gpu_stats_mb() -> dict[str, float]:
    """Return current, peak, and total GPU VRAM in MiB (zeros on CPU)."""
    if not torch.cuda.is_available():
        return {
            "total_vram_mb": 0.0,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    return {
        "total_vram_mb": round(total_bytes / (1024**2), 2),
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
    }


def unload_retriever(model: Any = None, processor: Any = None) -> None:
    """Release retriever GPU memory before invoking another model (e.g., Ollama VLM)."""
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_model_id(model_family: ModelFamily, model_id_override: str | None = None) -> str:
    if model_id_override:
        return model_id_override
    return settings.colqwen2_model_id if model_family == "colqwen2" else settings.colpali_model_id


def load_retriever(
    model_family: ModelFamily,
    quant: QuantMode = "4bit",
    model_id_override: str | None = None,
) -> tuple[Any, Any, torch.device]:
    """Load ColQwen2 or ColPali model and processor with the requested precision."""
    model_id = resolve_model_id(model_family, model_id_override)
    use_cuda = torch.cuda.is_available() and quant != "cpu"
    device = torch.device("cuda:0" if use_cuda else "cpu")

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    kwargs: dict[str, Any] = {"use_kernels": False}
    if quant == "4bit":
        if not use_cuda:
            raise RuntimeError("4-bit bitsandbytes quantization requires a CUDA GPU.")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = "auto"
    elif quant == "fp16":
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = "cuda:0" if use_cuda else "cpu"
    elif quant == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = "cuda:0" if use_cuda else "cpu"
    else:
        kwargs["torch_dtype"] = torch.float32
        kwargs["device_map"] = "cpu"

    try:
        if model_family == "colqwen2":
            from colpali_engine.models import ColQwen2, ColQwen2Processor

            model = ColQwen2.from_pretrained(model_id, **kwargs).eval()
            processor = ColQwen2Processor.from_pretrained(model_id)
        elif model_family == "colpali":
            from colpali_engine.models import ColPali, ColPaliProcessor

            model = ColPali.from_pretrained(model_id, **kwargs).eval()
            processor = ColPaliProcessor.from_pretrained(model_id)
        else:
            raise ValueError(f"Unsupported model family: {model_family}")
    except Exception as exc:
        msg = str(exc).lower()
        if model_family == "colpali" and ("gated" in msg or "401" in msg or "403" in msg):
            raise RuntimeError(
                f"Failed to download gated ColPali model '{model_id}'. "
                "Accept the PaliGemma license on Hugging Face and set HF_TOKEN (or run "
                "'hf auth login'), or use '--model colqwen2' (open Apache-2.0)."
            ) from exc
        raise

    return model, processor, device
