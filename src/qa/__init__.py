"""Grounded local VLM question answering and interactive query CLI."""

from src.qa.vlm import GROUNDED_SYSTEM_PROMPT, ask_local_vlm, encode_page_image_data_url

__all__ = ["GROUNDED_SYSTEM_PROMPT", "ask_local_vlm", "encode_page_image_data_url"]
