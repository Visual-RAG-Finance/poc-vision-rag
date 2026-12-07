"""Configuration loaded from environment variables or .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    colqwen2_model_id: str = "vidore/colqwen2-v1.0"
    colpali_model_id: str = "vidore/colpali-v1.3"
    render_dpi: int = 150
    max_image_side: int | None = None
    checkpoint_every_pages: int = 50

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_vlm_model: str = "qwen2.5vl:3b"
    # Resize page images before sending to local Ollama VLM (0 disables resizing).
    # Unresized 150-DPI PNGs can exceed 10 GB RAM / 4 GB VRAM in qwen2.5vl:3b.
    vlm_max_image_side: int = 768

    data_dir: Path = Path("data")
    results_dir: Path = Path("results")


settings = Settings()
