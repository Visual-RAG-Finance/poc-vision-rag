"""Timestamped, flushed terminal progress logging helpers."""

from __future__ import annotations

import sys
from datetime import datetime

from tqdm import tqdm


def log_progress(message: str, *, use_tqdm: bool = False) -> None:
    """Print a timestamped status line to the terminal immediately."""
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    if use_tqdm:
        tqdm.write(line)
        sys.stdout.flush()
    else:
        print(line, flush=True)
