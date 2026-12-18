"""Pengaturan dibaca dari environment saat dipakai (bukan saat import) agar mudah diuji."""
import os
from pathlib import Path

VERSI = "1.0.0"


def api_key() -> str:
    return os.getenv("API_KEY", "")


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))