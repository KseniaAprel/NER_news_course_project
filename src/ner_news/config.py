from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]

def get_model_version() -> str:
    return os.getenv("MODEL_VERSION", "natasha-1.0.0")

def get_max_text_length() -> int:
    raw = os.getenv("MAX_TEXT_LENGTH", "20000")
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError("MAX_TEXT_LENGTH должен быть целым числом") from exc
    if value < 1:
        raise RuntimeError("MAX_TEXT_LENGTH должен быть положительным")
    return value
