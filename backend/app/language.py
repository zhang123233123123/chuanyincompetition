import os
from typing import Tuple

from . import config

_FASTTEXT_MODEL = None


def _load_fasttext_model():
    global _FASTTEXT_MODEL
    if _FASTTEXT_MODEL is not None:
        return _FASTTEXT_MODEL
    try:
        import fasttext
    except Exception as exc:
        raise RuntimeError("fasttext is not installed") from exc

    if not config.FASTTEXT_MODEL_PATH or not os.path.exists(config.FASTTEXT_MODEL_PATH):
        raise RuntimeError("FASTTEXT_MODEL_PATH is not set or file is missing")

    _FASTTEXT_MODEL = fasttext.load_model(config.FASTTEXT_MODEL_PATH)
    return _FASTTEXT_MODEL


def detect_language(text: str) -> Tuple[str, float]:
    if not text.strip():
        return "en", 1.0

    model = _load_fasttext_model()
    labels, scores = model.predict(text.replace("\n", " "), k=1)
    if not labels:
        return "en", 0.0

    label = labels[0].replace("__label__", "").strip()
    score = float(scores[0]) if scores else 0.0
    return label, score
