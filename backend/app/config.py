import os
from typing import List

API_KEY = os.getenv("GATEWAY_API_KEY", "")
LLAMA_BASE_URL = os.getenv("LLAMA_BASE_URL", "http://localhost:8080")
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY", "")
LLAMA_MODEL = os.getenv("LLAMA_MODEL", "local")
REQUEST_TIMEOUT_SECS = float(os.getenv("REQUEST_TIMEOUT_SECS", "60"))
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-reasoner")
FASTTEXT_MODEL_PATH = os.getenv("FASTTEXT_MODEL_PATH", "")
NLLB_MODEL_DIR = os.getenv("NLLB_MODEL_DIR", "")
NLLB_SPM_MODEL_PATH = os.getenv("NLLB_SPM_MODEL_PATH", "")

_raw_origins = os.getenv("CORS_ORIGINS", "")
CORS_ORIGINS: List[str] = [o.strip() for o in _raw_origins.split(",") if o.strip()]
