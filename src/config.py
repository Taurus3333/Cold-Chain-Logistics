"""Central configuration + structured (JSON) logging."""
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RUNTIME_DIR = ROOT / "data" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.getenv("DB_PATH", RUNTIME_DIR / "coldchain.db"))
CHECKPOINT_PATH = Path(os.getenv("CHECKPOINT_PATH", RUNTIME_DIR / "checkpoints.sqlite"))
DATASET_PATH = ROOT / "data" / "raw" / "dynamic_supply_chain_logistics_dataset.csv"
SOP_KB_PATH = ROOT / "data" / "policy" / "sop_kb.json"
PROMPT_PATH = ROOT / "src" / "prompts" / "system_prompt.txt"


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# --- LLM providers: Groq primary, OpenAI fallback (both OpenAI-compatible APIs) ---
LLM_TIMEOUT_S = _f("LLM_TIMEOUT_S", 30)
LLM_RETRIES = int(_f("LLM_RETRIES", 3))  # attempts per provider
LLM_MAX_WAIT_S = _f("LLM_MAX_WAIT_S", 20)  # cap on a rate-limit retry-after wait
PROVIDERS = [
    {
        "name": "groq",
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "base_url": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    },
    {
        "name": "openai",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    },
]

# --- Weather ---
WEATHER_URL = os.getenv("WEATHER_URL", "https://api.open-meteo.com/v1/forecast")
WEATHER_TIMEOUT_S = _f("WEATHER_TIMEOUT_S", 6)
WEATHER_RETRIES = int(_f("WEATHER_RETRIES", 2))


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "ctx", None)
        if extra:
            payload.update(extra)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"coldchain.{name}")
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(_JsonFormatter())
        logger.addHandler(h)
        fh = logging.FileHandler(RUNTIME_DIR / "app.log", encoding="utf-8")
        fh.setFormatter(_JsonFormatter())
        logger.addHandler(fh)
        logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger
