"""Central settings. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = (
    "You are a helpful assistant chatbot for a Sri Lankan bank. Answers must be "
    "accurate, brief and polite. Never give loan or investment advice."
)


def _env(name: str, default: str) -> str:
    return os.getenv(f"BANK_SLM_{name}", default)


@dataclass(frozen=True)
class Settings:
    # --- Model ---
    model_path: str = _env("MODEL_PATH", str(BASE_DIR / "models" / "qwen-bank-Q4_K_M.gguf"))
    device: str = _env("DEVICE", "cpu")                       # "cpu" or "gpu"
    n_ctx: int = int(_env("N_CTX", "2048"))                   # context window
    n_threads: int = int(_env("N_THREADS", str(os.cpu_count() or 4)))
    # --- Generation ---
    max_new_tokens: int = int(_env("MAX_NEW_TOKENS", "256"))
    max_new_tokens_limit: int = 512                           # hard cap a client may request
    temperature: float = float(_env("TEMPERATURE", "0.3"))
    top_p: float = float(_env("TOP_P", "0.9"))
    repeat_penalty: float = float(_env("REPEAT_PENALTY", "1.05"))
    max_history_turns: int = 4                                # past user+assistant pairs kept
    # --- Safety ---
    max_input_chars: int = int(_env("MAX_INPUT_CHARS", "1000"))
    api_key: str = _env("API_KEY", "")                        # empty = no key required
    # --- Servers ---
    api_host: str = _env("API_HOST", "127.0.0.1")             # keep 127.0.0.1 = local only
    api_port: int = int(_env("API_PORT", "8000"))
    ui_host: str = _env("UI_HOST", "127.0.0.1")
    ui_port: int = int(_env("UI_PORT", "7860"))
    api_url: str = _env("API_URL", "http://127.0.0.1:8000")

    @property
    def n_gpu_layers(self) -> int:
        return -1 if self.device.lower() == "gpu" else 0      # -1 = offload all layers


settings = Settings()