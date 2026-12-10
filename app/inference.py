"""Model loading and response generation (llama.cpp via llama-cpp-python)."""
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .config import SYSTEM_PROMPT, settings

log = logging.getLogger("bank_slm.inference")


class ModelService:
    def __init__(self) -> None:
        self._llm = None
        self._lock = threading.Lock()  # llama.cpp contexts are not thread-safe

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        path = Path(settings.model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {path}. Put the .gguf there or set BANK_SLM_MODEL_PATH."
            )
        from llama_cpp import Llama  # imported here so the API can start/test without it

        log.info("Loading model %s (device=%s)", path.name, settings.device)
        self._llm = Llama(
            model_path=str(path),
            n_ctx=settings.n_ctx,
            n_threads=settings.n_threads,
            n_gpu_layers=settings.n_gpu_layers,
            chat_format="chatml",  # Qwen2.5 uses ChatML (same format used in training)
            verbose=False,
        )
        log.info("Model loaded.")

    def generate(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        if self._llm is None:
            raise RuntimeError("Model is not loaded.")
        history = (history or [])[-(settings.max_history_turns * 2):]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                    {"role": "user", "content": message}]
        max_tokens = min(max_new_tokens or settings.max_new_tokens, settings.max_new_tokens_limit)
        with self._lock:
            out = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                repeat_penalty=settings.repeat_penalty,
            )
        return out["choices"][0]["message"]["content"].strip()


_service: Optional[ModelService] = None


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service