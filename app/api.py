"""FastAPI service: GET /health, POST /generate."""
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .inference import get_model_service
from .safety import BLOCKED_REPLY, looks_like_injection, mask_pii, validate_input

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bank_slm.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_model_service().load()
    except Exception as exc:  # keep the API up so /health can report the problem
        log.error("Model failed to load: %s", exc)
    yield


app = FastAPI(title="Bank SLM Demo API", version="1.0.0", lifespan=lifespan)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class GenerateRequest(BaseModel):
    message: str
    history: List[Turn] = Field(default_factory=list)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=512)


class GenerateResponse(BaseModel):
    response: str
    blocked: bool = False
    pii_detected: List[str] = Field(default_factory=list)
    latency_ms: int


def check_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/health")
def health():
    return {
        "status": "ok" if get_model_service().is_loaded else "model_not_loaded",
        "model_loaded": get_model_service().is_loaded,
        "model_file": Path(settings.model_path).name,
        "device": settings.device,
    }


@app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(check_api_key)])
def generate(req: GenerateRequest):
    start = time.perf_counter()
    service = get_model_service()
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health.")

    try:
        clean = validate_input(req.message)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    masked, pii = mask_pii(clean)
    ms = lambda: int((time.perf_counter() - start) * 1000)

    if looks_like_injection(masked):
        log.warning("Blocked suspected prompt injection (len=%d)", len(clean))
        return GenerateResponse(response=BLOCKED_REPLY, blocked=True, pii_detected=pii, latency_ms=ms())

    history = [{"role": t.role, "content": mask_pii(t.content[: settings.max_input_chars])[0]}
               for t in req.history]
    try:
        answer = service.generate(masked, history, req.max_new_tokens)
    except Exception:
        log.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed.")

    answer, _ = mask_pii(answer)  # never echo PII-looking strings back
    # Log metadata only - never the raw customer text.
    log.info("generate ok chars_in=%d pii=%s latency_ms=%d", len(clean), pii, ms())
    return GenerateResponse(response=answer, blocked=False, pii_detected=pii, latency_ms=ms())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host=settings.api_host, port=settings.api_port)