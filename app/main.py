import os
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.council import configured_models, deepen_summary, run_council, stream_council_events
from app.schemas import CouncilRequest, DeepenRequest, DeepenResponse, MODEL_FALLBACKS

app = FastAPI(title="Multi-Model Trust Council")
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


DOTENV_VALUES: dict[str, str] = {}


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name:
            os.environ[name] = value
            loaded[name] = value
    return loaded


def key_state(key: str | None) -> str:
    value = (key or "").strip()
    if not value:
        return "missing"
    lowered = value.lower()
    placeholders = ("replace-me", "your-key", "sk-or-v1-replace")
    if any(marker in lowered for marker in placeholders):
        return "placeholder"
    return "configured"


DOTENV_VALUES = load_dotenv()


def openrouter_key() -> str:
    DOTENV_VALUES.update(load_dotenv())
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    state = key_state(key)
    if state == "missing":
        raise HTTPException(
            status_code=400,
            detail="OPENROUTER_API_KEY is not set. Add it to .env or export it, then restart the server.",
        )
    if state == "placeholder":
        raise HTTPException(
            status_code=400,
            detail="OPENROUTER_API_KEY is still the placeholder value. Replace it with a real sk-or-v1 key and restart the server.",
        )
    return key


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/api/config")
async def config() -> dict[str, object]:
    DOTENV_VALUES.update(load_dotenv())
    state = key_state(os.getenv("OPENROUTER_API_KEY", ""))
    return {
        "models": configured_models(),
        "fallbacks": MODEL_FALLBACKS,
        "has_openrouter_key": state == "configured",
        "key_state": state,
        "key_source": ".env" if "OPENROUTER_API_KEY" in DOTENV_VALUES else "environment",
    }


@app.post("/api/council")
async def council(request: CouncilRequest):
    return await run_council(request.prompt, request.models, openrouter_key())


@app.post("/api/council/stream")
async def council_stream(request: CouncilRequest):
    key = openrouter_key()

    async def events():
        async for event in stream_council_events(request.prompt, request.models, key):
            yield json.dumps(event) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/deepen", response_model=DeepenResponse)
async def deepen(request: DeepenRequest) -> DeepenResponse:
    report = await run_council(
        request.prompt,
        request.models,
        openrouter_key(),
        focus=request.topic,
        stances=request.stances,
        existing_claims=request.existing_claims,
    )
    changed, summary = deepen_summary(report, request.topic)
    return DeepenResponse(
        topic=request.topic,
        round_cap=1,
        consensus_changed=changed,
        summary=summary,
        report=report,
    )
