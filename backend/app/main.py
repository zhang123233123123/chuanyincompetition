from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .agent import ResumeAgent, ResumeAgentError
from .schemas import ParseRequest, ParseResponse, TranslateRequest, TranslateResponse

app = FastAPI(title="Resume Gateway", version="0.1.0")
_agent = ResumeAgent()

if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def require_api_key(authorization: str | None = Header(default=None)) -> None:
    if not config.API_KEY:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    token = authorization.split(" ", 1)[1].strip()
    if token != config.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/parse", response_model=ParseResponse)
def parse_resume(payload: ParseRequest, _: None = Depends(require_api_key)) -> ParseResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    try:
        data, source_lang, target_lang, warnings = _agent.parse(
            text, payload.source_lang, payload.target_lang
        )
    except ResumeAgentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ParseResponse(
        data=data,
        source_lang=source_lang,
        target_lang=target_lang,
        warnings=warnings or None,
    )


@app.post("/v1/translate", response_model=TranslateResponse)
def translate_text(payload: TranslateRequest, _: None = Depends(require_api_key)) -> TranslateResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    try:
        translated, _detected = _agent.translate(text, payload.source_lang, payload.target_lang)
    except ResumeAgentError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return TranslateResponse(text=translated)
