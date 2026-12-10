import logging
import uuid
from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.ai_router import AllProvidersFailedError, HybridAIRouter
from app.config import Settings, get_settings
from app.rate_limit import enforce_rate_limit
from app.schemas import AssistantRequest, AssistantResponse, ErrorResponse, StatusResponse
from app.security import verify_client_token

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Secure hybrid AI backend for Sufaira Akter (সুফাইরা আক্তার) Android voice assistant. "
        "Routes requests to OpenAI (primary) with automatic Google Gemini fallback."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.parsed_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Client-Version"],
)

_router_instance: HybridAIRouter | None = None


def get_ai_router(cfg: Settings = Depends(get_settings)) -> HybridAIRouter:
    global _router_instance
    if _router_instance is None:
        _router_instance = HybridAIRouter(cfg)
    return _router_instance


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "sufaira-backend"}


@app.get(
    "/v1/status",
    response_model=StatusResponse,
    dependencies=[Depends(verify_client_token), Depends(enforce_rate_limit)],
    tags=["System"],
)
async def provider_status(
    cfg: Settings = Depends(get_settings),
    ai_router: HybridAIRouter = Depends(get_ai_router),
) -> StatusResponse:
    providers = ai_router.get_provider_statuses()
    configured_count = sum(1 for p in providers if p.configured)
    healthy_count = sum(1 for p in providers if p.healthy)
    if configured_count == 0:
        overall = "unconfigured"
    elif healthy_count == len(providers):
        overall = "ok"
    else:
        overall = "degraded"

    return StatusResponse(
        status=overall,
        service=cfg.app_name,
        version=cfg.app_version,
        auth_required=True,
        providers=providers,
    )


@app.post(
    "/v1/assistant/chat",
    response_model=AssistantResponse,
    responses={
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    dependencies=[Depends(verify_client_token), Depends(enforce_rate_limit)],
    tags=["Assistant"],
)
async def assistant_chat(
    payload: AssistantRequest,
    ai_router: HybridAIRouter = Depends(get_ai_router),
) -> AssistantResponse:
    request_id = uuid.uuid4().hex[:12]
    try:
        return await ai_router.generate(payload, request_id)
    except AllProvidersFailedError as exc:
        err = ErrorResponse(
            error_code="ALL_AI_PROVIDERS_UNAVAILABLE",
            detail="Primary (OpenAI) and fallback (Gemini) providers are both unavailable or unconfigured.",
            detail_bn="দুঃখিত, এই মুহূর্তে প্রাইমারি (OpenAI) ও ফলব্যাক (Gemini) দুটি এআই সেবাই সংযুক্ত হতে পারছে না। অনুগ্রহ করে সার্ভারের API কী ও ইন্টারনেট সংযোগ পরীক্ষা করুন।",
            provider_statuses=exc.statuses,
            request_id=request_id,
        )
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=err.model_dump())
