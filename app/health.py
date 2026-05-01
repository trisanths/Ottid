from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import get_settings
from app.db import get_engine
from app.models import Platform
from app.oauth_providers import provider_for


router = APIRouter()


@router.get("/healthz")
def healthz():
    database = _database_ok()
    status = "ok" if database else "degraded"
    return JSONResponse(
        status_code=200 if database else 503,
        content={"status": status, "database": database},
    )


@router.get("/readyz")
def readyz():
    settings = get_settings()
    database = _database_ok()
    core = {
        "twilio_account_sid": bool(settings.twilio_account_sid.strip()),
        "twilio_auth_token": bool(settings.twilio_auth_token.strip()),
        "twilio_from_number": bool(settings.twilio_from_number.strip()),
        "public_base_url": bool(settings.public_base_url.strip()),
    }
    providers = {
        platform.value: provider_for(platform, settings).configured
        for platform in Platform
    }
    ready = database and all(core.values()) and all(providers.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "database": database,
            "core": core,
            "providers": providers,
            "openai_profile_enrichment": bool((settings.openai_api_key or "").strip()),
        },
    )


def _database_ok() -> bool:
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
