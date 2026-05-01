from datetime import datetime, timezone
import json

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.config import get_settings
from app.db import get_engine
from app.models import CalibrationRun, OAuthSession, Platform, PlatformAccount, User
from app.oauth_providers import provider_for
from app.platforms import platform_display
from app.calibration import create_calibration_run, run_calibration
from app.models import ConvState
from app.social_ingest import ingest_account
from app.twilio_client import send_sms
from app.web import TEMPLATES_DIR


router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _platform_or_404(value: str) -> Platform:
    try:
        return Platform(value)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="unknown platform") from exc


def _is_expired(expires_at: datetime) -> bool:
    now = datetime.now(timezone.utc)
    if expires_at.tzinfo is None:
        now = now.replace(tzinfo=None)
    return expires_at < now


@router.get("/connect/{platform}", response_class=HTMLResponse)
def start_connect(request: Request, platform: str, token: str):
    platform_value = _platform_or_404(platform)
    with Session(get_engine()) as session:
        oauth_session = session.exec(
            select(OAuthSession).where(
                OAuthSession.state == token,
                OAuthSession.platform == platform_value,
                OAuthSession.consumed == False,  # noqa: E712
            )
        ).first()
        if oauth_session is None or _is_expired(oauth_session.expires_at):
            raise HTTPException(status_code=404, detail="connect link expired")

        provider = provider_for(platform_value, get_settings())
        if not provider.configured:
            return templates.TemplateResponse(
                request,
                "connect_unconfigured.html",
                {
                    "platform": platform_display(platform_value),
                    "scopes": ", ".join(provider.scopes),
                    "callback": oauth_session.redirect_uri,
                },
                status_code=200,
            )

        url = provider.authorization_url(
            state=oauth_session.state,
            redirect_uri=oauth_session.redirect_uri,
            code_verifier=oauth_session.code_verifier,
        )
    return RedirectResponse(url)


@router.get("/oauth/{platform}/callback", response_class=HTMLResponse)
def oauth_callback(
    request: Request,
    background_tasks: BackgroundTasks,
    platform: str,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    platform_value = _platform_or_404(platform)
    if error:
        return templates.TemplateResponse(
            request,
            "connect_failed.html",
            {"platform": platform_display(platform_value), "message": error},
            status_code=400,
        )
    if not code or not state:
        raise HTTPException(status_code=400, detail="missing OAuth code or state")

    now = datetime.now(timezone.utc)
    settings = get_settings()
    provider = provider_for(platform_value, settings)
    with Session(get_engine()) as session:
        oauth_session = session.exec(
            select(OAuthSession).where(
                OAuthSession.state == state,
                OAuthSession.platform == platform_value,
                OAuthSession.consumed == False,  # noqa: E712
            )
        ).first()
        if oauth_session is None or _is_expired(oauth_session.expires_at):
            raise HTTPException(status_code=404, detail="connect session expired")

        try:
            token = provider.exchange_code(
                code=code,
                redirect_uri=oauth_session.redirect_uri,
                code_verifier=oauth_session.code_verifier,
            )
            identity = provider.fetch_identity(token.access_token)
        except (httpx.HTTPError, RuntimeError, KeyError) as exc:
            return templates.TemplateResponse(
                request,
                "connect_failed.html",
                {
                    "platform": platform_display(platform_value),
                    "message": "OAuth exchange failed. Check the app credentials and redirect URL.",
                },
                status_code=502,
            )

        account = session.exec(
            select(PlatformAccount).where(
                PlatformAccount.user_id == oauth_session.user_id,
                PlatformAccount.platform == platform_value,
            )
        ).first()
        if account is None:
            account = PlatformAccount(user_id=oauth_session.user_id, platform=platform_value)

        account.provider_user_id = identity.provider_user_id
        account.username = identity.username
        account.access_token = token.access_token
        account.refresh_token = token.refresh_token
        account.token_type = token.token_type
        account.scopes = token.scopes
        account.expires_at = token.expires_at
        account.updated_at = now
        oauth_session.consumed = True

        user = session.get(User, oauth_session.user_id)
        session.add(account)
        session.add(oauth_session)
        session.commit()
        session.refresh(account)
        account_id = account.id
        user_phone = user.phone if user is not None else None

    if account_id is not None:
        background_tasks.add_task(ingest_account, account_id)
    if user_phone:
        send_sms(user_phone, f"{platform_display(platform_value)} connected.")

    return templates.TemplateResponse(
        request,
        "connect_success.html",
        {"platform": platform_display(platform_value)},
    )


@router.get("/progress/{token}", response_class=HTMLResponse)
def calibration_progress(request: Request, token: str):
    with Session(get_engine()) as session:
        run = session.exec(select(CalibrationRun).where(CalibrationRun.token == token)).first()
        if run is None:
            raise HTTPException(status_code=404, detail="progress link expired")
        profile_card = None
        if run.profile_json and run.profile_json != "{}":
            try:
                profile_card = json.loads(run.profile_json).get("profile_card")
            except json.JSONDecodeError:
                profile_card = None
        return templates.TemplateResponse(
            request,
            "progress.html",
            {
                "run": run,
                "percent": max(0, min(100, run.progress_percent)),
                "profile_card": profile_card,
            },
        )


@router.post("/recalibrate/{token}")
async def recalibrate(token: str, background_tasks: BackgroundTasks):
    """Resume calibration from the last saved checkpoint — skips already-completed stages."""
    with Session(get_engine()) as session:
        run = session.exec(
            select(CalibrationRun).where(CalibrationRun.token == token)
        ).first()
        if run is None:
            raise HTTPException(status_code=404, detail="calibration token not found")

        user = session.get(User, run.user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="user not found")

        user.state = ConvState.CALIBRATING
        user.updated_at = datetime.now(timezone.utc)
        run.status = "queued"
        run.progress_percent = 5
        run.error = None
        run.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.add(run)
        session.commit()
        run_id = run.id
        user_id = user.id
        run_token = run.token

    background_tasks.add_task(run_calibration, user_id, run_id)
    return RedirectResponse(f"/progress/{run_token}", status_code=303)
