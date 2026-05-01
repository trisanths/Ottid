from datetime import timedelta
from secrets import token_urlsafe

from sqlmodel import Session

from app.config import get_settings
from app.models import OAuthSession, Platform, _now
from app.platforms import platform_display


CONNECT_TOKEN_MINUTES = 30


def _base_url() -> str:
    return get_settings().public_base_url.rstrip("/")


def callback_url(platform: Platform) -> str:
    return f"{_base_url()}/oauth/{platform.value}/callback"


def calibration_progress_url(token: str) -> str:
    return f"{_base_url()}/progress/{token}"


def create_connect_session(session: Session, user_id: int, platform: Platform) -> str:
    state = token_urlsafe(32)
    code_verifier = token_urlsafe(64) if platform == Platform.X else None
    oauth_session = OAuthSession(
        state=state,
        user_id=user_id,
        platform=platform,
        redirect_uri=callback_url(platform),
        code_verifier=code_verifier,
        expires_at=_now() + timedelta(minutes=CONNECT_TOKEN_MINUTES),
    )
    session.add(oauth_session)
    session.flush()
    return f"{_base_url()}/connect/{platform.value}?token={state}"


def connect_sms(platform: Platform, url: str) -> str:
    return f"{platform_display(platform)} connect link: {url}"
