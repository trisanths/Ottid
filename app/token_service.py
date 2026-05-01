from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlmodel import Session

from app.config import Settings, get_settings
from app.models import PlatformAccount
from app.oauth_providers import OAuthToken, provider_for


REFRESH_WINDOW = timedelta(minutes=5)


def ensure_fresh_token(
    session: Session,
    account: PlatformAccount,
    settings: Settings | None = None,
) -> PlatformAccount:
    if not token_needs_refresh(account):
        return account
    if not account.refresh_token:
        return account

    settings = settings or get_settings()
    provider = provider_for(account.platform, settings)
    token = provider.refresh_token(account.refresh_token)
    apply_token(account, token)
    session.add(account)
    session.commit()
    session.refresh(account)
    return account


def token_needs_refresh(
    account: PlatformAccount,
    *,
    now: datetime | None = None,
) -> bool:
    if account.expires_at is None:
        return False

    current = now or datetime.now(timezone.utc)
    expires_at = account.expires_at
    if expires_at.tzinfo is None and current.tzinfo is not None:
        current = current.replace(tzinfo=None)
    elif expires_at.tzinfo is not None and current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    return expires_at <= current + REFRESH_WINDOW


def apply_token(account: PlatformAccount, token: OAuthToken) -> None:
    account.access_token = token.access_token
    if token.refresh_token:
        account.refresh_token = token.refresh_token
    account.token_type = token.token_type or account.token_type
    account.scopes = token.scopes or account.scopes
    account.expires_at = token.expires_at
    account.updated_at = datetime.now(timezone.utc)
