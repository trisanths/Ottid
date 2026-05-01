from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from sqlmodel import Session

from app.models import Platform, PlatformAccount
from app.oauth_providers import OAuthToken
from app.token_service import ensure_fresh_token, token_needs_refresh


def test_token_needs_refresh_inside_refresh_window():
    account = PlatformAccount(
        user_id=1,
        platform=Platform.X,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=2),
    )

    assert token_needs_refresh(account) is True


def test_ensure_fresh_token_refreshes_and_persists(engine):
    account = PlatformAccount(
        user_id=1,
        platform=Platform.X,
        access_token="old",
        refresh_token="refresh",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
    )

    class FakeProvider:
        def refresh_token(self, refresh_token):
            assert refresh_token == "refresh"
            return OAuthToken(
                access_token="new",
                refresh_token="new-refresh",
                token_type="bearer",
                scopes="tweet.read",
                expires_in=3600,
            )

    with Session(engine) as session:
        session.add(account)
        session.commit()
        session.refresh(account)

        with patch("app.token_service.provider_for", return_value=FakeProvider()):
            ensure_fresh_token(session, account)

        refreshed = session.get(PlatformAccount, account.id)

    assert refreshed.access_token == "new"
    assert refreshed.refresh_token == "new-refresh"
    assert refreshed.scopes == "tweet.read"
