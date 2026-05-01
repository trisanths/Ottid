from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from typing import Any
from urllib.parse import urlencode
import base64

import httpx

from app.config import Settings
from app.http_utils import request_with_retries
from app.models import Platform, _now


def _present(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _pkce_challenge(verifier: str) -> str:
    digest = sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


@dataclass(frozen=True)
class OAuthIdentity:
    provider_user_id: str
    username: str | None


@dataclass(frozen=True)
class OAuthToken:
    access_token: str
    refresh_token: str | None
    token_type: str | None
    scopes: str | None
    expires_in: int | None

    @property
    def expires_at(self):
        if self.expires_in is None:
            return None
        return _now() + timedelta(seconds=max(self.expires_in - 30, 0))


class OAuthProvider:
    platform: Platform
    scopes: tuple[str, ...]
    scope_separator = " "
    authorize_url: str
    token_url: str
    uses_pkce = False

    def __init__(self, client_id: str | None, client_secret: str | None):
        self.client_id = _present(client_id)
        self.client_secret = _present(client_secret)

    @property
    def configured(self) -> bool:
        return self.client_id is not None

    def authorization_url(self, state: str, redirect_uri: str, code_verifier: str | None) -> str:
        if self.client_id is None:
            raise RuntimeError(f"{self.platform.value} OAuth client is not configured")
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": self.scope_separator.join(self.scopes),
            "state": state,
        }
        if self.uses_pkce:
            if not code_verifier:
                raise RuntimeError("PKCE code verifier is required")
            params["code_challenge"] = _pkce_challenge(code_verifier)
            params["code_challenge_method"] = "S256"
        return f"{self.authorize_url}?{urlencode(params)}"

    def exchange_code(self, code: str, redirect_uri: str, code_verifier: str | None) -> OAuthToken:
        raise NotImplementedError

    def refresh_token(self, refresh_token: str) -> OAuthToken:
        raise NotImplementedError

    def fetch_identity(self, access_token: str) -> OAuthIdentity:
        raise NotImplementedError


class PinterestProvider(OAuthProvider):
    platform = Platform.PINTEREST
    scopes = ("boards:read", "pins:read", "user_accounts:read")
    scope_separator = ","
    authorize_url = "https://www.pinterest.com/oauth/"
    token_url = "https://api.pinterest.com/v5/oauth/token"

    @property
    def configured(self) -> bool:
        return self.client_id is not None and self.client_secret is not None

    def exchange_code(self, code: str, redirect_uri: str, code_verifier: str | None) -> OAuthToken:
        if self.client_id is None or self.client_secret is None:
            raise RuntimeError("Pinterest OAuth client id and secret are required")
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(
                client,
                "POST",
                self.token_url,
                auth=(self.client_id, self.client_secret),
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
            )
            response.raise_for_status()
            return _token_from_json(response.json())

    def refresh_token(self, refresh_token: str) -> OAuthToken:
        if self.client_id is None or self.client_secret is None:
            raise RuntimeError("Pinterest OAuth client id and secret are required")
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(
                client,
                "POST",
                self.token_url,
                auth=(self.client_id, self.client_secret),
                data={"grant_type": "refresh_token", "refresh_token": refresh_token},
            )
            response.raise_for_status()
            return _token_from_json(response.json())

    def fetch_identity(self, access_token: str) -> OAuthIdentity:
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(
                client,
                "GET",
                "https://api.pinterest.com/v5/user_account",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            response.raise_for_status()
            data = response.json()
        provider_user_id = str(data.get("account_id") or data.get("id") or data.get("username"))
        return OAuthIdentity(provider_user_id=provider_user_id, username=data.get("username"))


class XProvider(OAuthProvider):
    platform = Platform.X
    scopes = ("tweet.read", "users.read", "like.read", "offline.access")
    authorize_url = "https://x.com/i/oauth2/authorize"
    token_url = "https://api.x.com/2/oauth2/token"
    uses_pkce = True

    def exchange_code(self, code: str, redirect_uri: str, code_verifier: str | None) -> OAuthToken:
        if self.client_id is None:
            raise RuntimeError("X OAuth client id is required")
        data = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier or "",
        }
        auth = (self.client_id, self.client_secret) if self.client_secret else None
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(client, "POST", self.token_url, auth=auth, data=data)
            response.raise_for_status()
            return _token_from_json(response.json())

    def refresh_token(self, refresh_token: str) -> OAuthToken:
        if self.client_id is None:
            raise RuntimeError("X OAuth client id is required")
        data = {
            "grant_type": "refresh_token",
            "client_id": self.client_id,
            "refresh_token": refresh_token,
        }
        auth = (self.client_id, self.client_secret) if self.client_secret else None
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(client, "POST", self.token_url, auth=auth, data=data)
            response.raise_for_status()
            return _token_from_json(response.json())

    def fetch_identity(self, access_token: str) -> OAuthIdentity:
        with httpx.Client(timeout=15.0) as client:
            response = request_with_retries(
                client,
                "GET",
                "https://api.x.com/2/users/me",
                headers={"Authorization": f"Bearer {access_token}"},
                params={"user.fields": "username,name"},
            )
            response.raise_for_status()
            data = response.json().get("data", {})
        return OAuthIdentity(provider_user_id=str(data["id"]), username=data.get("username"))


class RedditProvider(OAuthProvider):
    platform = Platform.REDDIT
    scopes = ("identity", "read", "history")
    authorize_url = "https://www.reddit.com/api/v1/authorize"
    token_url = "https://www.reddit.com/api/v1/access_token"

    def authorization_url(self, state: str, redirect_uri: str, code_verifier: str | None) -> str:
        if self.client_id is None:
            raise RuntimeError("Reddit OAuth client is not configured")
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "state": state,
            "redirect_uri": redirect_uri,
            "duration": "permanent",
            "scope": self.scope_separator.join(self.scopes),
        }
        return f"{self.authorize_url}?{urlencode(params)}"

    def exchange_code(self, code: str, redirect_uri: str, code_verifier: str | None) -> OAuthToken:
        if self.client_id is None:
            raise RuntimeError("Reddit OAuth client id is required")
        auth = (self.client_id, self.client_secret or "")
        with httpx.Client(timeout=15.0, headers={"User-Agent": "Ottid/0.1"}) as client:
            response = request_with_retries(
                client,
                "POST",
                self.token_url,
                auth=auth,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
            )
            response.raise_for_status()
            return _token_from_json(response.json())

    def refresh_token(self, refresh_token: str) -> OAuthToken:
        if self.client_id is None:
            raise RuntimeError("Reddit OAuth client id is required")
        auth = (self.client_id, self.client_secret or "")
        with httpx.Client(timeout=15.0, headers={"User-Agent": "Ottid/0.1"}) as client:
            response = request_with_retries(
                client,
                "POST",
                self.token_url,
                auth=auth,
                data={"grant_type": "refresh_token", "refresh_token": refresh_token},
            )
            response.raise_for_status()
            return _token_from_json(response.json())

    def fetch_identity(self, access_token: str) -> OAuthIdentity:
        with httpx.Client(timeout=15.0, headers={"User-Agent": "Ottid/0.1"}) as client:
            response = request_with_retries(
                client,
                "GET",
                "https://oauth.reddit.com/api/v1/me",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            response.raise_for_status()
            data = response.json()
        return OAuthIdentity(provider_user_id=str(data["id"]), username=data.get("name"))


def _token_from_json(data: dict[str, Any]) -> OAuthToken:
    scopes = data.get("scope")
    if isinstance(scopes, list):
        scopes = " ".join(scopes)
    return OAuthToken(
        access_token=data["access_token"],
        refresh_token=data.get("refresh_token"),
        token_type=data.get("token_type"),
        scopes=scopes,
        expires_in=data.get("expires_in"),
    )


def provider_for(platform: Platform, settings: Settings) -> OAuthProvider:
    if platform == Platform.PINTEREST:
        return PinterestProvider(settings.pinterest_client_id, settings.pinterest_client_secret)
    if platform == Platform.X:
        return XProvider(settings.x_client_id, settings.x_client_secret)
    if platform == Platform.REDDIT:
        return RedditProvider(settings.reddit_client_id, settings.reddit_client_secret)
    raise ValueError(f"unsupported platform: {platform}")
