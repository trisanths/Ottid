import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlmodel import Session, select

from app.classification import (
    INTEREST_BUCKET,
    PERSONALITY_BUCKET,
    PREFERRED_APPEARANCE_BUCKET,
    classify_item,
    extract_terms,
    synthesize_profile,
)
from app.db import get_engine
from app.image_utils import extract_image_url
from app.http_utils import request_with_retries
from app.models import Platform, PlatformAccount, SocialItem
from app.token_service import ensure_fresh_token


MAX_PAGES_PER_SOURCE = 50
PAGE_SIZE = 100
TEXT_BUCKET = INTEREST_BUCKET
PREFERRED_TYPE_BUCKET = PREFERRED_APPEARANCE_BUCKET


@dataclass(frozen=True)
class SocialItemInput:
    platform: Platform
    source_type: str
    source_id: str
    url: str | None = None
    title: str | None = None
    text: str | None = None
    author_username: str | None = None
    author_followers: int | None = None
    media_kind: str | None = None
    created_at: datetime | None = None
    raw: dict[str, Any] | None = None


async def collect_social_data_for_user(user_id: int, engine=None) -> int:
    engine = engine or get_engine()
    with Session(engine) as session:
        accounts = session.exec(
            select(PlatformAccount).where(PlatformAccount.user_id == user_id)
        ).all()

    counts = await asyncio.gather(
        *(asyncio.to_thread(ingest_account, account.id, engine) for account in accounts)
    )
    return sum(counts)


def ingest_account(account_id: int, engine=None) -> int:
    import logging
    engine = engine or get_engine()
    with Session(engine) as session:
        account = session.get(PlatformAccount, account_id)
        if account is None or not account.access_token:
            return 0
        account = ensure_fresh_token(session, account)
        try:
            items = fetch_social_items(account)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "fetch_social_items failed for account %s (%s): %s",
                account_id, account.platform, exc,
            )
            items = []
        saved = upsert_social_items(session, account, items)
        account.updated_at = datetime.now(timezone.utc)
        session.add(account)
        session.commit()
        return saved


def fetch_social_items(account: PlatformAccount) -> list[SocialItemInput]:
    if account.platform == Platform.PINTEREST:
        return _fetch_pinterest_items(account)
    if account.platform == Platform.X:
        return _fetch_x_items(account)
    if account.platform == Platform.REDDIT:
        return _fetch_reddit_items(account)
    return []


def upsert_social_items(
    session: Session,
    account: PlatformAccount,
    items: list[SocialItemInput],
) -> int:
    saved = 0
    for item in items:
        existing = session.exec(
            select(SocialItem).where(
                SocialItem.user_id == account.user_id,
                SocialItem.platform == item.platform,
                SocialItem.source_type == item.source_type,
                SocialItem.source_id == item.source_id,
            )
        ).first()
        target = existing or SocialItem(
            user_id=account.user_id,
            account_id=account.id,
            platform=item.platform,
            source_type=item.source_type,
            source_id=item.source_id,
        )
        target.url = item.url
        target.title = item.title
        target.text = item.text
        target.author_username = item.author_username
        target.author_followers = item.author_followers
        target.media_kind = item.media_kind
        target.created_at = item.created_at
        target.raw_json = json.dumps(item.raw or {}, ensure_ascii=True, separators=(",", ":"))
        target.image_url = extract_image_url(target)
        target.bucket = classify_item(
            platform=item.platform,
            source_type=item.source_type,
            text=item.text or item.title or "",
            media_kind=item.media_kind,
            author_followers=item.author_followers,
        )
        session.add(target)
        saved += 1
    session.commit()
    return saved


def build_profile_from_items(items: list[SocialItem]) -> dict[str, Any]:
    return synthesize_profile(items)


def _fetch_pinterest_items(account: PlatformAccount) -> list[SocialItemInput]:
    headers = {"Authorization": f"Bearer {account.access_token}"}
    items: list[SocialItemInput] = []
    with httpx.Client(timeout=20.0, headers=headers) as client:
        for pin in _pinterest_pages(client, "https://api.pinterest.com/v5/pins"):
            items.append(_pinterest_pin_item(pin, "created_pin"))

        boards = list(_pinterest_pages(client, "https://api.pinterest.com/v5/boards"))
        for board in boards:
            board_id = board.get("id")
            if not board_id:
                continue
            url = f"https://api.pinterest.com/v5/boards/{board_id}/pins"
            for pin in _pinterest_pages(client, url):
                items.append(_pinterest_pin_item(pin, "saved_pin"))
    return items


def _fetch_x_items(account: PlatformAccount) -> list[SocialItemInput]:
    if not account.provider_user_id:
        return []
    headers = {"Authorization": f"Bearer {account.access_token}"}
    base = f"https://api.x.com/2/users/{account.provider_user_id}"
    params = {
        "max_results": PAGE_SIZE,
        "tweet.fields": "attachments,author_id,created_at,conversation_id,entities,in_reply_to_user_id,public_metrics,text",
        "expansions": "author_id,attachments.media_keys",
        "user.fields": "public_metrics,username,name",
        "media.fields": "type,url,preview_image_url",
    }
    items: list[SocialItemInput] = []
    with httpx.Client(timeout=20.0, headers=headers) as client:
        for tweet, includes in _x_pages(client, f"{base}/liked_tweets", params):
            items.append(_x_tweet_item(tweet, includes, "liked_post"))
        for tweet, includes in _x_pages(client, f"{base}/tweets", params):
            in_reply = tweet.get("in_reply_to_user_id")
            source_type = "own_reply" if in_reply and str(in_reply).strip() else "own_post"
            items.append(_x_tweet_item(tweet, includes, source_type))
    return items


def _fetch_reddit_items(account: PlatformAccount) -> list[SocialItemInput]:
    if not account.username:
        return []
    headers = {
        "Authorization": f"Bearer {account.access_token}",
        "User-Agent": "Ottid/0.1",
    }
    base = f"https://oauth.reddit.com/user/{account.username}"
    sources = {
        "upvoted_post": f"{base}/upvoted",
        "saved_item": f"{base}/saved",
        "own_post": f"{base}/submitted",
        "own_comment": f"{base}/comments",
    }
    items: list[SocialItemInput] = []
    with httpx.Client(timeout=20.0, headers=headers) as client:
        for source_type, url in sources.items():
            for child in _reddit_pages(client, url):
                data = child.get("data", {})
                items.append(_reddit_item(data, source_type))
    return items


def _pinterest_pages(client: httpx.Client, url: str):
    bookmark = None
    for _ in range(MAX_PAGES_PER_SOURCE):
        params: dict[str, Any] = {"page_size": PAGE_SIZE}
        if bookmark:
            params["bookmark"] = bookmark
        response = request_with_retries(client, "GET", url, params=params)
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("items", []):
            yield item
        bookmark = payload.get("bookmark")
        if not bookmark:
            break


def _x_pages(client: httpx.Client, url: str, params: dict[str, Any]):
    import logging
    pagination_token = None
    for _ in range(MAX_PAGES_PER_SOURCE):
        request_params = dict(params)
        if pagination_token:
            request_params["pagination_token"] = pagination_token
        response = request_with_retries(client, "GET", url, params=request_params)
        if response.status_code == 429:
            logging.getLogger(__name__).warning(
                "X API rate limit hit for %s — stopping pagination, keeping items collected so far", url
            )
            return
        response.raise_for_status()
        payload = response.json()
        includes = payload.get("includes", {})
        for tweet in payload.get("data", []):
            yield tweet, includes
        pagination_token = payload.get("meta", {}).get("next_token")
        if not pagination_token:
            break


def _reddit_pages(client: httpx.Client, url: str):
    after = None
    count = 0
    for _ in range(MAX_PAGES_PER_SOURCE):
        params: dict[str, Any] = {"limit": PAGE_SIZE, "raw_json": 1, "count": count}
        if after:
            params["after"] = after
        response = request_with_retries(client, "GET", url, params=params)
        response.raise_for_status()
        payload = response.json().get("data", {})
        children = payload.get("children", [])
        yield from children
        count += len(children)
        after = payload.get("after")
        if not after:
            break


def _pinterest_pin_item(pin: dict[str, Any], source_type: str) -> SocialItemInput:
    media = pin.get("media") or {}
    media_kind = media.get("media_type") or media.get("type") or "pin"
    return SocialItemInput(
        platform=Platform.PINTEREST,
        source_type=source_type,
        source_id=str(pin.get("id")),
        url=pin.get("link") or pin.get("pin_url"),
        title=pin.get("title"),
        text=pin.get("description"),
        author_username=pin.get("created_by", {}).get("username"),
        author_followers=_nested_int(pin, ["created_by", "follower_count"]),
        media_kind="video" if str(media_kind).lower() == "video" else "pin",
        raw=pin,
    )


def _x_tweet_item(
    tweet: dict[str, Any],
    includes: dict[str, Any],
    source_type: str,
) -> SocialItemInput:
    users = {user.get("id"): user for user in includes.get("users", [])}
    media = {m.get("media_key"): m for m in includes.get("media", [])}
    author = users.get(tweet.get("author_id"), {})
    media_kind = None
    for media_key in (tweet.get("attachments") or {}).get("media_keys", []):
        media_kind = media.get(media_key, {}).get("type")
        if media_kind:
            break
    created_at = _parse_dt(tweet.get("created_at"))
    return SocialItemInput(
        platform=Platform.X,
        source_type=source_type,
        source_id=str(tweet.get("id")),
        url=f"https://x.com/{author.get('username', 'i')}/status/{tweet.get('id')}",
        text=tweet.get("text"),
        author_username=author.get("username"),
        author_followers=_nested_int(author, ["public_metrics", "followers_count"]),
        media_kind=media_kind,
        created_at=created_at,
        raw={"tweet": tweet, "includes": includes},
    )


def _reddit_item(data: dict[str, Any], source_type: str) -> SocialItemInput:
    text = data.get("selftext") or data.get("body") or data.get("title")
    source_id = data.get("name") or data.get("id")
    permalink = data.get("permalink")
    post_hint = data.get("post_hint") or ""
    media_kind = "image" if "image" in post_hint else "video" if "video" in post_hint else None
    return SocialItemInput(
        platform=Platform.REDDIT,
        source_type=source_type,
        source_id=str(source_id),
        url=f"https://reddit.com{permalink}" if permalink else data.get("url"),
        title=data.get("title"),
        text=text,
        author_username=data.get("author"),
        media_kind=media_kind,
        created_at=_parse_epoch(data.get("created_utc")),
        raw=data,
    )


def _nested_int(data: dict[str, Any], path: list[str]) -> int | None:
    current: Any = data
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    try:
        return int(current)
    except (TypeError, ValueError):
        return None


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_epoch(value: Any) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


# Test alias — lets tests import by a stable name
_upsert_stores_image_url = upsert_social_items
