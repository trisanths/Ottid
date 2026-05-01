from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel


class ConvState(str, Enum):
    AWAITING_GENDER = "awaiting_gender"
    AWAITING_REDDIT = "awaiting_reddit"
    AWAITING_X = "awaiting_x"
    AWAITING_PINTEREST = "awaiting_pinterest"
    CALIBRATING = "calibrating"
    DONE = "done"


class Platform(str, Enum):
    PINTEREST = "pinterest"
    X = "x"
    REDDIT = "reddit"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    phone: str = Field(index=True, unique=True)
    name: str
    state: ConvState = Field(default=ConvState.AWAITING_GENDER)
    preferred_gender: Optional[str] = None
    reddit_consent: bool = False
    x_consent: bool = False
    pinterest_consent: bool = False
    awaiting_retry: bool = False
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class OAuthSession(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    state: str = Field(index=True, unique=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    platform: Platform = Field(index=True)
    redirect_uri: str
    code_verifier: Optional[str] = None
    consumed: bool = False
    created_at: datetime = Field(default_factory=_now)
    expires_at: datetime


class PlatformAccount(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("user_id", "platform"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    platform: Platform = Field(index=True)
    provider_user_id: Optional[str] = Field(default=None, index=True)
    username: Optional[str] = None
    access_token: Optional[str] = None
    refresh_token: Optional[str] = None
    token_type: Optional[str] = None
    scopes: Optional[str] = None
    expires_at: Optional[datetime] = None
    connected_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class SocialItem(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("user_id", "platform", "source_type", "source_id"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    account_id: Optional[int] = Field(default=None, foreign_key="platformaccount.id")
    platform: Platform = Field(index=True)
    source_type: str = Field(index=True)
    source_id: str = Field(index=True)
    url: Optional[str] = None
    title: Optional[str] = None
    text: Optional[str] = None
    author_username: Optional[str] = None
    author_followers: Optional[int] = None
    media_kind: Optional[str] = None
    image_url: Optional[str] = None
    bucket: Optional[str] = Field(default=None, index=True)
    raw_json: str = "{}"
    created_at: Optional[datetime] = None
    fetched_at: datetime = Field(default_factory=_now)


class SocialItemAnalysis(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("social_item_id"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    social_item_id: int = Field(foreign_key="socialitem.id", index=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    platform: Platform = Field(index=True)
    source_type: str = Field(index=True)
    source_id: str = Field(index=True)
    text_fingerprint: str = Field(index=True)
    embedding_model: Optional[str] = None
    embedding_json: str = "[]"
    image_embedding_json: str = "[]"
    appearance_probe_score: Optional[float] = None
    appearance_cluster_id: Optional[int] = None
    semantic_topics_json: str = "[]"
    entities_json: str = "[]"
    image_analysis_json: str = "{}"
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class CalibrationRun(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    token: str = Field(index=True, unique=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    status: str = Field(default="queued", index=True)
    progress_percent: int = 0
    profile_json: str = "{}"
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=_now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    updated_at: datetime = Field(default_factory=_now)
