import json
from app.models import Platform, SocialItem
from app.social_ingest import (
    PERSONALITY_BUCKET,
    PREFERRED_TYPE_BUCKET,
    TEXT_BUCKET,
    build_profile_from_items,
    classify_item,
    extract_terms,
    _x_tweet_item,
    _upsert_stores_image_url,
)


def test_classify_visual_high_reach_pinterest_as_preferred_type():
    bucket = classify_item(
        platform=Platform.PINTEREST,
        source_type="saved_pin",
        text="",
        media_kind="pin",
        author_followers=25000,
    )
    assert bucket == PREFERRED_TYPE_BUCKET


def test_classify_reddit_comment_as_personality():
    bucket = classify_item(
        platform=Platform.REDDIT,
        source_type="own_comment",
        text="I think kindness matters a lot",
        media_kind=None,
        author_followers=None,
    )
    assert bucket == PERSONALITY_BUCKET


def test_extract_terms_keeps_hashtags_and_drops_common_words():
    assert extract_terms("Love #jazz and the quiet coffee shop") == [
        "love",
        "jazz",
        "quiet",
        "coffee",
        "shop",
    ]


def test_build_profile_from_items_summarizes_counts_and_terms():
    items = [
        SocialItem(
            user_id=1,
            platform=Platform.X,
            source_type="liked_post",
            source_id="x1",
            text="Live jazz and tiny restaurants",
            bucket=TEXT_BUCKET,
        ),
        SocialItem(
            user_id=1,
            platform=Platform.REDDIT,
            source_type="own_comment",
            source_id="r1",
            text="communication and kindness",
            bucket=PERSONALITY_BUCKET,
        ),
    ]

    profile = build_profile_from_items(items)

    assert profile["item_count"] == 2
    assert profile["platform_counts"] == {"x": 1, "reddit": 1}
    assert "jazz" in profile["interests"]["top_terms"]
    assert "kindness" in profile["personality"]["signals"]


def test_x_own_reply_detection_handles_missing_in_reply_to():
    """own_post when in_reply_to_user_id is absent (reply to deleted account)."""
    tweet = {"id": "99", "text": "agreed", "author_id": "u1"}
    includes = {"users": [{"id": "u1", "username": "sam", "public_metrics": {"followers_count": 100}}], "media": []}
    item = _x_tweet_item(tweet, includes, "own_post")
    assert item.source_type == "own_post"


def test_upsert_stores_image_url_from_raw_json():
    """upsert_social_items stores image_url extracted from raw_json."""
    from sqlmodel import Session, SQLModel, create_engine
    from sqlalchemy.pool import StaticPool
    from app.models import User, PlatformAccount, ConvState
    from app.social_ingest import upsert_social_items, SocialItemInput
    import datetime

    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(eng)
    with Session(eng) as session:
        user = User(phone="+12025550100", name="T", state=ConvState.DONE)
        session.add(user)
        session.flush()
        acct = PlatformAccount(user_id=user.id, platform=Platform.X)
        session.add(acct)
        session.flush()

        raw = {
            "tweet": {"id": "1", "text": "pic", "attachments": {"media_keys": ["3_k"]}},
            "includes": {"media": [{"media_key": "3_k", "type": "photo", "url": "https://pbs.twimg.com/media/test.jpg"}]},
        }
        items = [SocialItemInput(
            platform=Platform.X,
            source_type="liked_post",
            source_id="1",
            text="pic",
            media_kind="photo",
            raw=raw,
        )]
        upsert_social_items(session, acct, items)

        from sqlmodel import select
        from app.models import SocialItem
        stored = session.exec(select(SocialItem)).first()
        assert stored.image_url == "https://pbs.twimg.com/media/test.jpg"
