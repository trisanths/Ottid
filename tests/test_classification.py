from app.classification import (
    CAREER_BUCKET,
    MUSIC_ARTS_BUCKET,
    PERSONALITY_BUCKET,
    PREFERRED_APPEARANCE_BUCKET,
    RELATIONSHIP_BUCKET,
    classify_item_fields,
    synthesize_profile,
)
from app.models import Platform, SocialItem


def test_x_liked_visual_from_high_reach_author_is_appearance():
    result = classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="",
        media_kind="image",
        author_followers=65000,
    )

    assert result.bucket == PREFERRED_APPEARANCE_BUCKET
    assert result.confidence > 0.8
    assert "high_reach_author" in result.reasons


def test_meme_visual_is_not_appearance_even_with_followers():
    result = classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="me when the first date says they hate jazz lol",
        media_kind="image",
        author_followers=250000,
    )

    assert result.bucket == PERSONALITY_BUCKET
    assert "humor_or_meme_signal" in result.reasons
    assert "humor_or_meme_signal" in result.suppressors


def test_text_heavy_visual_is_not_misread_as_appearance():
    result = classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="startup founder product design career goals chart",
        media_kind="image",
        author_followers=250000,
    )

    assert result.bucket == CAREER_BUCKET
    assert "substantive_text_interest_signal" in result.suppressors


def test_own_or_created_visuals_are_not_appearance_preferences():
    result = classify_item_fields(
        platform=Platform.PINTEREST,
        source_type="created_pin",
        title="beautiful outfit style",
        media_kind="pin",
        author_followers=90000,
    )

    assert result.bucket != PREFERRED_APPEARANCE_BUCKET
    assert "creator_owned_content" in result.suppressors


def test_text_categories_route_to_specific_profile_buckets():
    assert classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="startup founder product design career goals",
    ).bucket == CAREER_BUCKET
    assert classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="jazz vinyl album concert playlist",
    ).bucket == MUSIC_ARTS_BUCKET
    assert classify_item_fields(
        platform=Platform.X,
        source_type="liked_post",
        text="communication trust commitment dating",
    ).bucket == RELATIONSHIP_BUCKET


def test_synthesize_profile_builds_appearance_and_interest_sections():
    items = [
        SocialItem(
            user_id=1,
            platform=Platform.X,
            source_type="liked_post",
            source_id="x1",
            text="",
            author_username="modelperson",
            author_followers=100000,
            media_kind="image",
        ),
        SocialItem(
            user_id=1,
            platform=Platform.REDDIT,
            source_type="own_comment",
            source_id="r1",
            text="I value communication and kindness in dating",
        ),
        SocialItem(
            user_id=1,
            platform=Platform.PINTEREST,
            source_type="saved_pin",
            source_id="p1",
            title="jazz coffee restaurants",
            media_kind="pin",
        ),
    ]

    profile = synthesize_profile(items)

    assert profile["appearance_preferences"]["item_count"] == 1
    assert profile["bucket_counts"][PREFERRED_APPEARANCE_BUCKET] == 1
    assert "kindness" in profile["personality"]["signals"]
    assert "jazz" in profile["interests"]["top_terms"]
    assert profile["signal_quality"]["personality"]["evidence_count"] == 1
    assert profile["match_blueprint"]["primary_dimensions"]
    assert "low_item_count" in profile["calibration_quality"]["notes"]
