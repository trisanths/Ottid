import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.models import Platform, SocialItem


def _item(i, bucket="interests", confidence=0.7):
    return SocialItem(
        user_id=1, platform=Platform.X, source_type="liked_post",
        source_id=str(i), text=f"text {i}", raw_json="{}", bucket=bucket,
    )


def test_select_representative_items_picks_diverse_buckets():
    from app.profile_synthesis import _select_representative_items
    items = (
        [_item(i, "interests") for i in range(50)]
        + [_item(i + 50, "personality") for i in range(30)]
        + [_item(i + 80, "preferred_type") for i in range(20)]
    )
    selected = _select_representative_items(items, max_items=30)
    buckets = {it.bucket for it in selected}
    assert "interests" in buckets
    assert "personality" in buckets
    assert "preferred_type" in buckets
    assert len(selected) <= 30


def test_select_representative_ensures_minimum_per_bucket():
    from app.profile_synthesis import _select_representative_items
    items = (
        [_item(i, "interests") for i in range(80)]
        + [_item(i + 80, "career_goals") for i in range(3)]
    )
    selected = _select_representative_items(items, max_items=50)
    career = [it for it in selected if it.bucket == "career_goals"]
    assert len(career) == 3


@pytest.mark.asyncio
async def test_synthesize_returns_v3_schema():
    from app.profile_synthesis import synthesize

    items = [_item(i) for i in range(15)]
    fused = {
        "entity_graph": [{"name": "The 1975", "type": "artist", "salience": 0.9,
                          "platforms": ["x"], "evidence_count": 10, "evidence": []}],
        "interest_graph": {"interests": {"specifics": ["hiking"], "evidence": 12, "platforms": ["x"]}},
        "communication_fingerprint": {"humor_type": "dry_ironic", "intellectual_depth": 0.8,
                                       "emotional_vocabulary_richness": 0.7, "communication_style": "verbose",
                                       "assertiveness": 0.6, "empathy_markers": [], "lexical_diversity": 0.65},
        "relationship_values": {"relationship_intent": "serious", "dealbreakers": [],
                                "green_flags": [], "family_intent": "open", "communication_expectations": []},
        "discovered_clusters": [{"label": "music / indie", "size": 8, "source_ids": [], "top_terms": ["music"]}],
        "life_stage": {"career_stage": "early_career", "family_intent": "someday", "travel_style": "adventure",
                       "location_signals": [], "life_phase": "building"},
        "appearance": {"aesthetic_profile": ["athletic streetwear"], "physical_preference_raw": ["dark hair"],
                       "archetypes": [], "item_count": 5, "confidence": 0.8},
        "contradictions": [],
    }

    fake_profile_card = {
        "headline": "Indie music lover with trail running energy",
        "dating_read": "...", "ideal_type": "...", "appearance_read": "...",
        "relationship_style": "...", "personality_read": "...",
        "interest_constellation": ["indie music", "hiking"], "career_and_ambition": "...",
        "artists_and_culture": "The 1975, Phoebe Bridgers",
        "conversation_starters": ["What's the last concert you went to?"],
        "date_ideas": ["Live music show"], "compatibility_tags": ["curious", "active"],
        "match_dimensions": [{"dimension": "personality", "value": "playful",
                              "strength": 0.8, "evidence_terms": ["humor"]}],
        "unknowns": [], "confidence": 0.85,
    }

    fake_resp = MagicMock()
    fake_resp.output_text = json.dumps(fake_profile_card)

    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    with patch("app.profile_synthesis.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.responses.create = AsyncMock(return_value=fake_resp)
        result = await synthesize(
            items=items,
            fused=fused,
            user_name="Sam",
            preferred_gender="women",
            settings=mock_settings,
        )

    assert result["version"] == "synthesis.v3"
    assert "appearance_preferences" in result
    assert "interest_graph" in result
    assert "personality" in result
    assert "relationship_style" in result
    assert "life_stage" in result
    assert "entity_graph" in result
    assert "profile_card" in result
    assert result["profile_card"]["headline"] == "Indie music lover with trail running energy"
