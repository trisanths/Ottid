import json

from app.config import Settings
from app.models import Platform, SocialItem
from app.profile_enrichment import enrich_profile
from app.social_ingest import build_profile_from_items


def _settings(**overrides):
    values = {
        "twilio_account_sid": "ACtest",
        "twilio_auth_token": "tok",
        "twilio_from_number": "+15555550000",
        "public_base_url": "https://ottid.test",
    }
    values.update(overrides)
    return Settings(**values)


def _profile_and_items():
    items = [
        SocialItem(
            user_id=1,
            platform=Platform.REDDIT,
            source_type="own_comment",
            source_id="r1",
            text="kindness communication jazz coffee and tiny restaurants",
        )
    ]
    return build_profile_from_items(items), items


def test_enrich_profile_adds_deterministic_card_without_openai_key():
    profile, items = _profile_and_items()

    enriched = enrich_profile(
        profile,
        items,
        user_name="Sam",
        preferred_gender="women",
        settings=_settings(openai_api_key=None),
    )

    assert enriched["enrichment"]["mode"] == "deterministic"
    assert "Sam" in enriched["profile_card"]["headline"]
    assert enriched["profile_card"]["conversation_starters"]
    assert enriched["profile_card"]["match_dimensions"]
    assert enriched["profile_blueprint"]["draft_profile_card"] == enriched["profile_card"]
    assert "match_blueprint" in enriched["profile_blueprint"]


def test_enrich_profile_uses_openai_response_when_configured(monkeypatch):
    profile, items = _profile_and_items()
    expected = {
        "headline": "Sam: thoughtful culture-first dater",
        "dating_read": "Warm, curious, and responsive to conversation depth.",
        "ideal_type": "Prefers women with clear visual and cultural chemistry.",
        "appearance_read": "Appearance evidence is still conservative.",
        "relationship_style": "Values communication.",
        "personality_read": "Kind and curious.",
        "interest_constellation": ["jazz", "coffee"],
        "career_and_ambition": "Not enough signal yet.",
        "artists_and_culture": "Jazz appears repeatedly.",
        "conversation_starters": ["Ask about the best tiny restaurant they found."],
        "date_ideas": ["A small jazz bar after coffee."],
        "compatibility_tags": ["kind", "curious", "jazz"],
        "match_dimensions": [
            {
                "dimension": "personality",
                "value": "kind",
                "strength": 0.8,
                "evidence_terms": ["kindness"],
            }
        ],
        "unknowns": ["Career signal is sparse."],
        "confidence": 0.82,
    }

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "output": [
                    {
                        "content": [
                            {"type": "output_text", "text": json.dumps(expected)}
                        ]
                    }
                ]
            }

    captured = {}

    def fake_request(*args, **kwargs):
        captured["payload"] = kwargs["json"]
        return FakeResponse()

    monkeypatch.setattr("app.profile_enrichment.request_with_retries", fake_request)

    enriched = enrich_profile(
        profile,
        items,
        user_name="Sam",
        preferred_gender="women",
        settings=_settings(openai_api_key="sk-test"),
    )

    assert enriched["enrichment"]["mode"] == "openai_responses"
    assert enriched["profile_card"] == expected
    request_body = json.loads(captured["payload"]["input"][1]["content"][0]["text"])
    assert "draft_profile_card" in request_body
    assert "grounding_rules" in request_body
