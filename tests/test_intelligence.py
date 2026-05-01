import json

from sqlmodel import Session, select

from app.config import Settings
from app.intelligence import (
    build_social_intelligence,
    image_urls_for_item,
    openai_embeddings,
    openai_vision,
    persist_social_item_analysis,
)
from app.models import Platform, SocialItem, SocialItemAnalysis


def _settings(**overrides):
    values = {
        "twilio_account_sid": "ACtest",
        "twilio_auth_token": "tok",
        "twilio_from_number": "+15555550000",
        "public_base_url": "https://ottid.test",
    }
    values.update(overrides)
    return Settings(**values)


def test_local_intelligence_builds_semantic_topics_and_entities():
    items = [
        SocialItem(
            id=1,
            user_id=1,
            platform=Platform.REDDIT,
            source_type="own_comment",
            source_id="r1",
            text="I love espresso bars, latte art, cozy cafes, and live jazz nights.",
        ),
        SocialItem(
            id=2,
            user_id=1,
            platform=Platform.PINTEREST,
            source_type="saved_pin",
            source_id="p1",
            title="pour over coffee cafe design",
            media_kind="pin",
        ),
    ]

    intelligence = build_social_intelligence(items, settings=_settings(openai_api_key=None))

    topic_labels = [topic["label"] for topic in intelligence["semantic_topics"]]
    entity_names = [entity["name"].lower() for entity in intelligence["entity_graph"]["entities"]]
    assert "coffee and cafe culture" in topic_labels
    assert any("espresso" in name or "coffee" in name for name in entity_names)
    assert intelligence["semantic_clusters"]
    assert intelligence["modes"]["embeddings"] == "local_hash_fallback"


def test_persist_social_item_analysis_saves_embeddings_and_topics(engine):
    item = SocialItem(
        user_id=1,
        platform=Platform.REDDIT,
        source_type="own_comment",
        source_id="r1",
        text="espresso cafe jazz",
    )
    with Session(engine) as session:
        session.add(item)
        session.commit()
        session.refresh(item)
        item_id = item.id
        intelligence = build_social_intelligence([item], settings=_settings(openai_api_key=None))
        persist_social_item_analysis(session, [item], intelligence)
        session.commit()

        saved = session.exec(select(SocialItemAnalysis)).one()

    assert saved.social_item_id == item_id
    assert json.loads(saved.embedding_json)
    assert json.loads(saved.semantic_topics_json)


def test_openai_embeddings_uses_embedding_endpoint(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }

    def fake_request(client, method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["payload"] = kwargs["json"]
        return FakeResponse()

    monkeypatch.setattr("app.intelligence.request_with_retries", fake_request)

    embeddings = openai_embeddings(
        ["coffee", "jazz"],
        settings=_settings(openai_api_key="sk-test", openai_embedding_dimensions=2),
        api_key="sk-test",
    )

    assert captured["url"].endswith("/v1/embeddings")
    assert captured["payload"]["model"] == "text-embedding-3-small"
    assert captured["payload"]["dimensions"] == 2
    assert embeddings == [[1.0, 0.0], [0.0, 1.0]]


def test_openai_vision_sends_image_inputs(monkeypatch):
    captured = {}
    expected = {
        "images": [
            {
                "source_id": "x1",
                "visual_summary": "person in a black jacket at a concert",
                "is_person_focused": True,
                "is_meme_or_text_post": False,
                "objects": ["stage"],
                "style_cues": ["black jacket"],
                "appearance_cues": ["minimal styling"],
                "text_on_image": [],
                "confidence": 0.8,
            }
        ]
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

    def fake_request(client, method, url, **kwargs):
        captured["payload"] = kwargs["json"]
        return FakeResponse()

    monkeypatch.setattr("app.intelligence.request_with_retries", fake_request)

    vision = openai_vision(
        [
            {
                "source_id": "x1",
                "platform": "x",
                "source_type": "liked_post",
                "image_url": "https://example.test/image.jpg",
            }
        ],
        settings=_settings(openai_api_key="sk-test"),
        api_key="sk-test",
    )

    content = captured["payload"]["input"][0]["content"]
    assert any(part.get("type") == "input_image" for part in content)
    assert vision["appearance_preference_cues"] == ["minimal styling"]


def test_image_urls_for_item_finds_nested_raw_images():
    item = SocialItem(
        user_id=1,
        platform=Platform.X,
        source_type="liked_post",
        source_id="x1",
        raw_json=json.dumps(
            {
                "tweet": {"id": "x1"},
                "includes": {
                    "media": [
                        {"url": "https://cdn.example.test/photo.webp"},
                        {"preview_image_url": "https://cdn.example.test/preview.jpg"},
                    ]
                },
            }
        ),
    )

    urls = image_urls_for_item(item)

    assert "https://cdn.example.test/photo.webp" in urls
    assert "https://cdn.example.test/preview.jpg" in urls
