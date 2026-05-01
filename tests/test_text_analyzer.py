import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import numpy as np

from app.models import Platform, SocialItem


def _item(i, source_type="liked_post", platform=Platform.X, text="I love indie music and hiking"):
    return SocialItem(
        user_id=1,
        platform=platform,
        source_type=source_type,
        source_id=str(i),
        text=text,
        raw_json="{}",
    )


def test_discover_topics_returns_clusters_with_labels():
    from app.text_analyzer import _discover_topics
    rng = np.random.default_rng(42)
    group_a = rng.standard_normal((10, 8)).astype(np.float32) * 0.1 + 5
    group_b = rng.standard_normal((10, 8)).astype(np.float32) * 0.1 - 5
    embeddings = np.vstack([group_a, group_b]).tolist()
    items = [_item(i) for i in range(20)]
    clusters = _discover_topics(items, embeddings, n_components=2)
    valid = [c for c in clusters if c["size"] >= 2]
    assert len(valid) >= 1
    assert "label" in clusters[0]
    assert "size" in clusters[0]
    assert "source_ids" in clusters[0]


@pytest.mark.asyncio
async def test_extract_entities_paginates_all_items():
    from app.text_analyzer import _extract_entities_batched

    items = [_item(i) for i in range(75)]
    calls = []

    async def fake_create(**kwargs):
        calls.append(len(json.loads(kwargs.get("input", "[]"))))
        r = MagicMock()
        r.output_text = json.dumps([
            {"name": f"Entity{calls[-1]}", "type": "artist",
             "salience": 0.8, "evidence": ["example"], "source_ids": [str(i) for i in range(3)]}
        ])
        return r

    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    with patch("app.text_analyzer.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.responses.create = fake_create
        entities = await _extract_entities_batched(items, mock_settings)

    assert len(calls) == 2
    assert calls[0] == 60
    assert calls[1] == 15
    assert len(entities) >= 1


@pytest.mark.asyncio
async def test_extract_communication_style_uses_own_content_only():
    from app.text_analyzer import _extract_communication_style

    all_items = [
        _item(0, "own_post", text="I think kindness is everything, really."),
        _item(1, "own_reply", text="Totally agree, empathy matters."),
        _item(2, "liked_post", text="hot take: pineapple on pizza"),
    ]
    captured = {}

    async def fake_create(**kwargs):
        captured["input"] = kwargs.get("input", "")
        r = MagicMock()
        r.output_text = json.dumps({
            "humor_type": "dry_ironic",
            "emotional_vocabulary_richness": 0.72,
            "intellectual_depth": 0.65,
            "communication_style": "thoughtful",
            "assertiveness": 0.5,
            "empathy_markers": ["validates feelings"],
            "lexical_diversity": 0.6,
        })
        return r

    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    with patch("app.text_analyzer.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.responses.create = fake_create
        style = await _extract_communication_style(all_items, mock_settings)

    sent = json.loads(captured["input"])
    assert len(sent) == 2
    assert all(s["source_type"] in ("own_post", "own_reply") for s in sent)
    assert style["humor_type"] == "dry_ironic"


@pytest.mark.asyncio
async def test_analyze_text_returns_required_keys():
    from app.text_analyzer import analyze_text

    items = [_item(i) for i in range(10)]
    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    fake_embeddings = [[0.1] * 3072 for _ in items]
    fake_entities = [{"name": "The 1975", "type": "artist", "salience": 0.9, "evidence": [], "source_ids": []}]
    fake_style = {"humor_type": "dry_ironic", "emotional_vocabulary_richness": 0.7,
                  "intellectual_depth": 0.8, "communication_style": "verbose",
                  "assertiveness": 0.6, "empathy_markers": [], "lexical_diversity": 0.7}
    fake_relationships = {"relationship_intent": "serious", "dealbreakers": [],
                          "green_flags": [], "family_intent": "open",
                          "communication_expectations": []}
    fake_life_stage = {"career_stage": "early_career", "family_intent": "someday_open",
                       "travel_style": "adventure", "location_signals": [], "life_phase": "building"}

    with patch("app.text_analyzer.embed_texts", new_callable=AsyncMock, return_value=fake_embeddings), \
         patch("app.text_analyzer._extract_entities_batched", new_callable=AsyncMock, return_value=fake_entities), \
         patch("app.text_analyzer._extract_communication_style", new_callable=AsyncMock, return_value=fake_style), \
         patch("app.text_analyzer._extract_relationship_values", new_callable=AsyncMock, return_value=fake_relationships), \
         patch("app.text_analyzer._infer_life_stage", new_callable=AsyncMock, return_value=fake_life_stage):

        result = await analyze_text(items, mock_settings)

    for key in ("entity_graph", "interest_graph", "communication_fingerprint",
                "relationship_values", "discovered_clusters", "life_stage"):
        assert key in result, f"Missing key: {key}"
