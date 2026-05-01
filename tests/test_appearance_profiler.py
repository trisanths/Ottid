import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.models import Platform, SocialItem


def _visual_item(i: int, image_url: str | None = "https://img.example.com/a.jpg") -> SocialItem:
    return SocialItem(
        user_id=1,
        platform=Platform.X,
        source_type="liked_post",
        source_id=str(i),
        media_kind="photo",
        image_url=image_url,
        author_followers=50000,
        text="",
        raw_json="{}",
    )


def test_train_probe_returns_scores_in_0_1():
    import numpy as np
    from app.appearance_profiler import _train_probe
    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((40, 768)).astype(np.float32)
    labels = [1] * 20 + [0] * 20
    scores = _train_probe(embeddings, labels)
    assert len(scores) == 40
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_train_probe_scores_positives_higher_than_negatives_on_average():
    import numpy as np
    from app.appearance_profiler import _train_probe
    rng = np.random.default_rng(0)
    pos = rng.standard_normal((30, 4)).astype(np.float32) + np.array([3, 0, 0, 0])
    neg = rng.standard_normal((30, 4)).astype(np.float32) - np.array([3, 0, 0, 0])
    embeddings = np.vstack([pos, neg])
    labels = [1] * 30 + [0] * 30
    scores = _train_probe(embeddings, labels)
    assert sum(scores[:30]) / 30 > sum(scores[30:]) / 30


def test_cluster_embeddings_groups_similar_vectors():
    import numpy as np
    from app.appearance_profiler import _cluster_embeddings
    rng = np.random.default_rng(1)
    cluster_a = rng.standard_normal((15, 768)).astype(np.float32) * 0.1 + np.array([5] + [0]*767)
    cluster_b = rng.standard_normal((15, 768)).astype(np.float32) * 0.1 + np.array([-5] + [0]*767)
    embeddings = np.vstack([cluster_a, cluster_b])
    labels = _cluster_embeddings(embeddings, min_cluster_size=3)
    valid = [l for l in labels if l >= 0]
    assert len(valid) >= 20


@pytest.mark.asyncio
async def test_label_items_for_probe_calls_gpt4o_and_returns_binary():
    from app.appearance_profiler import _label_items_for_probe

    fake_response = MagicMock()
    fake_response.output_text = json.dumps([
        {"source_id": "0", "label": "attraction_signal"},
        {"source_id": "1", "label": "content_focused"},
        {"source_id": "2", "label": "attraction_signal"},
    ])

    items = [_visual_item(i) for i in range(3)]
    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    with patch("app.appearance_profiler.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.responses.create = AsyncMock(return_value=fake_response)
        labels = await _label_items_for_probe(items, mock_settings)

    assert labels == [1, 0, 1]


@pytest.mark.asyncio
async def test_build_appearance_profile_returns_expected_keys():
    from app.appearance_profiler import build_appearance_profile
    import numpy as np
    from pathlib import Path

    items = [_visual_item(i) for i in range(20)]
    mock_settings = MagicMock()
    mock_settings.openai_api_key = "sk-test"

    fake_clip = [[float(j % 10)] * 768 for j in range(20)]
    fake_labels = [1] * 12 + [0] * 8
    fake_probe_scores = [0.8] * 12 + [0.2] * 8
    fake_cluster_labels = [0] * 6 + [1] * 6 + [-1] * 8

    with patch("app.appearance_profiler.embed_images", return_value=fake_clip), \
         patch("app.appearance_profiler.download_images", new_callable=AsyncMock, return_value={
             "https://img.example.com/a.jpg": Path("/tmp/img.png")
         }), \
         patch("app.appearance_profiler._label_items_for_probe", new_callable=AsyncMock, return_value=fake_labels), \
         patch("app.appearance_profiler._train_probe", return_value=fake_probe_scores), \
         patch("app.appearance_profiler._cluster_embeddings", return_value=fake_cluster_labels), \
         patch("app.appearance_profiler._describe_cluster", new_callable=AsyncMock, return_value={
             "is_person_focused": True,
             "meme_or_text_overlay": False,
             "aesthetic_descriptors": ["athletic streetwear"],
             "physical_descriptors": ["dark hair"],
             "style_cues": ["neutral tones"],
             "confidence": 0.88,
         }):
        result = await build_appearance_profile(items, mock_settings)

    assert "aesthetic_profile" in result
    assert "physical_preference_raw" in result
    assert "archetypes" in result
    assert "confidence" in result
    assert isinstance(result["aesthetic_profile"], list)
