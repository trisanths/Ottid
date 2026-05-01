from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import numpy as np


def _settings(with_key=True):
    from unittest.mock import MagicMock
    s = MagicMock()
    s.openai_api_key = "sk-test" if with_key else None
    return s


@pytest.mark.asyncio
async def test_embed_texts_batches_and_returns_vectors():
    from app.embeddings import embed_texts
    fake_embeddings = [[0.1] * 3072, [0.2] * 3072]
    mock_response = MagicMock()
    mock_response.data = [MagicMock(embedding=e) for e in fake_embeddings]

    with patch("app.embeddings.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        result = await embed_texts(["hello", "world"], _settings())

    assert len(result) == 2
    assert len(result[0]) == 3072
    mock_client.embeddings.create.assert_called_once()


@pytest.mark.asyncio
async def test_embed_texts_raises_without_api_key():
    from app.embeddings import embed_texts
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await embed_texts(["hello"], _settings(with_key=False))


@pytest.mark.asyncio
async def test_embed_texts_splits_into_batches_of_100():
    from app.embeddings import embed_texts
    texts = [f"text {i}" for i in range(150)]
    calls = []

    async def fake_create(**kwargs):
        batch = kwargs["input"]
        calls.append(len(batch))
        r = MagicMock()
        r.data = [MagicMock(embedding=[0.0] * 3072) for _ in batch]
        return r

    with patch("app.embeddings.AsyncOpenAI") as mock_cls:
        mock_client = AsyncMock()
        mock_cls.return_value = mock_client
        mock_client.embeddings.create = fake_create
        result = await embed_texts(texts, _settings())

    assert calls == [100, 50]
    assert len(result) == 150


def test_embed_images_returns_vectors_per_image(tmp_path):
    from app.embeddings import embed_images
    from PIL import Image

    imgs = []
    for i in range(3):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (224, 224), color=(i * 80, 100, 150)).save(p)
        imgs.append(p)

    from app.embeddings import _load_clip
    _load_clip.cache_clear()

    with patch("app.embeddings._load_clip") as mock_load:
        import torch
        mock_model = MagicMock()
        mock_model.encode_image = MagicMock(
            return_value=torch.randn(1, 768)
        )
        mock_preprocess = MagicMock(return_value=torch.randn(3, 224, 224))
        mock_load.return_value = (mock_model, mock_preprocess, "cpu")
        result = embed_images(imgs)

    _load_clip.cache_clear()

    assert len(result) == 3
    assert len(result[0]) == 768


def test_cosine_similarity_orthogonal_vectors():
    from app.embeddings import cosine_similarity
    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)


def test_cosine_similarity_identical_vectors():
    from app.embeddings import cosine_similarity
    a = [0.5, 0.5, 0.5]
    assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-6)
