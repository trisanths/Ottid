import json
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from app.image_utils import extract_image_url, download_images
from app.models import Platform, SocialItem


def _x_item(raw: dict) -> SocialItem:
    return SocialItem(
        user_id=1,
        platform=Platform.X,
        source_type="liked_post",
        source_id="x1",
        raw_json=json.dumps(raw),
    )


def test_extract_x_image_from_media_attachment():
    raw = {
        "tweet": {
            "id": "1",
            "text": "cool pic",
            "attachments": {"media_keys": ["3_abc"]},
        },
        "includes": {
            "media": [{"media_key": "3_abc", "type": "photo", "url": "https://pbs.twimg.com/media/abc.jpg"}],
        },
    }
    assert extract_image_url(_x_item(raw)) == "https://pbs.twimg.com/media/abc.jpg"


def test_extract_x_image_from_entity_url_preview():
    raw = {
        "tweet": {
            "id": "1",
            "text": "check this out https://t.co/abc",
            "entities": {
                "urls": [{"url": "https://t.co/abc", "images": [{"url": "https://pbs.twimg.com/card_img/abc.jpg"}]}]
            },
        },
        "includes": {},
    }
    assert extract_image_url(_x_item(raw)) == "https://pbs.twimg.com/card_img/abc.jpg"


def test_extract_x_video_uses_preview_image():
    raw = {
        "tweet": {"id": "1", "text": "vid", "attachments": {"media_keys": ["7_vid"]}},
        "includes": {"media": [{"media_key": "7_vid", "type": "video", "preview_image_url": "https://pbs.twimg.com/ext_tw_video_thumb/abc/img/preview.jpg"}]},
    }
    assert extract_image_url(_x_item(raw)) == "https://pbs.twimg.com/ext_tw_video_thumb/abc/img/preview.jpg"


def test_extract_x_text_only_returns_none():
    raw = {"tweet": {"id": "1", "text": "just words"}, "includes": {}}
    assert extract_image_url(_x_item(raw)) is None


def test_extract_pinterest_image():
    raw = {"media": {"images": {"originals": {"url": "https://i.pinimg.com/originals/ab.jpg"}}}}
    item = SocialItem(
        user_id=1,
        platform=Platform.PINTEREST,
        source_type="saved_pin",
        source_id="p1",
        raw_json=json.dumps(raw),
    )
    assert extract_image_url(item) == "https://i.pinimg.com/originals/ab.jpg"


@pytest.mark.asyncio
async def test_download_images_returns_resized_files(tmp_path):
    from PIL import Image
    import io
    img = Image.new("RGB", (400, 400), color=(128, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    fake_img_bytes = buf.getvalue()

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.content = fake_img_bytes

    with patch("app.image_utils.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)
        result = await download_images(["https://example.com/img.jpg"], tmp_dir=tmp_path)

    assert "https://example.com/img.jpg" in result
    path = result["https://example.com/img.jpg"]
    downloaded = Image.open(path)
    assert downloaded.size == (224, 224)


@pytest.mark.asyncio
async def test_download_images_skips_broken_url(tmp_path):
    with patch("app.image_utils.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=Exception("network error"))
        result = await download_images(["https://broken.example.com/img.jpg"], tmp_dir=tmp_path)
    assert result == {}
