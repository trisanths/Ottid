import asyncio
import json
import re
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from app.models import SocialItem

_THUMBNAIL_SIZE = (224, 224)


def extract_image_url(item: SocialItem) -> str | None:
    """Extract the best image URL from a SocialItem's stored raw_json."""
    try:
        raw = json.loads(item.raw_json)
    except (json.JSONDecodeError, TypeError):
        return None

    if item.platform.value == "x":
        tweet = raw.get("tweet", {})
        includes = raw.get("includes", {})
        media_map = {m.get("media_key"): m for m in includes.get("media", [])}
        for key in (tweet.get("attachments") or {}).get("media_keys", []):
            m = media_map.get(key, {})
            mtype = m.get("type")
            if mtype == "photo":
                url = m.get("url")
                if url:
                    return url
            elif mtype in ("video", "animated_gif"):
                url = m.get("preview_image_url")
                if url:
                    return url
        for url_obj in (tweet.get("entities") or {}).get("urls", []):
            images = url_obj.get("images")
            if images:
                return images[0].get("url")
        return None

    if item.platform.value == "pinterest":
        images = raw.get("media", {}).get("images", {})
        for size in ("originals", "1200x", "736x", "400x300"):
            entry = images.get(size)
            if entry and entry.get("url"):
                return entry["url"]
        return None

    return None


_DOWNLOAD_CONCURRENCY = 10
_DOWNLOAD_MAX = 50


async def download_images(
    urls: list[str],
    tmp_dir: Path | None = None,
) -> dict[str, Path]:
    """
    Download images, resize to 224x224 for CLIP.
    Capped at _DOWNLOAD_MAX URLs, max _DOWNLOAD_CONCURRENCY in-flight at once.
    Returns {url: local_path} for successes; skips failures silently.
    """
    if not urls:
        return {}
    urls = urls[:_DOWNLOAD_MAX]
    base = tmp_dir or Path(__import__("tempfile").mkdtemp(prefix="ottid_imgs_"))
    base.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(_DOWNLOAD_CONCURRENCY)

    async def fetch_one(url: str, client: httpx.AsyncClient) -> tuple[str, Path | None]:
        safe = re.sub(r"[^a-zA-Z0-9]", "_", url)[-80:] + ".png"
        dest = base / safe
        if dest.exists():
            return url, dest
        async with sem:
            try:
                resp = await client.get(url, timeout=15.0, follow_redirects=True)
                resp.raise_for_status()
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                img = img.resize(_THUMBNAIL_SIZE, Image.LANCZOS)
                img.save(dest, "PNG")
                return url, dest
            except Exception:
                return url, None

    results: dict[str, Path] = {}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
    }
    async with httpx.AsyncClient(headers=headers) as client:
        for url, path in await asyncio.gather(*(fetch_one(u, client) for u in urls)):
            if path is not None:
                results[url] = path
    return results
