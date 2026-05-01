from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
from openai import AsyncOpenAI

from app.config import Settings

_OPENAI_BATCH = 100
_OPENAI_MODEL = "text-embedding-3-large"
_OPENAI_DIMS = 3072

_CLIP_MODEL = "ViT-L-14"
_CLIP_PRETRAINED = "laion2b_s32b_b82k"
_CLIP_DIMS = 768


async def embed_texts(texts: Sequence[str], settings: Settings) -> list[list[float]]:
    """Create text embeddings in batches of 100."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY required for text embedding")
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    results: list[list[float]] = []
    for i in range(0, len(texts), _OPENAI_BATCH):
        batch = list(texts[i : i + _OPENAI_BATCH])
        resp = await client.embeddings.create(
            model=_OPENAI_MODEL,
            input=batch,
            dimensions=_OPENAI_DIMS,
        )
        results.extend(d.embedding for d in resp.data)
    return results


@lru_cache(maxsize=1)
def _load_clip():
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms(
        _CLIP_MODEL, pretrained=_CLIP_PRETRAINED
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), preprocess, device


def embed_images(paths: Sequence[Path]) -> list[list[float]]:
    """CLIP ViT-L/14, 768 dims. Runs locally on CPU (or CUDA)."""
    import torch
    from PIL import Image
    model, preprocess, device = _load_clip()
    results = []
    with torch.no_grad():
        for path in paths:
            img = Image.open(path).convert("RGB")
            tensor = preprocess(img).unsqueeze(0).to(device)
            feat = model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            results.append(feat.squeeze().cpu().tolist())
    return results


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom else 0.0
