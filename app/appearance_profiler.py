from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from openai import AsyncOpenAI

from app.config import Settings
from app.embeddings import embed_images
from app.image_utils import download_images
from app.models import SocialItem

logger = logging.getLogger(__name__)

_PROBE_SAMPLE = 200
_PROBE_THRESHOLD = 0.55
_VISION_PER_CLUSTER = 5

_LABEL_SYSTEM = (
    "You classify social media items as attraction signals or content.\n"
    "Return JSON array: [{\"source_id\": \"...\", \"label\": \"attraction_signal\" | \"content_focused\"}, ...]"
)

_VISION_SCHEMA = {
    "type": "object",
    "properties": {
        "is_person_focused": {"type": "boolean"},
        "meme_or_text_overlay": {"type": "boolean"},
        "aesthetic_descriptors": {"type": "array", "items": {"type": "string"}},
        "physical_descriptors": {"type": "array", "items": {"type": "string"}},
        "style_cues": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["is_person_focused", "meme_or_text_overlay",
                 "aesthetic_descriptors", "physical_descriptors",
                 "style_cues", "confidence"],
    "additionalProperties": False,
}

_VISION_SYSTEM = (
    "Analyze liked images to understand visual attraction preferences. "
    "Describe aesthetic style, physical traits (only if a person is clearly the focus), "
    "and styling cues. Be specific and objective. "
    "aesthetic_descriptors: visual style/vibe. "
    "physical_descriptors: physical traits (only when is_person_focused=true). "
    "style_cues: clothing, colour palette, setting."
)


async def build_appearance_profile(
    items: Sequence[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    """
    Main entry point. Takes visual SocialItems (image_url not None).
    Returns:
      aesthetic_profile: list[str]
      physical_preference_raw: list[str]
      archetypes: list[dict]
      item_count: int
      confidence: float
    """
    import time as _time
    visual = [it for it in items if it.image_url]
    logger.info("[appearance] %d items have image_url (out of %d total)", len(visual), len(items))
    if not visual:
        return _empty_result()

    # 1. Download images
    logger.info("[appearance] Downloading %d images...", len(visual))
    t0 = _time.monotonic()
    urls = [it.image_url for it in visual if it.image_url]
    url_map = await download_images(urls)
    downloadable = [it for it in visual if it.image_url and it.image_url in url_map]
    logger.info("[appearance] Downloaded %d/%d images in %.1fs",
                len(downloadable), len(visual), _time.monotonic() - t0)
    if not downloadable:
        return _empty_result()

    paths = [url_map[it.image_url] for it in downloadable]

    # 2. CLIP embeddings (sync, run in executor)
    logger.info("[appearance] Loading CLIP and embedding %d images (first run downloads ~600MB model)...", len(paths))
    t0 = _time.monotonic()
    loop = asyncio.get_running_loop()
    clip_vecs = await loop.run_in_executor(None, embed_images, paths)
    embeddings = np.array(clip_vecs, dtype=np.float32)
    logger.info("[appearance] CLIP embeddings done in %.1fs", _time.monotonic() - t0)

    # 3. Label sample, then train the preference probe.
    sample_size = min(_PROBE_SAMPLE, len(downloadable))
    sample_items = downloadable[:sample_size]
    sample_embeddings = embeddings[:sample_size]

    logger.info("[appearance] Labeling %d sample items as attraction vs content...", sample_size)
    t0 = _time.monotonic()
    labels = await _label_items_for_probe(sample_items, settings)
    logger.info("[appearance] Labeled in %.1fs (positives: %d, negatives: %d)",
                _time.monotonic() - t0, sum(labels), len(labels) - sum(labels))
    probe_scores = _train_probe(sample_embeddings, labels)

    # Score remaining items if more than sample
    if len(downloadable) > sample_size:
        if len(set(labels)) < 2:
            constant = float(labels[0]) if labels else 0.0
            all_scores = [constant] * len(embeddings)
        else:
            clf = _fit_logistic(sample_embeddings, labels)
            all_scores = clf.predict_proba(embeddings)[:, 1].tolist()
    else:
        all_scores = probe_scores

    # 4. Filter to attraction items
    attraction_idx = [i for i, s in enumerate(all_scores) if s >= _PROBE_THRESHOLD]
    logger.info("[appearance] %d/%d items pass attraction threshold (>= %.2f)",
                len(attraction_idx), len(all_scores), _PROBE_THRESHOLD)
    if not attraction_idx:
        return _empty_result()

    attraction_embeddings = embeddings[attraction_idx]
    attraction_items = [downloadable[i] for i in attraction_idx]

    # 5. HDBSCAN clustering
    logger.info("[appearance] HDBSCAN clustering %d filtered items...", len(attraction_idx))
    cluster_labels = _cluster_embeddings(attraction_embeddings, min_cluster_size=3)
    n_clusters = len({l for l in cluster_labels if l >= 0})
    logger.info("[appearance] Found %d archetype clusters (noise: %d items)",
                n_clusters, sum(1 for l in cluster_labels if l < 0))

    # 6. Describe representative images per cluster.
    clusters: dict[int, list[int]] = defaultdict(list)
    for pos, lbl in enumerate(cluster_labels):
        if lbl >= 0:
            clusters[lbl].append(pos)

    archetypes: list[dict[str, Any]] = []
    all_aesthetic: list[str] = []
    all_physical: list[str] = []
    confidences: list[float] = []

    if clusters:
        logger.info("[appearance] Describing %d visual cluster representatives...", len(clusters))
        t0 = _time.monotonic()
    cluster_tasks = [
        _describe_cluster(
            [attraction_items[i] for i in member_indices[:_VISION_PER_CLUSTER]],
            settings,
        )
        for member_indices in clusters.values()
    ]
    descriptions = await asyncio.gather(*cluster_tasks)
    if clusters:
        logger.info("[appearance] Vision done in %.1fs", _time.monotonic() - t0)

    for cluster_id, (member_indices, desc) in enumerate(zip(clusters.values(), descriptions)):
        if desc.get("meme_or_text_overlay"):
            continue
        conf = float(desc.get("confidence", 0.5))
        confidences.append(conf)
        all_aesthetic.extend(desc.get("aesthetic_descriptors", []))
        if desc.get("is_person_focused"):
            all_physical.extend(desc.get("physical_descriptors", []))
        archetypes.append({
            "cluster_id": cluster_id,
            "size": len(member_indices),
            "confidence": conf,
            "aesthetic_descriptors": desc.get("aesthetic_descriptors", []),
            "physical_descriptors": desc.get("physical_descriptors", []) if desc.get("is_person_focused") else [],
            "style_cues": desc.get("style_cues", []),
        })

    aesthetic_profile = list(dict.fromkeys(all_aesthetic))[:20]
    physical_preference_raw = list(dict.fromkeys(all_physical))[:15]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        "aesthetic_profile": aesthetic_profile,
        "physical_preference_raw": physical_preference_raw,
        "archetypes": archetypes,
        "item_count": len(attraction_items),
        "confidence": round(avg_confidence, 3),
    }


async def _label_items_for_probe(
    items: Sequence[SocialItem],
    settings: Settings,
) -> list[int]:
    """Label a sample of items as 1 (attraction) or 0 (content)."""
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    payload = [
        {
            "source_id": it.source_id,
            "platform": it.platform.value,
            "source_type": it.source_type,
            "text": (it.text or "")[:200],
            "media_kind": it.media_kind,
            "author_followers": it.author_followers,
        }
        for it in items
    ]

    resp = await client.responses.create(
        model=settings.openai_extraction_model,
        instructions=_LABEL_SYSTEM,
        input=json.dumps(payload),
    )
    try:
        labeled = json.loads(resp.output_text)
        id_to_label = {str(r["source_id"]): r["label"] for r in labeled}
    except Exception:
        return [0] * len(items)

    return [
        1 if id_to_label.get(it.source_id, "content_focused") == "attraction_signal" else 0
        for it in items
    ]


def _train_probe(embeddings: np.ndarray, labels: list[int]) -> list[float]:
    """Fit LogisticRegression on CLIP embeddings → binary labels. Return prob scores."""
    if len(set(labels)) < 2:
        constant = float(labels[0]) if labels else 0.0
        return [constant] * len(embeddings)
    clf = _fit_logistic(embeddings, labels)
    return clf.predict_proba(embeddings)[:, 1].tolist()


def _fit_logistic(embeddings: np.ndarray, labels: list[int]):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=0.1, max_iter=300, solver="lbfgs")
    clf.fit(embeddings, labels)
    return clf


def _cluster_embeddings(embeddings: np.ndarray, min_cluster_size: int = 3) -> list[int]:
    """HDBSCAN on CLIP embeddings. Returns cluster label per item (-1 = noise)."""
    import hdbscan
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=2,
        metric="euclidean",
    )
    clusterer.fit(embeddings)
    return clusterer.labels_.tolist()


async def _describe_cluster(
    items: Sequence[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    """Describe representative cluster images as structured data."""
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    image_content = []
    for it in items:
        if it.image_url:
            image_content.append({
                "type": "input_image",
                "image_url": it.image_url,
                "detail": "auto",
            })

    if not image_content:
        return _empty_cluster_desc()

    try:
        resp = await client.responses.create(
            model=settings.openai_vision_model,
            instructions=_VISION_SYSTEM,
            input=[{"role": "user", "content": image_content}],
            text={"format": {"type": "json_schema", "name": "cluster_description",
                             "schema": _VISION_SCHEMA, "strict": True}},
        )
        return json.loads(resp.output_text)
    except Exception as exc:
        logger.warning("Vision cluster description failed: %s", exc)
        return _empty_cluster_desc()


def _empty_cluster_desc() -> dict[str, Any]:
    return {
        "is_person_focused": False,
        "meme_or_text_overlay": True,
        "aesthetic_descriptors": [],
        "physical_descriptors": [],
        "style_cues": [],
        "confidence": 0.0,
    }


def _empty_result() -> dict[str, Any]:
    return {
        "aesthetic_profile": [],
        "physical_preference_raw": [],
        "archetypes": [],
        "item_count": 0,
        "confidence": 0.0,
    }
