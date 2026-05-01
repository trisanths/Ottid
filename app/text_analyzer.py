from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
from openai import AsyncOpenAI

from app.classification import CAREER_BUCKET, CATEGORY_TERMS, RELATIONSHIP_BUCKET, extract_terms
from app.config import Settings
from app.embeddings import embed_texts
from app.models import SocialItem


def _parse_response(resp, context: str) -> str:
    """Extract text from a Responses API result, raising clearly on empty output."""
    text = getattr(resp, "output_text", None) or ""
    if not text.strip():
        # Surface refusal or error details when available
        details = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) == "refusal":
                details.append(f"refusal: {getattr(item, 'refusal', '')}")
        reason = "; ".join(details) if details else "empty output_text (quota exceeded or content filtered?)"
        raise ValueError(f"{context}: {reason}")
    return text

logger = logging.getLogger(__name__)

_ENTITY_BATCH = 60
_ENTITY_SYSTEM = """Extract named entities from social media posts.
Return JSON array:
[{"name":"...","type":"artist|creator|place|activity|brand|community|work_field|relationship_value|media_title|topic",
  "salience":0.0-1.0,"evidence":["quote..."],"source_ids":["..."]}]
Focus on specific named entities (artists, shows, places, activities). Omit generic terms."""

_COMM_SYSTEM = """Analyze the author's writing style from their own posts/replies.
Return JSON with keys: humor_type (str), emotional_vocabulary_richness (0-1),
intellectual_depth (0-1), communication_style (str), assertiveness (0-1),
empathy_markers (list[str]), lexical_diversity (0-1)."""

_REL_SYSTEM = """Extract relationship intent signals from posts about dating, relationships, values.
Return JSON: relationship_intent (str), dealbreakers (list[str]),
green_flags (list[str]), family_intent (str), communication_expectations (list[str])."""

_LIFE_SYSTEM = """Infer life stage from career/location/travel content.
Return JSON: career_stage (str), family_intent (str), travel_style (str),
location_signals (list[str]), life_phase (str)."""

_OWN_SOURCE_TYPES = {"own_post", "own_reply", "own_comment", "submitted"}

_TYPE_TO_BUCKET = {
    "artist": "artists_music",
    "media_title": "artists_music",
    "activity": "interests",
    "place": "interests",
    "work_field": "career_goals",
    "relationship_value": "relationship_style",
    "community": "personality",
    "brand": "interests",
}


async def analyze_text(
    items: Sequence[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    """
    Full text analysis. Returns:
      entity_graph, interest_graph, communication_fingerprint,
      relationship_values, discovered_clusters, life_stage
    """
    texts = [(it.text or it.title or "") for it in items]

    embeddings_task = embed_texts(texts, settings)
    entities_task = _extract_entities_batched(list(items), settings)
    comm_task = _extract_communication_style(list(items), settings)
    rel_task = _extract_relationship_values(list(items), settings)
    life_task = _infer_life_stage(list(items), settings)

    results = await asyncio.gather(
        embeddings_task, entities_task, comm_task, rel_task, life_task,
        return_exceptions=True,
    )
    embeddings, entity_graph, comm_fingerprint, rel_values, life_stage = results

    if isinstance(embeddings, Exception):
        logger.warning("embed_texts failed: %s", embeddings)
        embeddings = [[0.0] * 10] * len(items)
    if isinstance(entity_graph, Exception):
        logger.warning("entity extraction failed: %s", entity_graph)
        entity_graph = []
    if isinstance(comm_fingerprint, Exception):
        logger.warning("comm style failed: %s", comm_fingerprint)
        comm_fingerprint = {}
    if isinstance(rel_values, Exception):
        logger.warning("relationship values failed: %s", rel_values)
        rel_values = {}
    if isinstance(life_stage, Exception):
        logger.warning("life stage failed: %s", life_stage)
        life_stage = {}

    discovered_clusters = _discover_topics(list(items), embeddings)
    interest_graph = _build_interest_graph(list(items), entity_graph)

    return {
        "entity_graph": entity_graph,
        "interest_graph": interest_graph,
        "communication_fingerprint": comm_fingerprint,
        "relationship_values": rel_values,
        "discovered_clusters": discovered_clusters,
        "life_stage": life_stage,
    }


_ENTITY_ITEM_CAP = 300  # beyond this, additional items add noise but burn TPM


async def _extract_entities_batched(
    items: list[SocialItem],
    settings: Settings,
) -> list[dict[str, Any]]:
    # Sample a representative spread across source types rather than just the first N
    sampled = _sample_items(items, _ENTITY_ITEM_CAP)
    client = AsyncOpenAI(api_key=settings.openai_api_key, max_retries=3)
    model = settings.openai_extraction_model
    all_entities: list[dict[str, Any]] = []
    batches = [sampled[i : i + _ENTITY_BATCH] for i in range(0, len(sampled), _ENTITY_BATCH)]
    logger.info("[text] Entity extraction: %d items → %d batches using %s",
                len(sampled), len(batches), model)

    async def process_batch(batch: list[SocialItem]) -> list[dict[str, Any]]:
        payload = [
            {"source_id": it.source_id, "platform": it.platform.value,
             "source_type": it.source_type, "text": (it.text or it.title or "")[:300]}
            for it in batch
        ]
        try:
            resp = await client.responses.create(
                model=model,
                instructions=_ENTITY_SYSTEM,
                input=json.dumps(payload),
            )
            return json.loads(_parse_response(resp, "entity_batch"))
        except Exception as exc:
            logger.warning("Entity batch failed: %s", exc)
            return []

    # Sequential — avoids flooding TPM limit with concurrent batches
    for batch in batches:
        result = await process_batch(batch)
        all_entities.extend(result)

    # If structured extraction returns nothing, fall back to local extraction so the
    # profile card always has concrete named entities to reference.
    if not all_entities:
        logger.info("[text] Entity extraction returned empty; using local fallback")
        all_entities = _local_entity_extract(items)

    return all_entities


def _sample_items(items: list[SocialItem], cap: int) -> list[SocialItem]:
    """Return up to cap items with a spread across source_types."""
    if len(items) <= cap:
        return items
    from collections import defaultdict
    by_type: defaultdict[str, list[SocialItem]] = defaultdict(list)
    for it in items:
        by_type[it.source_type].append(it)
    per_type = max(1, cap // len(by_type))
    result = []
    for bucket in by_type.values():
        result.extend(bucket[:per_type])
    return result[:cap]


def _local_entity_extract(items: list[SocialItem]) -> list[dict[str, Any]]:
    """
    Extract named entities directly from tweet text without any API call.
    Pulls hashtags, @mentions, quoted phrases, and TitleCase multi-word terms.
    Salience is based on frequency across items.
    """
    import re

    hashtag_counts: Counter[str] = Counter()
    mention_counts: Counter[str] = Counter()
    quoted_counts: Counter[str] = Counter()
    titlecase_counts: Counter[str] = Counter()
    entity_sources: defaultdict[str, list[str]] = defaultdict(list)

    for it in items:
        text = (it.text or it.title or "")
        sid = it.source_id

        for tag in re.findall(r"#([A-Za-z][A-Za-z0-9_]{2,})", text):
            key = tag.lower()
            hashtag_counts[key] += 1
            entity_sources[f"#{key}"].append(sid)

        for mention in re.findall(r"@([A-Za-z][A-Za-z0-9_]{2,})", text):
            key = mention.lower()
            mention_counts[key] += 1
            entity_sources[f"@{key}"].append(sid)

        for phrase in re.findall(r'"([^"]{3,40})"', text):
            key = phrase.strip().lower()
            if key:
                quoted_counts[key] += 1
                entity_sources[f'"{key}"'].append(sid)

        # TitleCase multi-word phrases (e.g. "Breaking Bad", "The 1975")
        for phrase in re.findall(r"\b(?:[A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)+)\b", text):
            if len(phrase) > 4:
                key = phrase.lower()
                titlecase_counts[key] += 1
                entity_sources[phrase].append(sid)

    total = len(items) or 1
    entities: list[dict[str, Any]] = []

    for tag, count in hashtag_counts.most_common(40):
        entities.append({
            "name": f"#{tag}", "type": "topic",
            "salience": round(min(0.95, count / total * 5), 3),
            "evidence": [], "source_ids": entity_sources[f"#{tag}"][:5],
            "platforms": ["x"], "evidence_count": count,
        })

    for mention, count in mention_counts.most_common(30):
        entities.append({
            "name": f"@{mention}", "type": "creator",
            "salience": round(min(0.95, count / total * 6), 3),
            "evidence": [], "source_ids": entity_sources[f"@{mention}"][:5],
            "platforms": ["x"], "evidence_count": count,
        })

    for phrase, count in titlecase_counts.most_common(30):
        entities.append({
            "name": phrase.title(), "type": "topic",
            "salience": round(min(0.95, count / total * 4), 3),
            "evidence": [], "source_ids": entity_sources[phrase.title()][:5],
            "platforms": ["x"], "evidence_count": count,
        })

    for phrase, count in quoted_counts.most_common(20):
        entities.append({
            "name": phrase.title(), "type": "media_title",
            "salience": round(min(0.95, count / total * 4), 3),
            "evidence": [], "source_ids": entity_sources[f'"{phrase}"'][:5],
            "platforms": ["x"], "evidence_count": count,
        })

    return sorted(entities, key=lambda e: e["salience"], reverse=True)


async def _extract_communication_style(
    items: list[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    own = [it for it in items if it.source_type in _OWN_SOURCE_TYPES]
    if not own:
        return {}
    payload = [
        {"source_id": it.source_id, "source_type": it.source_type,
         "text": (it.text or "")[:500]}
        for it in own[:100]
    ]
    try:
        resp = await client.responses.create(
            model=settings.openai_extraction_model,
            instructions=_COMM_SYSTEM,
            input=json.dumps(payload),
        )
        return json.loads(_parse_response(resp, "comm_style"))
    except Exception as exc:
        logger.warning("Communication style extraction failed: %s", exc)
        return {}


async def _extract_relationship_values(
    items: list[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    rel_items = [
        it for it in items
        if it.bucket == RELATIONSHIP_BUCKET or it.source_type in _OWN_SOURCE_TYPES
    ]
    if not rel_items:
        return {}
    payload = [
        {"source_type": it.source_type, "text": (it.text or "")[:400]}
        for it in rel_items[:60]
    ]
    try:
        resp = await client.responses.create(
            model=settings.openai_extraction_model,
            instructions=_REL_SYSTEM,
            input=json.dumps(payload),
        )
        return json.loads(_parse_response(resp, "relationship_values"))
    except Exception as exc:
        logger.warning("Relationship value extraction failed: %s", exc)
        return {}


async def _infer_life_stage(
    items: list[SocialItem],
    settings: Settings,
) -> dict[str, Any]:
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    career_items = [it for it in items if it.bucket == CAREER_BUCKET]
    own_items = [it for it in items if it.source_type in _OWN_SOURCE_TYPES]
    combined = (career_items + own_items)[:60]
    if not combined:
        return {}
    payload = [
        {"source_type": it.source_type, "text": (it.text or "")[:300]}
        for it in combined
    ]
    try:
        resp = await client.responses.create(
            model=settings.openai_extraction_model,
            instructions=_LIFE_SYSTEM,
            input=json.dumps(payload),
        )
        return json.loads(_parse_response(resp, "life_stage"))
    except Exception as exc:
        logger.warning("Life stage inference failed: %s", exc)
        return {}


def _discover_topics(
    items: list[SocialItem],
    embeddings: list[list[float]],
    n_components: int = 15,
) -> list[dict[str, Any]]:
    """UMAP + HDBSCAN on text embeddings → discovered topic clusters."""
    if len(embeddings) < 10:
        return []
    try:
        import umap
        import hdbscan as hdbscan_lib
    except ImportError:
        return []

    vecs = np.array(embeddings, dtype=np.float32)
    n_comp = min(n_components, vecs.shape[0] - 1, vecs.shape[1] - 1)
    if n_comp < 2:
        return []

    try:
        reduced = umap.UMAP(
            n_components=n_comp,
            metric="cosine",
            random_state=42,
            n_neighbors=min(15, len(embeddings) - 1),
        ).fit_transform(vecs)

        labels = hdbscan_lib.HDBSCAN(
            min_cluster_size=5,
            min_samples=2,
            metric="euclidean",
        ).fit_predict(reduced)
    except Exception as exc:
        logger.warning("UMAP/HDBSCAN failed: %s", exc)
        return []

    clusters: defaultdict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        if lbl >= 0:
            clusters[int(lbl)].append(idx)

    result = []
    for cluster_id, member_indices in sorted(clusters.items()):
        cluster_items = [items[i] for i in member_indices]
        all_terms: list[str] = []
        for it in cluster_items:
            all_terms.extend(extract_terms((it.text or it.title or "")[:300]))
        top = [t for t, _ in Counter(all_terms).most_common(8)]
        label = " / ".join(top[:3]) if top else f"cluster_{cluster_id}"
        result.append({
            "label": label,
            "size": len(member_indices),
            "source_ids": [items[i].source_id for i in member_indices[:10]],
            "top_terms": top,
        })

    return sorted(result, key=lambda c: c["size"], reverse=True)[:16]


def _build_interest_graph(
    items: list[SocialItem],
    entity_graph: list[dict[str, Any]],
) -> dict[str, Any]:
    """Map classification buckets to specific named entities from the entity graph."""
    entity_by_type: defaultdict[str, list[str]] = defaultdict(list)
    for e in entity_graph:
        entity_by_type[e.get("type", "topic")].append(e["name"])

    bucket_counts: defaultdict[str, int] = defaultdict(int)
    bucket_platforms: defaultdict[str, set] = defaultdict(set)
    for it in items:
        if it.bucket:
            bucket_counts[it.bucket] += 1
            bucket_platforms[it.bucket].add(it.platform.value)

    interest_graph: dict[str, Any] = {}
    for bucket, count in bucket_counts.items():
        relevant_types = [k for k, v in _TYPE_TO_BUCKET.items() if v == bucket]
        specifics: list[str] = []
        for etype in relevant_types:
            specifics.extend(entity_by_type[etype][:8])
        interest_graph[bucket] = {
            "specifics": list(dict.fromkeys(specifics))[:12],
            "evidence": count,
            "platforms": sorted(bucket_platforms[bucket]),
        }

    return interest_graph
