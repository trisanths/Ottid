from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import blake2b, sha256
import json
import math
import re
from typing import Any

import httpx
from sqlmodel import Session, select

from app.classification import (
    CAREER_BUCKET,
    CATEGORY_TERMS,
    INTEREST_BUCKET,
    MUSIC_ARTS_BUCKET,
    RELATIONSHIP_BUCKET,
    extract_terms,
    source_signal_weight,
)
from app.config import Settings, get_settings
from app.http_utils import request_with_retries
from app.models import SocialItem, SocialItemAnalysis


LOCAL_EMBEDDING_MODEL = "local-hash-embedding-v1"
OPENAI_EMBEDDING_ENDPOINT = "https://api.openai.com/v1/embeddings"
OPENAI_RESPONSES_ENDPOINT = "https://api.openai.com/v1/responses"
SEMANTIC_TOPIC_THRESHOLD = 0.32
CLUSTER_SIMILARITY_THRESHOLD = 0.72
MAX_ENTITY_TEXTS = 80


SEMANTIC_TOPIC_ANCHORS = {
    "coffee_cafe_culture": (
        "coffee espresso latte matcha cafe cafes coffee shops pour over tea bakery "
        "brunch cozy study spot"
    ),
    "food_restaurants": (
        "restaurants food cooking dinner recipes chef tasting menu sushi tacos pasta "
        "brunch date night"
    ),
    "music_live_events": (
        "music artist album songs playlist concert festival jazz rap indie vinyl DJ "
        "live show"
    ),
    "film_tv_storytelling": (
        "film movies cinema tv series actors directors screenwriting anime storytelling"
    ),
    "fashion_style_design": (
        "fashion outfit style streetwear sneakers beauty design interiors aesthetics"
    ),
    "fitness_outdoors": (
        "fitness gym running hiking yoga pilates climbing sports outdoors nature trail"
    ),
    "travel_places": (
        "travel flights hotels beach city neighborhoods museums road trip vacation "
        "hidden gems"
    ),
    "books_learning": (
        "books reading history science philosophy essays learning research libraries "
        "podcasts"
    ),
    "gaming_internet_culture": (
        "gaming video games twitch streaming esports memes internet culture discord"
    ),
    "career_startups": (
        "career startup founder product design engineering finance law medicine work "
        "ambition business"
    ),
    "relationships_values": (
        "dating relationships communication trust boundaries commitment family romance "
        "emotional availability"
    ),
    "humor_personality": (
        "humor comedy memes jokes playful sarcasm witty relatable funny personality"
    ),
    "art_creativity": (
        "art painting photography museums galleries creative writing design sculpture"
    ),
    "home_lifestyle": (
        "home decor plants cooking hosting pets organization apartment garden lifestyle"
    ),
}

TOPIC_LABELS = {
    "coffee_cafe_culture": "coffee and cafe culture",
    "food_restaurants": "food and restaurants",
    "music_live_events": "music and live events",
    "film_tv_storytelling": "film, TV, and storytelling",
    "fashion_style_design": "fashion, style, and design",
    "fitness_outdoors": "fitness and outdoors",
    "travel_places": "travel and places",
    "books_learning": "books and learning",
    "gaming_internet_culture": "gaming and internet culture",
    "career_startups": "career and startups",
    "relationships_values": "relationship values",
    "humor_personality": "humor and personality",
    "art_creativity": "art and creativity",
    "home_lifestyle": "home and lifestyle",
}


ENTITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [
                            "artist",
                            "creator",
                            "place",
                            "activity",
                            "brand",
                            "community",
                            "work_field",
                            "relationship_value",
                            "media_title",
                            "topic",
                        ],
                    },
                    "salience": {"type": "number"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "type", "salience", "evidence", "source_ids"],
            },
        }
    },
    "required": ["entities"],
}


VISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "images": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "source_id": {"type": "string"},
                    "visual_summary": {"type": "string"},
                    "is_person_focused": {"type": "boolean"},
                    "is_meme_or_text_post": {"type": "boolean"},
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "style_cues": {"type": "array", "items": {"type": "string"}},
                    "appearance_cues": {"type": "array", "items": {"type": "string"}},
                    "text_on_image": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number"},
                },
                "required": [
                    "source_id",
                    "visual_summary",
                    "is_person_focused",
                    "is_meme_or_text_post",
                    "objects",
                    "style_cues",
                    "appearance_cues",
                    "text_on_image",
                    "confidence",
                ],
            },
        }
    },
    "required": ["images"],
}


@dataclass(frozen=True)
class ItemDocument:
    item: SocialItem
    identity: str
    text: str
    terms: tuple[str, ...]
    weight: float
    fingerprint: str


def build_social_intelligence(
    items: Sequence[SocialItem],
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    documents = [document_for_item(item) for item in items if document_text(item)]
    if not documents:
        return empty_intelligence(settings)

    anchor_keys = list(SEMANTIC_TOPIC_ANCHORS)
    anchor_texts = [SEMANTIC_TOPIC_ANCHORS[key] for key in anchor_keys]
    embeddings, embedding_mode, embedding_model = embed_texts(
        [*anchor_texts, *(doc.text for doc in documents)],
        settings=settings,
    )
    anchor_embeddings = embeddings[: len(anchor_keys)]
    item_embeddings = embeddings[len(anchor_keys) :]

    item_analysis = []
    topic_scores: dict[str, float] = defaultdict(float)
    topic_sources: dict[str, set[str]] = defaultdict(set)
    topic_examples: dict[str, list[str]] = defaultdict(list)

    for doc, embedding in zip(documents, item_embeddings, strict=True):
        topics = merge_topics(
            topics_for_embedding(
                embedding=embedding,
                anchor_keys=anchor_keys,
                anchor_embeddings=anchor_embeddings,
                weight=doc.weight,
            ),
            lexical_topics_for_document(doc),
        )
        for topic in topics:
            topic_scores[topic["key"]] += topic["score"]
            topic_sources[topic["key"]].add(doc.identity)
            if len(topic_examples[topic["key"]]) < 4:
                topic_examples[topic["key"]].append(doc.text[:180])
        item_analysis.append(
            {
                "identity": doc.identity,
                "social_item_id": doc.item.id,
                "source_id": doc.item.source_id,
                "platform": doc.item.platform.value,
                "source_type": doc.item.source_type,
                "fingerprint": doc.fingerprint,
                "embedding": round_vector(embedding),
                "topics": topics,
            }
        )

    entities, entity_mode = extract_entities(documents, settings=settings)
    vision, vision_mode = analyze_visuals(documents, settings=settings)
    clusters = cluster_documents(documents, item_embeddings)

    return {
        "version": "intelligence.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "modes": {
            "embeddings": embedding_mode,
            "embedding_model": embedding_model,
            "entities": entity_mode,
            "vision": vision_mode,
        },
        "semantic_topics": ranked_topics(topic_scores, topic_sources, topic_examples),
        "entity_graph": entities,
        "visual_understanding": vision,
        "semantic_clusters": clusters,
        "item_analysis": item_analysis,
    }


def empty_intelligence(settings: Settings) -> dict[str, Any]:
    return {
        "version": "intelligence.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "modes": {
            "embeddings": "none",
            "embedding_model": settings.openai_embedding_model,
            "entities": "none",
            "vision": "none",
        },
        "semantic_topics": [],
        "entity_graph": {"entities": []},
        "visual_understanding": {"images": [], "appearance_preference_cues": [], "style_cues": []},
        "semantic_clusters": [],
        "item_analysis": [],
    }


def persist_social_item_analysis(
    session: Session,
    items: Sequence[SocialItem],
    intelligence: dict[str, Any],
) -> None:
    by_identity = {item_identity(item): item for item in items}
    model = intelligence.get("modes", {}).get("embedding_model")
    for analysis in intelligence.get("item_analysis", []):
        item = by_identity.get(analysis["identity"])
        if item is None or item.id is None:
            continue
        existing = session.exec(
            select(SocialItemAnalysis).where(SocialItemAnalysis.social_item_id == item.id)
        ).first()
        target = existing or SocialItemAnalysis(
            social_item_id=item.id,
            user_id=item.user_id,
            platform=item.platform,
            source_type=item.source_type,
            source_id=item.source_id,
            text_fingerprint=analysis["fingerprint"],
        )
        target.text_fingerprint = analysis["fingerprint"]
        target.embedding_model = model
        target.embedding_json = json.dumps(analysis.get("embedding", []), ensure_ascii=True, separators=(",", ":"))
        target.semantic_topics_json = json.dumps(analysis.get("topics", []), ensure_ascii=True, separators=(",", ":"))
        target.entities_json = json.dumps(
            entities_for_source(intelligence.get("entity_graph", {}), item.source_id),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        target.image_analysis_json = json.dumps(
            image_analysis_for_source(intelligence.get("visual_understanding", {}), item.source_id),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        target.updated_at = datetime.now(timezone.utc)
        session.add(target)


def compact_intelligence_for_profile(intelligence: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": intelligence.get("version"),
        "modes": intelligence.get("modes", {}),
        "semantic_topics": intelligence.get("semantic_topics", [])[:16],
        "top_entities": intelligence.get("entity_graph", {}).get("entities", [])[:30],
        "visual_understanding": {
            "images_analyzed": len(intelligence.get("visual_understanding", {}).get("images", [])),
            "appearance_preference_cues": intelligence.get("visual_understanding", {}).get(
                "appearance_preference_cues", []
            )[:18],
            "style_cues": intelligence.get("visual_understanding", {}).get("style_cues", [])[:18],
            "objects": intelligence.get("visual_understanding", {}).get("objects", [])[:18],
        },
        "semantic_clusters": intelligence.get("semantic_clusters", [])[:12],
    }


def document_for_item(item: SocialItem) -> ItemDocument:
    text = document_text(item)
    terms = tuple(extract_terms(text))
    return ItemDocument(
        item=item,
        identity=item_identity(item),
        text=text,
        terms=terms,
        weight=source_signal_weight(item.source_type),
        fingerprint=sha256(text.encode("utf-8")).hexdigest()[:16],
    )


def document_text(item: SocialItem) -> str:
    raw_parts = [item.title, item.text, item.author_username]
    raw_terms = raw_context_terms(item)
    text = " ".join(part for part in [*raw_parts, raw_terms] if part)
    return re.sub(r"\s+", " ", text).strip()


def raw_context_terms(item: SocialItem) -> str:
    try:
        raw = json.loads(item.raw_json or "{}")
    except json.JSONDecodeError:
        return ""
    values = []
    for key in ("subreddit", "domain", "link_flair_text", "board", "alt_text"):
        value = raw.get(key)
        if isinstance(value, str):
            values.append(value)
    return " ".join(values)


def item_identity(item: SocialItem) -> str:
    return f"{item.platform.value}:{item.source_type}:{item.source_id}"


def embed_texts(
    texts: Sequence[str],
    *,
    settings: Settings,
) -> tuple[list[list[float]], str, str]:
    api_key = (settings.openai_api_key or "").strip()
    if api_key:
        try:
            return (
                openai_embeddings(texts, settings=settings, api_key=api_key),
                "openai_embeddings",
                settings.openai_embedding_model,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
    dimensions = max(64, min(settings.openai_embedding_dimensions, 512))
    return (
        [local_hash_embedding(text, dimensions=dimensions) for text in texts],
        "local_hash_fallback",
        LOCAL_EMBEDDING_MODEL,
    )


def openai_embeddings(
    texts: Sequence[str],
    *,
    settings: Settings,
    api_key: str,
) -> list[list[float]]:
    payload: dict[str, Any] = {
        "model": settings.openai_embedding_model,
        "input": list(texts),
        "encoding_format": "float",
    }
    if settings.openai_embedding_dimensions:
        payload["dimensions"] = settings.openai_embedding_dimensions

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings.openai_profile_timeout_seconds, headers=headers) as client:
        response = request_with_retries(client, "POST", OPENAI_EMBEDDING_ENDPOINT, json=payload)
        response.raise_for_status()
        data = response.json()["data"]

    data = sorted(data, key=lambda item: item["index"])
    return [normalize_vector([float(value) for value in item["embedding"]]) for item in data]


def local_hash_embedding(text: str, *, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    tokens = extract_terms(text)
    grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    for gram in grams:
        digest = blake2b(gram.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        weight = 1.4 if "_" in gram else 1.0
        vector[bucket] += sign * weight
    return normalize_vector(vector)


def normalize_vector(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def topics_for_embedding(
    *,
    embedding: Sequence[float],
    anchor_keys: Sequence[str],
    anchor_embeddings: Sequence[Sequence[float]],
    weight: float,
) -> list[dict[str, Any]]:
    scored = []
    for key, anchor in zip(anchor_keys, anchor_embeddings, strict=True):
        similarity = cosine(embedding, anchor)
        if similarity >= SEMANTIC_TOPIC_THRESHOLD:
            scored.append(
                {
                    "key": key,
                    "label": TOPIC_LABELS[key],
                    "similarity": round(similarity, 3),
                    "score": round(similarity * weight, 3),
                }
            )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:3]


def lexical_topics_for_document(doc: ItemDocument) -> list[dict[str, Any]]:
    doc_terms = set(doc.terms)
    scored = []
    for key, anchor_text in SEMANTIC_TOPIC_ANCHORS.items():
        anchor_terms = set(extract_terms(anchor_text))
        overlap = doc_terms & anchor_terms
        if not overlap:
            continue
        score = min(0.95, (len(overlap) / max(3.0, math.sqrt(len(anchor_terms)))) * doc.weight)
        scored.append(
            {
                "key": key,
                "label": TOPIC_LABELS[key],
                "similarity": round(score, 3),
                "score": round(score, 3),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:3]


def merge_topics(*topic_groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for group in topic_groups:
        for topic in group:
            existing = by_key.get(topic["key"])
            if existing is None or topic["score"] > existing["score"]:
                by_key[topic["key"]] = dict(topic)
    merged = list(by_key.values())
    merged.sort(key=lambda item: item["score"], reverse=True)
    return merged[:3]


def ranked_topics(
    topic_scores: dict[str, float],
    topic_sources: dict[str, set[str]],
    topic_examples: dict[str, list[str]],
) -> list[dict[str, Any]]:
    output = []
    for key, score in topic_scores.items():
        support = len(topic_sources[key])
        output.append(
            {
                "key": key,
                "label": TOPIC_LABELS[key],
                "score": round(score, 3),
                "support": support,
                "source_ids": sorted(topic_sources[key])[:12],
                "examples": topic_examples[key],
            }
        )
    output.sort(key=lambda item: (item["score"], item["support"]), reverse=True)
    return output


def extract_entities(
    documents: Sequence[ItemDocument],
    *,
    settings: Settings,
) -> tuple[dict[str, Any], str]:
    api_key = (settings.openai_api_key or "").strip()
    if api_key:
        try:
            return openai_entities(documents, settings=settings, api_key=api_key), "openai_structured_entities"
        except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return local_entities(documents), "local_phrase_entities"


def openai_entities(
    documents: Sequence[ItemDocument],
    *,
    settings: Settings,
    api_key: str,
) -> dict[str, Any]:
    samples = [
        {
            "source_id": doc.item.source_id,
            "platform": doc.item.platform.value,
            "source_type": doc.item.source_type,
            "text": doc.text[:700],
        }
        for doc in documents[:MAX_ENTITY_TEXTS]
    ]
    payload = {
        "model": settings.openai_profile_model,
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Extract concrete entities and matchmaking-relevant concepts from social data. "
                            "Return only supported entities: artists, creators, places, activities, brands, "
                            "communities, work fields, relationship values, media titles, and topics. "
                            "Do not infer protected traits or private facts."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": json.dumps({"items": samples}, ensure_ascii=True, separators=(",", ":")),
                    }
                ],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ottid_entity_graph",
                "strict": True,
                "schema": ENTITY_SCHEMA,
            }
        },
        "max_output_tokens": 2200,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings.openai_profile_timeout_seconds, headers=headers) as client:
        response = request_with_retries(client, "POST", OPENAI_RESPONSES_ENDPOINT, json=payload)
        response.raise_for_status()
        return json.loads(response_text(response.json()))


def local_entities(documents: Sequence[ItemDocument]) -> dict[str, Any]:
    entity_map: dict[tuple[str, str], dict[str, Any]] = {}
    for doc in documents:
        for name, entity_type in candidate_entities(doc):
            key = (name.lower(), entity_type)
            target = entity_map.setdefault(
                key,
                {
                    "name": name,
                    "type": entity_type,
                    "salience": 0.0,
                    "evidence": [],
                    "source_ids": [],
                },
            )
            target["salience"] += doc.weight
            if len(target["evidence"]) < 4:
                target["evidence"].append(doc.text[:160])
            if doc.item.source_id not in target["source_ids"]:
                target["source_ids"].append(doc.item.source_id)

    entities = list(entity_map.values())
    for entity in entities:
        entity["salience"] = round(entity["salience"], 3)
    entities.sort(key=lambda item: (item["salience"], len(item["source_ids"])), reverse=True)
    return {"entities": entities[:60]}


def candidate_entities(doc: ItemDocument) -> list[tuple[str, str]]:
    text = doc.text
    output: list[tuple[str, str]] = []

    for tag in re.findall(r"#([A-Za-z][A-Za-z0-9_]{2,})", text):
        output.append((tag.replace("_", " "), "topic"))
    for subreddit in re.findall(r"(?:^|\s)r/([A-Za-z][A-Za-z0-9_]{2,})", text):
        output.append((f"r/{subreddit}", "community"))
    for phrase in re.findall(r"\b[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,3}\b", text):
        cleaned = phrase.strip()
        if len(cleaned) >= 3 and cleaned.lower() not in {"reddit", "pinterest"}:
            output.append((cleaned, infer_entity_type(cleaned.lower())))

    for term in doc.terms:
        entity_type = infer_entity_type(term)
        if entity_type != "topic":
            output.append((term.replace("_", " "), entity_type))

    return dedupe_pairs(output)


def infer_entity_type(value: str) -> str:
    term_set = {value.lower()}
    if term_set & CATEGORY_TERMS[MUSIC_ARTS_BUCKET]:
        return "artist" if value in {"artist", "singer", "producer", "band", "dj"} else "media_title"
    if term_set & CATEGORY_TERMS[CAREER_BUCKET]:
        return "work_field"
    if term_set & CATEGORY_TERMS[RELATIONSHIP_BUCKET]:
        return "relationship_value"
    if term_set & CATEGORY_TERMS[INTEREST_BUCKET]:
        return "activity"
    if value.startswith("r/"):
        return "community"
    return "topic"


def analyze_visuals(
    documents: Sequence[ItemDocument],
    *,
    settings: Settings,
) -> tuple[dict[str, Any], str]:
    api_key = (settings.openai_api_key or "").strip()
    image_inputs = image_inputs_for_documents(documents, limit=settings.vision_max_images_per_calibration)
    if not image_inputs:
        return {"images": [], "appearance_preference_cues": [], "style_cues": [], "objects": []}, "no_images"
    if api_key:
        try:
            return openai_vision(image_inputs, settings=settings, api_key=api_key), "openai_vision"
        except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return {
        "images": [
            {
                "source_id": image["source_id"],
                "image_url": image["image_url"],
                "visual_summary": "image available; vision analysis requires OPENAI_API_KEY",
                "is_person_focused": False,
                "is_meme_or_text_post": False,
                "objects": [],
                "style_cues": [],
                "appearance_cues": [],
                "text_on_image": [],
                "confidence": 0.0,
            }
            for image in image_inputs
        ],
        "appearance_preference_cues": [],
        "style_cues": [],
        "objects": [],
    }, "image_urls_only"


def image_inputs_for_documents(
    documents: Sequence[ItemDocument],
    *,
    limit: int,
) -> list[dict[str, str]]:
    images = []
    seen = set()
    for doc in documents:
        for url in image_urls_for_item(doc.item):
            if url in seen:
                continue
            seen.add(url)
            images.append(
                {
                    "source_id": doc.item.source_id,
                    "identity": doc.identity,
                    "platform": doc.item.platform.value,
                    "source_type": doc.item.source_type,
                    "image_url": url,
                }
            )
            if len(images) >= limit:
                return images
    return images


def openai_vision(
    image_inputs: Sequence[dict[str, str]],
    *,
    settings: Settings,
    api_key: str,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                "Analyze these social-media images for matching signals. Do not identify people. "
                "Do not infer protected traits such as race, religion, health, sexuality, or age. "
                "Only describe visible style, objects, setting, text, and whether the image appears "
                "person-focused or meme/text-focused."
            ),
        }
    ]
    for image in image_inputs:
        content.append(
            {
                "type": "input_text",
                "text": (
                    f"source_id={image['source_id']} platform={image['platform']} "
                    f"source_type={image['source_type']}"
                ),
            }
        )
        content.append({"type": "input_image", "image_url": image["image_url"], "detail": "low"})

    payload = {
        "model": settings.openai_vision_model,
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ottid_vision_signals",
                "strict": True,
                "schema": VISION_SCHEMA,
            }
        },
        "max_output_tokens": 2600,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings.openai_vision_timeout_seconds, headers=headers) as client:
        response = request_with_retries(client, "POST", OPENAI_RESPONSES_ENDPOINT, json=payload)
        response.raise_for_status()
        vision = json.loads(response_text(response.json()))

    return summarize_vision(vision)


def summarize_vision(vision: dict[str, Any]) -> dict[str, Any]:
    appearance = Counter()
    style = Counter()
    objects = Counter()
    for image in vision.get("images", []):
        if image.get("is_person_focused") and not image.get("is_meme_or_text_post"):
            appearance.update(image.get("appearance_cues", []))
        style.update(image.get("style_cues", []))
        objects.update(image.get("objects", []))
    vision["appearance_preference_cues"] = [term for term, _ in appearance.most_common(18)]
    vision["style_cues"] = [term for term, _ in style.most_common(18)]
    vision["objects"] = [term for term, _ in objects.most_common(18)]
    return vision


def image_urls_for_item(item: SocialItem) -> list[str]:
    urls = []
    if item.url and looks_like_image_url(item.url):
        urls.append(item.url)
    try:
        raw = json.loads(item.raw_json or "{}")
    except json.JSONDecodeError:
        return urls
    for value in walk_json_strings(raw):
        if looks_like_image_url(value):
            urls.append(value)
    return list(dict.fromkeys(urls))[:4]


def walk_json_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from walk_json_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_json_strings(child)


def looks_like_image_url(value: str) -> bool:
    lowered = value.lower().split("?")[0]
    return lowered.startswith(("http://", "https://")) and lowered.endswith(
        (".jpg", ".jpeg", ".png", ".webp", ".gif")
    )


def cluster_documents(
    documents: Sequence[ItemDocument],
    embeddings: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for doc, embedding in zip(documents, embeddings, strict=True):
        best_index = -1
        best_similarity = 0.0
        for index, cluster in enumerate(clusters):
            similarity = cosine(embedding, cluster["centroid"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index
        if best_index >= 0 and best_similarity >= CLUSTER_SIMILARITY_THRESHOLD:
            cluster = clusters[best_index]
            cluster["documents"].append(doc)
            cluster["vectors"].append(list(embedding))
            cluster["centroid"] = normalize_vector([
                sum(vector[i] for vector in cluster["vectors"]) / len(cluster["vectors"])
                for i in range(len(embedding))
            ])
        else:
            clusters.append({"documents": [doc], "vectors": [list(embedding)], "centroid": list(embedding)})

    output = []
    for cluster in clusters:
        docs = cluster["documents"]
        terms = Counter()
        for doc in docs:
            terms.update(doc.terms)
        output.append(
            {
                "size": len(docs),
                "source_ids": [doc.item.source_id for doc in docs[:12]],
                "top_terms": [term for term, _ in terms.most_common(10)],
                "examples": [doc.text[:180] for doc in docs[:4]],
            }
        )
    output.sort(key=lambda item: item["size"], reverse=True)
    return output[:16]


def response_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text
    chunks = []
    for output in data.get("output", []):
        for content in output.get("content", []):
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    if chunks:
        return "".join(chunks)
    raise KeyError("OpenAI response did not include output text")


def entities_for_source(entity_graph: dict[str, Any], source_id: str) -> list[dict[str, Any]]:
    return [
        entity
        for entity in entity_graph.get("entities", [])
        if source_id in entity.get("source_ids", [])
    ]


def image_analysis_for_source(visual_understanding: dict[str, Any], source_id: str) -> dict[str, Any]:
    for image in visual_understanding.get("images", []):
        if image.get("source_id") == source_id:
            return image
    return {}


def round_vector(vector: Sequence[float]) -> list[float]:
    return [round(value, 6) for value in vector]


def dedupe_pairs(values: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    seen = set()
    output = []
    for name, entity_type in values:
        cleaned = re.sub(r"\s+", " ", name).strip()
        if len(cleaned) < 3:
            continue
        key = (cleaned.lower(), entity_type)
        if key in seen:
            continue
        seen.add(key)
        output.append((cleaned, entity_type))
    return output
