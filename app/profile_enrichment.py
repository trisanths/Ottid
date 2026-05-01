from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.http_utils import request_with_retries
from app.models import SocialItem


PROFILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "headline": {"type": "string"},
        "dating_read": {"type": "string"},
        "ideal_type": {"type": "string"},
        "appearance_read": {"type": "string"},
        "relationship_style": {"type": "string"},
        "personality_read": {"type": "string"},
        "interest_constellation": {"type": "array", "items": {"type": "string"}},
        "career_and_ambition": {"type": "string"},
        "artists_and_culture": {"type": "string"},
        "conversation_starters": {"type": "array", "items": {"type": "string"}},
        "date_ideas": {"type": "array", "items": {"type": "string"}},
        "compatibility_tags": {"type": "array", "items": {"type": "string"}},
        "match_dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "dimension": {"type": "string"},
                    "value": {"type": "string"},
                    "strength": {"type": "number"},
                    "evidence_terms": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["dimension", "value", "strength", "evidence_terms"],
            },
        },
        "unknowns": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": [
        "headline",
        "dating_read",
        "ideal_type",
        "appearance_read",
        "relationship_style",
        "personality_read",
        "interest_constellation",
        "career_and_ambition",
        "artists_and_culture",
        "conversation_starters",
        "date_ideas",
        "compatibility_tags",
        "match_dimensions",
        "unknowns",
        "confidence",
    ],
}


def enrich_profile(
    profile: dict[str, Any],
    items: Sequence[SocialItem],
    *,
    user_name: str | None = None,
    preferred_gender: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    enriched = deepcopy(profile)
    enriched["user_context"] = {
        "name": user_name,
        "preferred_gender": preferred_gender,
    }

    fallback = deterministic_profile_card(enriched)
    enriched["profile_blueprint"] = {
        "draft_profile_card": fallback,
        "match_blueprint": enriched.get("match_blueprint", {}),
        "signal_quality": enriched.get("signal_quality", {}),
    }
    api_key = (settings.openai_api_key or "").strip()
    if not api_key:
        enriched["profile_card"] = fallback
        enriched["enrichment"] = {
            "mode": "deterministic",
            "status": "complete",
            "model": None,
        }
        return enriched

    try:
        enriched["profile_card"] = _openai_profile_card(
            profile=enriched,
            draft_profile_card=fallback,
            items=items,
            settings=settings,
            api_key=api_key,
        )
        enriched["enrichment"] = {
            "mode": "openai_responses",
            "status": "complete",
            "model": settings.openai_profile_model,
        }
    except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        enriched["profile_card"] = fallback
        enriched["enrichment"] = {
            "mode": "deterministic_fallback",
            "status": "complete",
            "model": settings.openai_profile_model,
            "error": str(exc)[:240],
        }
    return enriched


def deterministic_profile_card(profile: dict[str, Any]) -> dict[str, Any]:
    name = profile.get("user_context", {}).get("name") or "This person"
    preferred_gender = profile.get("user_context", {}).get("preferred_gender")
    semantic = profile.get("semantic_intelligence", {})
    entities_by_type = _entities_by_type(semantic)
    semantic_topics = _semantic_topic_labels(semantic, 8)
    visual_cues = _visual_cues(semantic, "appearance_preference_cues", 8)

    interests = _merge_signals(
        semantic_topics,
        entities_by_type.get("activity", []),
        entities_by_type.get("place", []),
        entities_by_type.get("topic", []),
        _signals(profile, "interests", "top_terms", 8),
    )
    traits = _signals(profile, "personality", "traits", 5)
    personality = _signals(profile, "personality", "signals", 8)
    relationship = _merge_signals(
        _signals(profile, "relationship_style", "signals", 8),
        entities_by_type.get("relationship_value", []),
    )
    career = _merge_signals(
        _signals(profile, "career_goals", "signals", 6),
        entities_by_type.get("work_field", []),
    )
    arts = _merge_signals(
        _signals(profile, "artists_music", "signals", 6),
        entities_by_type.get("artist", []),
        entities_by_type.get("creator", []),
        entities_by_type.get("media_title", []),
    )
    appearance = _merge_signals(
        _signals(profile, "appearance_preferences", "descriptors", 8),
        visual_cues,
    )
    appearance_count = int(profile.get("appearance_preferences", {}).get("item_count") or 0)
    quality = profile.get("calibration_quality", {})
    signal_quality = profile.get("signal_quality", {})
    avg_confidence = float(quality.get("average_confidence") or 0)

    headline_terms = traits[:2] or personality[:2] or interests[:2]
    headline = (
        f"{name}: {', '.join(headline_terms)} energy"
        if headline_terms
        else f"{name}: early profile signal"
    )

    ideal_type = _ideal_type(preferred_gender, appearance, appearance_count)
    relationship_read = _relationship_read(relationship)
    interest_constellation = _interest_constellation(interests, arts, career)

    return {
        "headline": headline,
        "dating_read": _dating_read(name, interests, traits, relationship),
        "ideal_type": ideal_type,
        "appearance_read": _appearance_read(appearance, appearance_count),
        "relationship_style": relationship_read,
        "personality_read": _personality_read(traits, personality),
        "interest_constellation": interest_constellation,
        "career_and_ambition": _career_read(career),
        "artists_and_culture": _arts_read(arts),
        "conversation_starters": _conversation_starters(interests, arts, relationship),
        "date_ideas": _date_ideas(interests, arts),
        "compatibility_tags": _compatibility_tags(interests, traits, relationship, arts, career),
        "match_dimensions": _match_dimensions(
            interests=interests,
            traits=traits,
            relationship=relationship,
            career=career,
            arts=arts,
            appearance=appearance,
            appearance_count=appearance_count,
            signal_quality=signal_quality,
            avg_confidence=avg_confidence,
        ),
        "unknowns": _unknowns(profile),
        "confidence": round(max(0.0, min(avg_confidence or 0.45, 0.98)), 3),
    }


def _openai_profile_card(
    *,
    profile: dict[str, Any],
    draft_profile_card: dict[str, Any],
    items: Sequence[SocialItem],
    settings: Settings,
    api_key: str,
) -> dict[str, Any]:
    payload = {
        "model": settings.openai_profile_model,
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are Ottid's profile copy editor, not the classifier. Produce JSON only. "
                            "Rewrite the provided draft profile card into clearer matchmaking language while "
                            "preserving the same evidence, confidence, unknowns, and match dimensions. "
                            "Do not add new facts, preferences, traits, or compatibility tags that are not "
                            "supported by the deterministic signal map. Mark thin evidence as unknown. "
                            "Do not infer protected traits."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": json.dumps(
                            {
                                "profile_signals": _compact_profile(profile),
                                "draft_profile_card": draft_profile_card,
                                "grounding_rules": [
                                    "Preserve evidence-backed dimensions from match_blueprint.",
                                    "Use low-support dimensions as conversation prompts, not claims.",
                                    "Appearance can only be described as a soft preference.",
                                    "If a section has no evidence terms, say it is unknown.",
                                ],
                                "representative_items": _representative_items(items),
                            },
                            ensure_ascii=True,
                            separators=(",", ":"),
                        ),
                    }
                ],
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ottid_profile_card",
                "strict": True,
                "schema": PROFILE_SCHEMA,
            }
        },
        "max_output_tokens": 1800,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings.openai_profile_timeout_seconds, headers=headers) as client:
        response = request_with_retries(
            client,
            "POST",
            "https://api.openai.com/v1/responses",
            json=payload,
        )
        response.raise_for_status()
        text = _response_text(response.json())
    return json.loads(text)


def _response_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    chunks: list[str] = []
    for output in data.get("output", []):
        for content in output.get("content", []):
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    if chunks:
        return "".join(chunks)
    raise KeyError("OpenAI response did not include output text")


def _compact_profile(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_context": profile.get("user_context", {}),
        "item_count": profile.get("item_count"),
        "platform_counts": profile.get("platform_counts"),
        "bucket_counts": profile.get("bucket_counts"),
        "appearance_preferences": {
            "item_count": profile.get("appearance_preferences", {}).get("item_count"),
            "descriptors": _signals(profile, "appearance_preferences", "descriptors", 20),
            "average_confidence": profile.get("appearance_preferences", {}).get("average_confidence"),
        },
        "interests": {
            "top_terms": _signals(profile, "interests", "top_terms", 35),
            "categories": profile.get("interests", {}).get("categories", [])[:12],
        },
        "personality": {
            "signals": _signals(profile, "personality", "signals", 30),
            "traits": _signals(profile, "personality", "traits", 12),
        },
        "relationship_style": {
            "signals": _signals(profile, "relationship_style", "signals", 24),
        },
        "career_goals": {
            "signals": _signals(profile, "career_goals", "signals", 24),
        },
        "artists_music": {
            "signals": _signals(profile, "artists_music", "signals", 24),
        },
        "calibration_quality": profile.get("calibration_quality", {}),
        "signal_quality": profile.get("signal_quality", {}),
        "match_blueprint": profile.get("match_blueprint", {}),
        "semantic_intelligence": profile.get("semantic_intelligence", {}),
    }


def _representative_items(items: Sequence[SocialItem]) -> list[dict[str, Any]]:
    snapshots = []
    for item in items[:80]:
        snapshots.append(
            {
                "platform": item.platform.value,
                "source_type": item.source_type,
                "title": item.title,
                "text": (item.text or "")[:400],
                "author": item.author_username,
                "author_followers": item.author_followers,
                "media_kind": item.media_kind,
                "bucket": item.bucket,
                "url": item.url,
            }
        )
    return snapshots


def _signals(profile: dict[str, Any], section: str, key: str, limit: int) -> list[str]:
    values = profile.get(section, {}).get(key, [])
    if not isinstance(values, list):
        return []
    return [str(value) for value in values[:limit] if value]


def _merge_signals(*groups: Sequence[str]) -> list[str]:
    output = []
    seen = set()
    for group in groups:
        for value in group:
            cleaned = str(value).strip()
            key = cleaned.lower()
            if not cleaned or key in seen:
                continue
            seen.add(key)
            output.append(cleaned)
    return output


def _semantic_topic_labels(semantic: dict[str, Any], limit: int) -> list[str]:
    topics = semantic.get("semantic_topics", [])
    return [
        str(topic.get("label"))
        for topic in topics[:limit]
        if isinstance(topic, dict) and topic.get("label")
    ]


def _entities_by_type(semantic: dict[str, Any]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for entity in semantic.get("top_entities", []):
        if not isinstance(entity, dict):
            continue
        entity_type = str(entity.get("type") or "topic")
        name = str(entity.get("name") or "").strip()
        if not name:
            continue
        grouped.setdefault(entity_type, []).append(name)
    return grouped


def _visual_cues(semantic: dict[str, Any], key: str, limit: int) -> list[str]:
    values = semantic.get("visual_understanding", {}).get(key, [])
    if not isinstance(values, list):
        return []
    return [str(value) for value in values[:limit] if value]


def _human_list(values: Sequence[str], empty: str = "not enough signal yet") -> str:
    values = [value.replace("_", " ") for value in values if value]
    if not values:
        return empty
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def _dating_read(
    name: str,
    interests: Sequence[str],
    traits: Sequence[str],
    relationship: Sequence[str],
) -> str:
    trait_text = _human_list(traits[:3], "still-emerging personality signal")
    interest_text = _human_list(interests[:5], "a broad mix of interests")
    if relationship:
        return (
            f"{name} currently reads as {trait_text}, with recurring interest around "
            f"{interest_text}. Relationship signals point toward {_human_list(relationship[:4])}."
        )
    return (
        f"{name} currently reads as {trait_text}, with recurring interest around "
        f"{interest_text}. Dating-style evidence is still light, so future matches should learn through conversation."
    )


def _ideal_type(
    preferred_gender: str | None,
    appearance: Sequence[str],
    appearance_count: int,
) -> str:
    base = f"Preferred gender signal: {preferred_gender}." if preferred_gender else "Preferred gender signal not stated."
    if appearance:
        return f"{base} Visual attraction evidence leans toward {_human_list(appearance[:6])}."
    if appearance_count:
        return (
            f"{base} There are {appearance_count} high-signal visual attraction item(s), "
            "but not enough text/metadata to describe the look accurately yet."
        )
    return f"{base} No reliable appearance cluster yet, so Ottid should avoid over-weighting looks."


def _appearance_read(appearance: Sequence[str], appearance_count: int) -> str:
    if not appearance:
        if appearance_count:
            return (
                "Visual preference evidence exists, but descriptors are intentionally withheld until "
                "image-level analysis or stronger metadata can name the pattern."
            )
        return "Appearance calibration is intentionally conservative until enough high-signal visual likes are present."
    return f"High-signal visual saves/likes cluster around {_human_list(appearance[:7])}."


def _relationship_read(relationship: Sequence[str]) -> str:
    if not relationship:
        return "Relationship-style signal is still sparse; ask direct follow-ups before making strong assumptions."
    return f"Likely responds well to matches who show {_human_list(relationship[:6])}."


def _personality_read(traits: Sequence[str], personality: Sequence[str]) -> str:
    if traits:
        return f"Most visible personality traits: {_human_list(traits[:5])}."
    if personality:
        return f"Personality evidence clusters around {_human_list(personality[:6])}."
    return "Personality signal is still light; Reddit comments and text-heavy posts will improve this quickly."


def _interest_constellation(
    interests: Sequence[str],
    arts: Sequence[str],
    career: Sequence[str],
) -> list[str]:
    constellation = list(dict.fromkeys([*interests[:8], *arts[:4], *career[:3]]))
    return constellation or ["needs more connected social signal"]


def _career_read(career: Sequence[str]) -> str:
    if not career:
        return "Career and ambition signal is not strong yet."
    return f"Career/ambition clues include {_human_list(career[:6])}."


def _arts_read(arts: Sequence[str]) -> str:
    if not arts:
        return "Music, artists, and culture taste will need more evidence."
    return f"Cultural taste leans toward {_human_list(arts[:6])}."


def _conversation_starters(
    interests: Sequence[str],
    arts: Sequence[str],
    relationship: Sequence[str],
) -> list[str]:
    starters = []
    for term in list(interests[:3]) + list(arts[:2]):
        starters.append(f"Ask what first got them into {term.replace('_', ' ')}.")
    for term in relationship[:2]:
        starters.append(f"Ask what {term.replace('_', ' ')} looks like to them in a real relationship.")
    return starters[:6] or [
        "Ask about a recent post they saved and why it mattered.",
        "Ask what kind of date feels easiest to say yes to right now.",
    ]


def _date_ideas(interests: Sequence[str], arts: Sequence[str]) -> list[str]:
    terms = {term.lower() for term in [*interests, *arts]}
    ideas = []
    if terms & {"coffee", "restaurants", "food", "cooking"}:
        ideas.append("A relaxed cafe or tiny-restaurant crawl with room to talk.")
    if terms & {"jazz", "music", "concert", "vinyl", "artist", "film", "movie"}:
        ideas.append("A record-shop, gallery, film, or small live-show date.")
    if terms & {"fitness", "running", "hiking", "plants", "travel", "sports"}:
        ideas.append("A walkable daytime date with a stop somewhere memorable.")
    if terms & {"books", "history", "science", "gaming"}:
        ideas.append("A curious-person date: bookstore, museum, arcade, or lecture-adjacent event.")
    return ideas[:4] or [
        "A low-pressure drink or coffee date with one specific shared-interest hook.",
        "A playful activity date that gives the conversation natural momentum.",
    ]


def _compatibility_tags(
    interests: Sequence[str],
    traits: Sequence[str],
    relationship: Sequence[str],
    arts: Sequence[str],
    career: Sequence[str],
) -> list[str]:
    values = list(dict.fromkeys([*traits[:4], *relationship[:4], *interests[:6], *arts[:3], *career[:3]]))
    return [value.replace("_", " ") for value in values] or ["early calibration"]


def _match_dimensions(
    *,
    interests: Sequence[str],
    traits: Sequence[str],
    relationship: Sequence[str],
    career: Sequence[str],
    arts: Sequence[str],
    appearance: Sequence[str],
    appearance_count: int,
    signal_quality: dict[str, Any],
    avg_confidence: float,
) -> list[dict[str, Any]]:
    appearance_terms = list(appearance[:7])
    if not appearance_terms and appearance_count:
        appearance_terms = ["unlabeled visual preference"]
    dimensions = [
        ("personality", "personality", _human_list(traits[:4]), traits[:6]),
        ("interests", "interests", _human_list(interests[:6]), interests[:8]),
        ("relationship_style", "relationship_style", _human_list(relationship[:5]), relationship[:7]),
        ("career_goals", "career_ambition", _human_list(career[:5]), career[:7]),
        ("artists_music", "culture_taste", _human_list(arts[:5]), arts[:7]),
        (
            "appearance_preferences",
            "appearance_preference",
            _human_list(appearance[:5], "visual attraction signal present; descriptors pending"),
            appearance_terms,
        ),
    ]
    fallback_strength = round(max(0.25, min(avg_confidence or 0.45, 0.95)), 3)
    output = []
    for section, dimension, value, terms in dimensions:
        section_strength = signal_quality.get(section, {}).get("strength", fallback_strength)
        output.append(
            {
                "dimension": dimension,
                "value": value,
                "strength": round(float(section_strength), 3) if terms else 0.25,
                "evidence_terms": list(terms),
            }
        )
    return output


def _unknowns(profile: dict[str, Any]) -> list[str]:
    notes = profile.get("calibration_quality", {}).get("notes", [])
    unknowns = []
    if "low_item_count" in notes:
        unknowns.append("More connected social items would improve confidence.")
    if "single_platform_profile" in notes:
        unknowns.append("Only one platform is strongly represented.")
    if "no_appearance_signals" in notes:
        unknowns.append("Appearance preferences are not reliable yet.")
    if "no_interest_or_personality_signals" in notes:
        unknowns.append("Interest and personality signals are not reliable yet.")
    return unknowns or ["No major calibration gaps detected from current signal counts."]
