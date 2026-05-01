from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Sequence

from openai import AsyncOpenAI

from collections import defaultdict

from app.classification import PREFERRED_APPEARANCE_BUCKET
from app.config import Settings
from app.models import SocialItem

logger = logging.getLogger(__name__)

_MIN_PER_BUCKET = 10
_MAX_REPRESENTATIVE = 100

_PROFILE_SCHEMA = {
    "type": "object",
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
                "properties": {
                    "dimension": {"type": "string"},
                    "value": {"type": "string"},
                    "strength": {"type": "number"},
                    "evidence_terms": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["dimension", "value", "strength", "evidence_terms"],
                "additionalProperties": False,
            },
        },
        "unknowns": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": [
        "headline", "dating_read", "ideal_type", "appearance_read",
        "relationship_style", "personality_read", "interest_constellation",
        "career_and_ambition", "artists_and_culture", "conversation_starters",
        "date_ideas", "compatibility_tags", "match_dimensions", "unknowns", "confidence",
    ],
    "additionalProperties": False,
}

_SYNTHESIS_SYSTEM = """You write dating profile cards from someone's liked tweets and social media activity.

RULE 1 — SPECIFICITY. Every claim must name something concrete from the data.
BAD: "passionate about music and culture"
GOOD: "saves every Phoebe Bridgers drop, frequents @pitchfork for new finds"

BAD: "enjoys technology and innovation"
GOOD: "deep in the TypeScript/React world — liked 40+ threads about #webdev and #NextJS"

BAD: "loves exploring new places"
GOOD: "liked 12 tweets about Tokyo street food and three threads on solo travel in Southeast Asia"

RULE 2 — USE EXACT NAMES. If you see a hashtag, account, show, album, or place — name it.
Look at the representative_items for the actual tweet texts. Those are the specifics.

RULE 3 — LIKED TWEETS = THEIR TASTE. This person liked these tweets, which reveals their interests,
sense of humour, aesthetic, and values. Treat each liked tweet as a vote for that topic.

RULE 4 — NO GENERIC FILLER. Remove any phrase that could apply to any random person.
"loves to laugh", "enjoys good food", "passionate about learning" — these are all banned.

Write in warm, matchmaker voice. Second person ("Sam is..." or "They light up when...").
Use the entity_graph names (hashtags, @handles, TitleCase terms) directly in the copy."""


async def synthesize(
    items: Sequence[SocialItem],
    fused: dict[str, Any],
    user_name: str,
    preferred_gender: str | None,
    settings: Settings,
) -> dict[str, Any]:
    """
    Build synthesis.v3 profile from fused signals + raw items.
    Calls the configured profile model for the profile_card.
    """
    representative = _select_representative_items(list(items))
    profile_card = await _generate_profile_card(
        representative=representative,
        fused=fused,
        user_name=user_name,
        preferred_gender=preferred_gender,
        settings=settings,
    )

    return {
        "version": "synthesis.v3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(items),
        "appearance_preferences": fused.get("appearance", {}),
        "interest_graph": fused.get("interest_graph", {}),
        "personality": {
            "communication_fingerprint": fused.get("communication_fingerprint", {}),
            "discovered_clusters": fused.get("discovered_clusters", []),
        },
        "relationship_style": fused.get("relationship_values", {}),
        "life_stage": fused.get("life_stage", {}),
        "entity_graph": fused.get("entity_graph", []),
        "contradictions": fused.get("contradictions", []),
        "profile_card": profile_card,
    }


def _select_representative_items(
    items: list[SocialItem],
    max_items: int = _MAX_REPRESENTATIVE,
) -> list[SocialItem]:
    """
    Select up to max_items ensuring >= min_per_bucket for each bucket,
    then fill remaining with appearance items prioritised.
    """
    by_bucket: defaultdict[str, list[SocialItem]] = defaultdict(list)
    for it in items:
        by_bucket[it.bucket or "interests"].append(it)

    selected: list[SocialItem] = []
    remaining = max_items

    for bucket_items in by_bucket.values():
        take = min(_MIN_PER_BUCKET, len(bucket_items), remaining)
        selected.extend(bucket_items[:take])
        remaining -= take
        if remaining <= 0:
            break

    if remaining > 0:
        already = {id(it) for it in selected}
        extras = [it for it in items if id(it) not in already]
        appearance_first = sorted(
            extras,
            key=lambda it: it.bucket == PREFERRED_APPEARANCE_BUCKET,
            reverse=True,
        )
        selected.extend(appearance_first[:remaining])

    return selected[:max_items]


async def _generate_profile_card(
    representative: list[SocialItem],
    fused: dict[str, Any],
    user_name: str,
    preferred_gender: str | None,
    settings: Settings,
) -> dict[str, Any]:
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    compact_signals = _compact_signals(fused)

    # Prioritise items with actual text (most useful for specificity)
    text_items = sorted(
        [it for it in representative if it.text and len(it.text) > 20],
        key=lambda it: len(it.text or ""),
        reverse=True,
    )[:60]
    item_snapshots = [
        {
            "source_type": it.source_type,
            "bucket": it.bucket,
            "text": (it.text or "")[:400],
        }
        for it in text_items
    ]

    prompt_context = {
        "user_name": user_name,
        "preferred_gender": preferred_gender or "not specified",
        "note": "All items below are tweets this person LIKED — use their content to be specific.",
        "named_entities": compact_signals["top_entities"],
        "signals": compact_signals,
        "liked_tweet_texts": item_snapshots,
    }

    try:
        resp = await client.responses.create(
            model=settings.openai_profile_model,
            instructions=_SYNTHESIS_SYSTEM,
            input=json.dumps(prompt_context),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "profile_card",
                    "schema": _PROFILE_SCHEMA,
                    "strict": True,
                }
            },
            max_output_tokens=2400,
        )
        text = getattr(resp, "output_text", None) or ""
        if not text.strip():
            raise ValueError("Profile model returned empty output (quota exceeded or content filtered?)")
        return json.loads(text)
    except Exception as exc:
        logger.warning("Profile card generation failed: %s", exc)
        return _fallback_profile_card(fused, user_name)


def _compact_signals(fused: dict[str, Any]) -> dict[str, Any]:
    entities = fused.get("entity_graph", [])
    # Group entity names by type for easy reference in the prompt
    by_type: defaultdict[str, list[str]] = defaultdict(list)
    for e in entities[:60]:
        by_type[e.get("type", "topic")].append(e["name"])

    return {
        "top_entities": [
            {"name": e["name"], "type": e["type"], "salience": e["salience"],
             "evidence_count": e.get("evidence_count", 1)}
            for e in entities[:40]
        ],
        "entities_by_type": dict(by_type),
        "interest_graph": fused.get("interest_graph", {}),
        "communication_fingerprint": fused.get("communication_fingerprint", {}),
        "relationship_values": fused.get("relationship_values", {}),
        "discovered_clusters": [
            {"label": c["label"], "size": c["size"], "top_terms": c.get("top_terms", [])[:5]}
            for c in fused.get("discovered_clusters", [])[:8]
        ],
        "life_stage": fused.get("life_stage", {}),
        "appearance_aesthetic": fused.get("appearance", {}).get("aesthetic_profile", []),
    }


def _fallback_profile_card(fused: dict[str, Any], user_name: str) -> dict[str, Any]:
    entities = fused.get("entity_graph", [])
    top_entity_names = [e["name"] for e in entities[:6]]
    interest_graph = fused.get("interest_graph", {})
    all_specifics: list[str] = []
    for v in interest_graph.values():
        all_specifics.extend(v.get("specifics", []))

    return {
        "headline": f"{user_name}'s profile",
        "dating_read": "Profile calibrated from social signals.",
        "ideal_type": next(iter(fused.get("appearance", {}).get("aesthetic_profile") or []), "not specified"),
        "appearance_read": ", ".join(fused.get("appearance", {}).get("aesthetic_profile", [])[:3]),
        "relationship_style": fused.get("relationship_values", {}).get("relationship_intent", "not specified"),
        "personality_read": fused.get("communication_fingerprint", {}).get("humor_type", ""),
        "interest_constellation": all_specifics[:8],
        "career_and_ambition": fused.get("life_stage", {}).get("career_stage", ""),
        "artists_and_culture": ", ".join(top_entity_names[:5]),
        "conversation_starters": [],
        "date_ideas": [],
        "compatibility_tags": [],
        "match_dimensions": [],
        "unknowns": fused.get("contradictions", []),
        "confidence": 0.45,
    }
