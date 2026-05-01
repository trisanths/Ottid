from __future__ import annotations

import re
from typing import Any


def fuse_entity_graph(
    entity_lists: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """
    Merge entity lists from multiple sources/platforms.
    Deduplicates by normalized name. Boosts salience for cross-platform entities.
    """
    merged: dict[str, dict[str, Any]] = {}
    for entities in entity_lists:
        for entity in entities:
            key = _normalize_name(entity["name"])
            if key not in merged:
                merged[key] = {
                    "name": entity["name"],
                    "type": entity.get("type", "topic"),
                    "salience": float(entity.get("salience", 0.5)),
                    "platforms": list(entity.get("platforms", [])),
                    "evidence_count": int(entity.get("evidence_count", 1)),
                    "evidence": entity.get("evidence", []),
                }
            else:
                existing = merged[key]
                existing["salience"] = max(existing["salience"], float(entity.get("salience", 0.5)))
                existing["evidence_count"] += int(entity.get("evidence_count", 1))
                for p in entity.get("platforms", []):
                    if p not in existing["platforms"]:
                        existing["platforms"].append(p)

    for entity in merged.values():
        entity["salience"] = round(
            min(0.99, boost_salience(entity["salience"], len(entity["platforms"]))),
            3,
        )

    return sorted(merged.values(), key=lambda e: e["salience"], reverse=True)


def boost_salience(base: float, platform_count: int) -> float:
    """Cross-platform salience boost: base × (1 + 0.5 × (count − 1))."""
    return base * (1 + 0.5 * max(0, platform_count - 1))


def _normalize_name(name: str) -> str:
    """Lowercase, strip articles and punctuation for deduplication."""
    lowered = name.lower().strip()
    lowered = re.sub(r"^(the |a |an )", "", lowered)
    lowered = re.sub(r"[^\w\s]", "", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def detect_contradictions(relationship_values: dict[str, Any]) -> list[str]:
    """Flag conflicting signals in relationship values."""
    flags: list[str] = []
    intent = (relationship_values.get("relationship_intent") or "").lower()
    family = (relationship_values.get("family_intent") or "").lower()

    casual_terms = {"casual", "hookup", "no commitment", "fwb"}
    serious_terms = {"serious", "long-term", "marriage", "committed"}
    family_focused = {"kids", "children", "family-focused", "marriage_focused"}

    is_casual = any(t in intent for t in casual_terms)
    is_serious = any(t in intent for t in serious_terms)
    family_strong = any(t in family for t in family_focused)

    if is_casual and is_serious:
        flags.append("conflicting_intent: casual and serious signals both present")
    if is_casual and family_strong:
        flags.append("conflicting_intent: casual dating intent with strong family/marriage signals")

    dealbreakers = [d.lower() for d in relationship_values.get("dealbreakers", [])]
    green_flags = [g.lower() for g in relationship_values.get("green_flags", [])]
    overlap = set(dealbreakers) & set(green_flags)
    if overlap:
        flags.append(f"self_contradiction: same term in dealbreakers and green_flags: {overlap}")

    return flags


def fuse_signals(
    appearance: dict[str, Any],
    text_analysis: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine appearance and text analysis outputs.
    Merges entity graph, detects contradictions, returns unified signal dict.
    """
    entity_graph = text_analysis.get("entity_graph", [])
    fused_entities = fuse_entity_graph([entity_graph])

    rel_values = text_analysis.get("relationship_values", {})
    contradictions = detect_contradictions(rel_values)

    return {
        "entity_graph": fused_entities,
        "contradictions": contradictions,
        "interest_graph": text_analysis.get("interest_graph", {}),
        "communication_fingerprint": text_analysis.get("communication_fingerprint", {}),
        "relationship_values": rel_values,
        "discovered_clusters": text_analysis.get("discovered_clusters", []),
        "life_stage": text_analysis.get("life_stage", {}),
        "appearance": appearance,
    }
