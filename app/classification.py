from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any

from app.models import Platform, SocialItem


INTEREST_BUCKET = "interests"
PREFERRED_APPEARANCE_BUCKET = "preferred_type"
PERSONALITY_BUCKET = "personality"
RELATIONSHIP_BUCKET = "relationship_style"
CAREER_BUCKET = "career_goals"
MUSIC_ARTS_BUCKET = "artists_music"

VISUAL_MEDIA = {"image", "video", "animated_gif", "pin"}
LOW_TEXT_LIMIT = 120
HIGH_REACH_FOLLOWERS = 10_000
VERY_HIGH_REACH_FOLLOWERS = 100_000
APPEARANCE_THRESHOLD = 0.70

STOPWORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been", "but",
    "best", "can", "for", "from", "have", "how", "into", "just", "like",
    "more", "not", "now", "our", "out", "over", "people", "really",
    "that", "the", "their", "then", "there", "this", "what", "when", "with",
    "would", "your", "tiny",
}

HUMOR_TERMS = {
    "funny", "joke", "jokes", "lol", "lmao", "meme", "memes", "shitpost",
    "satire", "parody", "pov", "relatable", "comedy", "roast",
}

APPEARANCE_TERMS = {
    "attractive", "beauty", "beautiful", "body", "crush", "cute", "fit",
    "gorgeous", "handsome", "hot", "model", "outfit", "pretty", "style",
    "thirst", "vibe",
}

APPEARANCE_BLOCKERS = {
    "ad", "announcement", "breaking", "chart", "diagram", "giveaway", "infographic",
    "logo", "news", "politics", "poster", "promo", "recipe", "screenshot", "thread",
    "tutorial",
}

CATEGORY_TERMS = {
    MUSIC_ARTS_BUCKET: {
        "album", "artist", "band", "concert", "dj", "festival", "film",
        "guitar", "jazz", "movie", "music", "painting", "playlist",
        "producer", "rap", "singer", "song", "theater", "vinyl",
    },
    CAREER_BUCKET: {
        "ambition", "business", "career", "company", "design", "engineer",
        "engineering", "finance", "founder", "grad", "job", "law",
        "medicine", "product", "research", "startup", "study", "work",
    },
    RELATIONSHIP_BUCKET: {
        "boundaries", "casual", "commitment", "communication", "date",
        "dating", "family", "kids", "loyalty", "marriage", "monogamy",
        "partner", "poly", "relationship", "romance", "trust",
    },
    PERSONALITY_BUCKET: {
        "curious", "empathy", "gentle", "honest", "humor", "kind",
        "kindness", "loyal", "patient", "playful", "thoughtful",
    },
    INTEREST_BUCKET: {
        "books", "coffee", "cooking", "fashion", "fitness", "food", "gaming",
        "hiking", "history", "plants", "restaurants", "running", "science",
        "sports", "travel", "yoga",
    },
}

TRAIT_TERMS = {
    "emotionally thoughtful": {"communication", "empathy", "gentle", "kind", "kindness", "patient", "thoughtful"},
    "playful": {"comedy", "funny", "humor", "joke", "lol", "meme", "playful", "satire"},
    "curious": {"books", "curious", "history", "learn", "research", "science", "study"},
    "creative": {"artist", "design", "film", "music", "painting", "producer", "song"},
    "ambitious": {"ambition", "business", "career", "company", "founder", "startup", "work"},
    "active": {"fitness", "gym", "hiking", "running", "sports", "yoga"},
}

SOURCE_WEIGHTS = {
    "own_comment": 1.2,
    "own_reply": 1.15,
    "own_post": 1.0,
    "submitted": 1.0,
    "liked_post": 0.72,
    "saved_item": 0.78,
    "saved_pin": 0.82,
    "upvoted_post": 0.74,
    "created_pin": 0.58,
}


@dataclass(frozen=True)
class ClassifiedItem:
    bucket: str
    confidence: float
    reasons: tuple[str, ...] = ()
    suppressors: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    category_scores: dict[str, int] = field(default_factory=dict)
    source_weight: float = 1.0
    signal_strength: float = 0.0


def classify_social_item(item: SocialItem) -> ClassifiedItem:
    return classify_item_fields(
        platform=item.platform,
        source_type=item.source_type,
        title=item.title,
        text=item.text,
        media_kind=item.media_kind,
        author_followers=item.author_followers,
    )


def classify_item_fields(
    *,
    platform: Platform,
    source_type: str,
    text: str | None = None,
    title: str | None = None,
    media_kind: str | None = None,
    author_followers: int | None = None,
) -> ClassifiedItem:
    combined_text = compact_text(" ".join(part for part in [title, text] if part))
    terms = tuple(extract_terms(combined_text))
    term_set = set(terms)
    category_scores = score_categories(term_set)
    reasons: list[str] = []
    suppressors: list[str] = []
    source_weight = source_signal_weight(source_type)
    appearance_score = appearance_evidence_score(
        platform=platform,
        source_type=source_type,
        text=combined_text,
        media_kind=media_kind,
        author_followers=author_followers,
        terms=term_set,
        reasons=reasons,
        suppressors=suppressors,
    )

    if appearance_score >= APPEARANCE_THRESHOLD:
        return ClassifiedItem(
            bucket=PREFERRED_APPEARANCE_BUCKET,
            confidence=appearance_score,
            reasons=tuple(reasons),
            suppressors=tuple(suppressors),
            terms=terms,
            category_scores=category_scores,
            source_weight=source_weight,
            signal_strength=round(appearance_score * source_weight, 3),
        )

    if _has_humor_signal(combined_text, term_set):
        return ClassifiedItem(
            bucket=PERSONALITY_BUCKET,
            confidence=0.78,
            reasons=("humor_or_meme_signal",),
            suppressors=tuple(suppressors),
            terms=terms,
            category_scores=category_scores,
            source_weight=source_weight,
            signal_strength=round(0.78 * source_weight, 3),
        )

    if platform == Platform.REDDIT or "comment" in source_type or "reply" in source_type:
        confidence = text_bucket_confidence(PERSONALITY_BUCKET, category_scores, platform, source_type, combined_text)
        return ClassifiedItem(
            bucket=PERSONALITY_BUCKET,
            confidence=confidence,
            reasons=("discussion_or_comment_signal",),
            suppressors=tuple(suppressors),
            terms=terms,
            category_scores=category_scores,
            source_weight=source_weight,
            signal_strength=round(confidence * source_weight, 3),
        )

    bucket = strongest_text_bucket(category_scores)
    confidence = text_bucket_confidence(bucket, category_scores, platform, source_type, combined_text)
    return ClassifiedItem(
        bucket=bucket,
        confidence=confidence,
        reasons=("text_semantic_signal",),
        suppressors=tuple(suppressors),
        terms=terms,
        category_scores=category_scores,
        source_weight=source_weight,
        signal_strength=round(confidence * source_weight, 3),
    )


def synthesize_profile(items: list[SocialItem]) -> dict[str, Any]:
    classified = [(item, classify_social_item(item)) for item in items]
    platform_counts = Counter(item.platform.value for item in items)
    bucket_counts = Counter(result.bucket for _, result in classified)
    terms_by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    weighted_terms_by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    category_scores: Counter[str] = Counter()
    preferred_sources: list[dict[str, Any]] = []
    examples_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_mix_by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    confidence_by_bucket: dict[str, list[float]] = defaultdict(list)
    confidences: list[float] = []

    for item, result in classified:
        confidences.append(result.confidence)
        terms_by_bucket[result.bucket].update(result.terms)
        weight = result.signal_strength or result.confidence * result.source_weight
        weighted_terms_by_bucket[result.bucket].update({term: weight for term in result.terms})
        category_scores.update({
            category: score * weight
            for category, score in result.category_scores.items()
        })
        source_mix_by_bucket[result.bucket].update([f"{item.platform.value}:{item.source_type}"])
        confidence_by_bucket[result.bucket].append(result.confidence)
        if len(examples_by_bucket[result.bucket]) < 6:
            examples_by_bucket[result.bucket].append(item_snapshot(item, result))
        if result.bucket == PREFERRED_APPEARANCE_BUCKET:
            preferred_sources.append(item_snapshot(item, result))

    all_interest_terms = Counter()
    for bucket in (INTEREST_BUCKET, MUSIC_ARTS_BUCKET, CAREER_BUCKET, RELATIONSHIP_BUCKET):
        all_interest_terms.update(weighted_terms_by_bucket[bucket])

    profile = {
        "version": "classification.v2",
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(items),
        "platform_counts": dict(platform_counts),
        "bucket_counts": dict(bucket_counts),
        "appearance_preferences": {
            "item_count": bucket_counts[PREFERRED_APPEARANCE_BUCKET],
            "descriptors": top_terms(weighted_terms_by_bucket[PREFERRED_APPEARANCE_BUCKET], 18),
            "source_examples": preferred_sources[:24],
            "average_confidence": average_confidence(
                result.confidence for _, result in classified
                if result.bucket == PREFERRED_APPEARANCE_BUCKET
            ),
            "source_mix": dict(source_mix_by_bucket[PREFERRED_APPEARANCE_BUCKET]),
        },
        "interests": {
            "top_terms": top_terms(all_interest_terms, 30),
            "categories": category_summary(category_scores),
            "examples": examples_by_bucket[INTEREST_BUCKET],
            "source_mix": dict(source_mix_by_bucket[INTEREST_BUCKET]),
            "average_confidence": average_confidence(confidence_by_bucket[INTEREST_BUCKET]),
        },
        "personality": {
            "signals": top_terms(weighted_terms_by_bucket[PERSONALITY_BUCKET], 24),
            "traits": infer_traits(weighted_terms_by_bucket[PERSONALITY_BUCKET]),
            "examples": examples_by_bucket[PERSONALITY_BUCKET],
            "source_mix": dict(source_mix_by_bucket[PERSONALITY_BUCKET]),
            "average_confidence": average_confidence(confidence_by_bucket[PERSONALITY_BUCKET]),
        },
        "relationship_style": {
            "signals": top_terms(weighted_terms_by_bucket[RELATIONSHIP_BUCKET], 24),
            "examples": examples_by_bucket[RELATIONSHIP_BUCKET],
            "source_mix": dict(source_mix_by_bucket[RELATIONSHIP_BUCKET]),
            "average_confidence": average_confidence(confidence_by_bucket[RELATIONSHIP_BUCKET]),
        },
        "career_goals": {
            "signals": top_terms(weighted_terms_by_bucket[CAREER_BUCKET], 24),
            "examples": examples_by_bucket[CAREER_BUCKET],
            "source_mix": dict(source_mix_by_bucket[CAREER_BUCKET]),
            "average_confidence": average_confidence(confidence_by_bucket[CAREER_BUCKET]),
        },
        "artists_music": {
            "signals": top_terms(weighted_terms_by_bucket[MUSIC_ARTS_BUCKET], 24),
            "examples": examples_by_bucket[MUSIC_ARTS_BUCKET],
            "source_mix": dict(source_mix_by_bucket[MUSIC_ARTS_BUCKET]),
            "average_confidence": average_confidence(confidence_by_bucket[MUSIC_ARTS_BUCKET]),
        },
        "calibration_quality": {
            "connected_platforms": sorted(platform_counts),
            "average_confidence": average_confidence(confidences),
            "appearance_signal_count": bucket_counts[PREFERRED_APPEARANCE_BUCKET],
            "text_signal_count": len(items) - bucket_counts[PREFERRED_APPEARANCE_BUCKET],
            "notes": quality_notes(len(items), platform_counts, bucket_counts),
        },
    }
    profile["signal_quality"] = signal_quality(profile)
    profile["match_blueprint"] = match_blueprint(profile)
    return profile


def classify_item(
    platform: Platform,
    source_type: str,
    text: str,
    media_kind: str | None,
    author_followers: int | None,
) -> str:
    return classify_item_fields(
        platform=platform,
        source_type=source_type,
        text=text,
        media_kind=media_kind,
        author_followers=author_followers,
    ).bucket


def extract_terms(text: str) -> list[str]:
    terms = []
    for raw in re.findall(r"[#/@]?[A-Za-z][A-Za-z0-9_'-]{2,}", text.lower()):
        term = raw.strip("'_-")
        if term.startswith("@"):
            continue
        term = term.lstrip("#/")
        if len(term) >= 3 and term not in STOPWORDS:
            terms.append(term)
    return terms


def compact_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def score_categories(terms: set[str]) -> dict[str, int]:
    return {
        category: len(terms & category_terms)
        for category, category_terms in CATEGORY_TERMS.items()
        if terms & category_terms
    }


def strongest_text_bucket(category_scores: dict[str, int]) -> str:
    if not category_scores:
        return INTEREST_BUCKET
    return max(
        category_scores,
        key=lambda bucket: (category_scores[bucket], bucket != INTEREST_BUCKET),
    )


def source_signal_weight(source_type: str) -> float:
    for token, weight in SOURCE_WEIGHTS.items():
        if token in source_type:
            return weight
    if "comment" in source_type or "reply" in source_type:
        return 1.1
    if "liked" in source_type or "saved" in source_type or "upvoted" in source_type:
        return 0.75
    return 0.65


def text_bucket_confidence(
    bucket: str,
    category_scores: dict[str, int],
    platform: Platform,
    source_type: str,
    text: str,
) -> float:
    score = 0.52
    if category_scores.get(bucket):
        score += min(0.24, category_scores[bucket] * 0.06)
    if platform == Platform.REDDIT or "comment" in source_type or "reply" in source_type:
        score += 0.12
    if "own" in source_type:
        score += 0.07
    if len(text) >= 80:
        score += 0.06
    if bucket != INTEREST_BUCKET:
        score += 0.04
    return round(max(0.35, min(score, 0.9)), 3)


def appearance_evidence_score(
    *,
    platform: Platform,
    source_type: str,
    text: str,
    media_kind: str | None,
    author_followers: int | None,
    terms: set[str],
    reasons: list[str],
    suppressors: list[str],
) -> float:
    if platform not in {Platform.PINTEREST, Platform.X}:
        suppressors.append("platform_not_visual_preference_source")
        return 0.0
    if media_kind not in VISUAL_MEDIA:
        suppressors.append("not_visual_media")
        return 0.0
    if "own" in source_type or "created" in source_type:
        suppressors.append("creator_owned_content")
        return 0.0

    low_text = len(text) <= LOW_TEXT_LIMIT
    very_low_text = len(text) <= 35
    high_reach = (author_followers or 0) >= HIGH_REACH_FOLLOWERS
    very_high_reach = (author_followers or 0) >= VERY_HIGH_REACH_FOLLOWERS
    appearance_terms = bool(terms & APPEARANCE_TERMS)
    blockers = terms & APPEARANCE_BLOCKERS
    preference_action = any(token in source_type for token in ("liked", "saved", "upvoted"))
    humor_signal = _has_humor_signal(text, terms)
    text_category_signal = sum(score_categories(terms).values())

    score = 0.0
    score += 0.1
    reasons.append("visual_media")
    if preference_action:
        score += 0.2
        reasons.append("preference_action")
    if low_text:
        score += 0.18
        reasons.append("low_text_visual")
    if very_low_text:
        score += 0.08
        reasons.append("very_low_text_visual")
    if high_reach:
        score += 0.17
        reasons.append("high_reach_author")
    if very_high_reach:
        score += 0.06
        reasons.append("very_high_reach_author")
    if appearance_terms:
        score += 0.22
        reasons.append("appearance_terms")
    if platform == Platform.PINTEREST:
        score += 0.06
        reasons.append("pinterest_visual_context")
    if platform == Platform.X and high_reach and very_low_text:
        score += 0.08
        reasons.append("x_high_reach_low_context_visual")

    if blockers:
        suppressors.append("non_attraction_visual_terms")
        score -= 0.26
    if humor_signal:
        suppressors.append("humor_or_meme_signal")
        score -= 0.42
    if text_category_signal >= 2 and not appearance_terms:
        suppressors.append("substantive_text_interest_signal")
        score -= 0.16
    if not preference_action:
        suppressors.append("no_preference_action")
        score -= 0.14
    if not low_text and not appearance_terms:
        suppressors.append("too_much_text_for_thirst_signal")
        score -= 0.22

    return round(max(0.0, min(score, 0.98)), 3)


def item_snapshot(item: SocialItem, result: ClassifiedItem) -> dict[str, Any]:
    return {
        "platform": item.platform.value,
        "source_type": item.source_type,
        "source_id": item.source_id,
        "url": item.url,
        "title": item.title,
        "author": item.author_username,
        "media_kind": item.media_kind,
        "confidence": result.confidence,
        "signal_strength": result.signal_strength,
        "reasons": list(result.reasons),
        "suppressors": list(result.suppressors),
    }


def top_terms(counter: Counter[str], limit: int) -> list[str]:
    return [term for term, _ in counter.most_common(limit)]


def category_summary(category_scores: Counter[str]) -> list[dict[str, Any]]:
    return [
        {"name": name, "score": round(score, 3)}
        for name, score in category_scores.most_common()
    ]


def infer_traits(terms: Counter[str]) -> list[str]:
    term_set = set(terms)
    scored = []
    for trait, trait_terms in TRAIT_TERMS.items():
        score = sum(terms[term] for term in term_set & trait_terms)
        if score:
            scored.append((trait, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return [trait for trait, _ in scored[:8]]


def average_confidence(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def quality_notes(
    item_count: int,
    platform_counts: Counter[str],
    bucket_counts: Counter[str],
) -> list[str]:
    notes = []
    if item_count < 25:
        notes.append("low_item_count")
    if len(platform_counts) < 2:
        notes.append("single_platform_profile")
    if bucket_counts[PREFERRED_APPEARANCE_BUCKET] == 0:
        notes.append("no_appearance_signals")
    if item_count - bucket_counts[PREFERRED_APPEARANCE_BUCKET] == 0:
        notes.append("no_interest_or_personality_signals")
    return notes


def signal_quality(profile: dict[str, Any]) -> dict[str, Any]:
    sections = {}
    for name, term_key in (
        ("appearance_preferences", "descriptors"),
        ("interests", "top_terms"),
        ("personality", "signals"),
        ("relationship_style", "signals"),
        ("career_goals", "signals"),
        ("artists_music", "signals"),
    ):
        section = profile.get(name, {})
        terms = section.get(term_key, [])
        examples = section.get("source_examples") or section.get("examples") or []
        source_mix = section.get("source_mix", {})
        source_diversity = len(source_mix)
        average_confidence = float(section.get("average_confidence") or 0.0)
        evidence_count = section.get("item_count", len(examples))
        strength = min(
            0.98,
            average_confidence
            + min(0.16, len(terms) * 0.012)
            + min(0.12, source_diversity * 0.025)
            + min(0.12, evidence_count * 0.015),
        )
        sections[name] = {
            "evidence_count": evidence_count,
            "source_diversity": source_diversity,
            "average_confidence": average_confidence,
            "strength": round(strength, 3),
            "terms": terms[:12],
        }
    return sections


def match_blueprint(profile: dict[str, Any]) -> dict[str, Any]:
    quality = profile.get("signal_quality", {})
    dimensions = []
    for key, label, term_key in (
        ("personality", "personality", "signals"),
        ("relationship_style", "relationship style", "signals"),
        ("interests", "interests", "top_terms"),
        ("career_goals", "career and ambition", "signals"),
        ("artists_music", "culture and taste", "signals"),
        ("appearance_preferences", "appearance preference", "descriptors"),
    ):
        section = profile.get(key, {})
        terms = section.get(term_key, [])[:10]
        evidence_count = quality.get(key, {}).get("evidence_count", 0)
        if key == "appearance_preferences" and not terms and evidence_count:
            terms = ["unlabeled_visual_preference"]
        dimensions.append(
            {
                "dimension": label,
                "support": quality.get(key, {}).get("strength", 0.0),
                "evidence_count": evidence_count,
                "evidence_terms": terms,
                "match_use": match_use_for_dimension(key, terms),
            }
        )

    return {
        "principle": (
            "Prefer high-support dimensions for matching. Use low-support dimensions as "
            "conversation prompts, not hard filters."
        ),
        "dimensions": dimensions,
        "primary_dimensions": [
            dimension["dimension"]
            for dimension in sorted(dimensions, key=lambda item: item["support"], reverse=True)
            if dimension["support"] >= 0.55
        ][:4],
    }


def match_use_for_dimension(section: str, terms: list[str]) -> str:
    if not terms:
        return "insufficient evidence"
    if section == "appearance_preferences":
        return "soft visual preference only; never use as the sole match reason"
    if section == "relationship_style":
        return "match on communication expectations and dating intent"
    if section == "personality":
        return "match on conversational rhythm, humor, and values"
    if section == "career_goals":
        return "match on ambition and lifestyle compatibility"
    if section == "artists_music":
        return "use for culture hooks and date planning"
    return "match on shared activities, places, and curiosities"


def _has_humor_signal(text: str, terms: set[str]) -> bool:
    lowered = text.lower()
    if terms & HUMOR_TERMS:
        return True
    return bool(re.search(r"\b(me when|pov:|lol|lmao|meme)\b", lowered))
