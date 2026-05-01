import pytest
from app.signal_fusion import fuse_entity_graph, detect_contradictions, boost_salience, fuse_signals


def test_fuse_deduplicates_same_entity_across_platforms():
    entities_x = [{"name": "The 1975", "type": "artist", "salience": 0.8, "platforms": ["x"], "evidence_count": 5, "evidence": []}]
    entities_reddit = [{"name": "the 1975", "type": "artist", "salience": 0.6, "platforms": ["reddit"], "evidence_count": 3, "evidence": []}]
    fused = fuse_entity_graph([entities_x, entities_reddit])
    names = [e["name"] for e in fused]
    assert len([n for n in names if "1975" in n.lower()]) == 1


def test_fuse_boosts_salience_for_cross_platform_entities():
    entities_x = [{"name": "Phoebe Bridgers", "type": "artist", "salience": 0.7, "platforms": ["x"], "evidence_count": 4, "evidence": []}]
    entities_reddit = [{"name": "Phoebe Bridgers", "type": "artist", "salience": 0.5, "platforms": ["reddit"], "evidence_count": 2, "evidence": []}]
    fused = fuse_entity_graph([entities_x, entities_reddit])
    pb = next(e for e in fused if "Bridgers" in e["name"])
    assert pb["salience"] > 0.9
    assert set(pb["platforms"]) == {"x", "reddit"}


def test_boost_salience_single_platform():
    assert boost_salience(0.8, 1) == pytest.approx(0.8)


def test_boost_salience_two_platforms():
    assert boost_salience(0.8, 2) == pytest.approx(1.2, abs=0.01)


def test_boost_salience_three_platforms():
    assert boost_salience(0.8, 3) == pytest.approx(1.6, abs=0.01)


def test_detect_contradictions_flags_intent_conflict():
    rel = {"relationship_intent": "casual only", "dealbreakers": ["commitment"],
           "green_flags": [], "family_intent": "marriage_focused",
           "communication_expectations": []}
    flags = detect_contradictions(rel)
    assert any("intent" in f.lower() or "casual" in f.lower() or "marriage" in f.lower() for f in flags)


def test_fuse_signals_returns_required_keys():
    appearance = {"aesthetic_profile": [], "physical_preference_raw": [], "archetypes": [], "item_count": 0, "confidence": 0.0}
    text_analysis = {
        "entity_graph": [{"name": "The 1975", "type": "artist", "salience": 0.9, "platforms": ["x"], "evidence_count": 5, "evidence": []}],
        "interest_graph": {},
        "communication_fingerprint": {},
        "relationship_values": {},
        "discovered_clusters": [],
        "life_stage": {},
    }
    result = fuse_signals(appearance, text_analysis)
    for key in ("entity_graph", "contradictions", "interest_graph", "communication_fingerprint",
                "relationship_values", "discovered_clusters", "life_stage", "appearance"):
        assert key in result
