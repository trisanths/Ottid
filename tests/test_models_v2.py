from app.models import SocialItem, SocialItemAnalysis, Platform


def test_social_item_has_image_url_field():
    item = SocialItem(
        user_id=1,
        platform=Platform.X,
        source_type="liked_post",
        source_id="x1",
    )
    assert item.image_url is None


def test_social_item_analysis_new_fields():
    a = SocialItemAnalysis(
        social_item_id=1,
        user_id=1,
        platform=Platform.X,
        source_type="liked_post",
        source_id="x1",
        text_fingerprint="abc",
    )
    assert a.image_embedding_json == "[]"
    assert a.appearance_probe_score is None
    assert a.appearance_cluster_id is None
