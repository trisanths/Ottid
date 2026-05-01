from app.models import ConvState, User


def test_convstate_values():
    assert ConvState.AWAITING_GENDER.value == "awaiting_gender"
    assert ConvState.AWAITING_REDDIT.value == "awaiting_reddit"
    assert ConvState.AWAITING_X.value == "awaiting_x"
    assert ConvState.AWAITING_PINTEREST.value == "awaiting_pinterest"
    assert ConvState.CALIBRATING.value == "calibrating"
    assert ConvState.DONE.value == "done"


def test_user_defaults():
    u = User(phone="+15555550100", name="Sam")
    assert u.state == ConvState.AWAITING_GENDER
    assert u.preferred_gender is None
    assert u.reddit_consent is False
    assert u.x_consent is False
    assert u.pinterest_consent is False
    assert u.awaiting_retry is False
