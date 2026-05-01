import pytest

from app.conversation import (
    CALIBRATED_MESSAGE,
    GENDER_PROMPT,
    SAVED_MESSAGE,
    X_PROMPT,
    advance,
    parse_yes_no,
    welcome_messages,
)
from app.models import ConvState, Platform, User


def make_user(state: ConvState, awaiting_retry: bool = False) -> User:
    return User(
        phone="+15555550100",
        name="Sam",
        state=state,
        awaiting_retry=awaiting_retry,
    )


def test_welcome_messages():
    msgs = welcome_messages("Sam")
    assert len(msgs) == 2
    assert "hey Sam," in msgs[0]
    assert msgs[1] == GENDER_PROMPT


@pytest.mark.parametrize("token,expected", [
    ("yes", True), ("YES", True), ("  yeah ", True), ("y", True),
    ("ok", True), ("sure", True),
    ("no", False), ("N", False), ("nope", False), ("skip", False),
    ("", None), ("maybe", None), ("idk", None),
])
def test_parse_yes_no(token, expected):
    assert parse_yes_no(token) == expected


def test_gender_capture_advances_to_x():
    user = make_user(ConvState.AWAITING_GENDER)
    result = advance(user, "women")
    assert result.next_state == ConvState.AWAITING_X
    assert result.replies == [X_PROMPT]
    assert result.user_updates == {"preferred_gender": "women", "awaiting_retry": False}
    assert result.schedule_calibration is False


def test_gender_strips_whitespace():
    user = make_user(ConvState.AWAITING_GENDER)
    result = advance(user, "  men and women  ")
    assert result.user_updates["preferred_gender"] == "men and women"


def test_x_yes_advances_to_calibrating_and_schedules():
    user = make_user(ConvState.AWAITING_X)
    result = advance(user, "yes")
    assert result.next_state == ConvState.CALIBRATING
    assert result.replies == [SAVED_MESSAGE]
    assert result.user_updates == {"x_consent": True, "awaiting_retry": False}
    assert result.schedule_calibration is True
    assert result.connect_platform == Platform.X


def test_x_no_advances_to_calibrating_and_schedules():
    user = make_user(ConvState.AWAITING_X)
    result = advance(user, "no")
    assert result.next_state == ConvState.CALIBRATING
    assert result.schedule_calibration is True
    assert result.connect_platform is None


def test_unparseable_first_time_reprompts_and_sets_retry():
    user = make_user(ConvState.AWAITING_X)
    result = advance(user, "what")
    assert result.next_state == ConvState.AWAITING_X
    assert "didn't catch that" in result.replies[0]
    assert X_PROMPT in result.replies[0]
    assert result.user_updates == {"awaiting_retry": True}


def test_unparseable_second_time_treats_as_no_and_advances():
    user = make_user(ConvState.AWAITING_X, awaiting_retry=True)
    result = advance(user, "still nonsense")
    assert result.next_state == ConvState.CALIBRATING
    assert result.user_updates == {"x_consent": False, "awaiting_retry": False}


def test_calibrating_state_ignores_inbound():
    user = make_user(ConvState.CALIBRATING)
    result = advance(user, "hello?")
    assert result.next_state == ConvState.CALIBRATING
    assert result.replies == []
    assert result.user_updates == {}


def test_done_state_ignores_inbound():
    user = make_user(ConvState.DONE)
    result = advance(user, "hi")
    assert result.next_state == ConvState.DONE
    assert result.replies == []


def test_calibrated_message_has_heart():
    assert "❤" in CALIBRATED_MESSAGE
