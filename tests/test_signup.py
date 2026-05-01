from sqlmodel import Session, select

from app.models import ConvState, User
from app.twilio_client import MessageDeliveryError


def test_get_signup_renders_form(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Ottid" in r.text
    assert 'name="phone"' in r.text
    assert 'name="whatsapp_consent"' in r.text


def test_post_signup_creates_user_and_sends_welcome(client, mock_send_sms, engine):
    r = client.post(
        "/signup",
        data={"name": "Sam", "phone": "+1 202 555 0100", "whatsapp_consent": "on"},
    )
    assert r.status_code == 200
    assert "Check WhatsApp" in r.text

    with Session(engine) as s:
        u = s.exec(select(User).where(User.phone == "+12025550100")).one()
        assert u.name == "Sam"
        assert u.state == ConvState.AWAITING_GENDER

    assert mock_send_sms["web"].call_count == 2
    first_to, first_body = mock_send_sms["web"].call_args_list[0].args
    second_to, second_body = mock_send_sms["web"].call_args_list[1].args
    assert first_to == "+12025550100"
    assert "hey Sam," in first_body
    assert second_body == "preferred gender(s)?"


def test_post_signup_rejects_missing_consent(client, mock_send_sms):
    r = client.post(
        "/signup",
        data={"name": "Sam", "phone": "+12025550100"},
    )
    assert r.status_code == 422  # FastAPI form validation
    mock_send_sms["web"].assert_not_called()


def test_post_signup_rejects_invalid_phone(client, mock_send_sms):
    r = client.post(
        "/signup",
        data={"name": "Sam", "phone": "not-a-phone", "whatsapp_consent": "on"},
    )
    assert r.status_code == 400
    assert "phone" in r.text.lower()
    mock_send_sms["web"].assert_not_called()


def test_duplicate_signup_resets_existing_user(client, mock_send_sms, engine):
    with Session(engine) as s:
        s.add(User(
            phone="+12025550100",
            name="OldName",
            state=ConvState.AWAITING_PINTEREST,
            preferred_gender="women",
            reddit_consent=True,
        ))
        s.commit()

    r = client.post(
        "/signup",
        data={"name": "NewName", "phone": "+12025550100", "whatsapp_consent": "on"},
    )
    assert r.status_code == 200

    with Session(engine) as s:
        u = s.exec(select(User).where(User.phone == "+12025550100")).one()
        assert u.name == "NewName"
        assert u.state == ConvState.AWAITING_GENDER
        assert u.preferred_gender is None
        assert u.reddit_consent is False


def test_post_signup_shows_delivery_error(client, mock_send_sms):
    mock_send_sms["web"].side_effect = MessageDeliveryError(
        "WhatsApp delivery failed. Join the sandbox."
    )

    r = client.post(
        "/signup",
        data={"name": "Sam", "phone": "+1 202 555 0100", "whatsapp_consent": "on"},
    )

    assert r.status_code == 502
    assert "Join the sandbox" in r.text
