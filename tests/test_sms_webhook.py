from sqlmodel import Session, select

from app.models import ConvState, User


def _post_sms(client, from_, body, path="/whatsapp"):
    return client.post(
        path,
        data={"From": from_, "Body": body, "MessageSid": "SM1"},
        headers={"X-Twilio-Signature": "fake"},
    )


def test_unknown_phone_is_ignored(client, mock_send_sms):
    r = _post_sms(client, "whatsapp:+15555550999", "hello")
    assert r.status_code == 200
    mock_send_sms["sms"].assert_not_called()


def test_gender_advance_sends_x_prompt(client, mock_send_sms, engine):
    with Session(engine) as s:
        s.add(User(phone="+15555550100", name="Sam", state=ConvState.AWAITING_GENDER))
        s.commit()

    r = _post_sms(client, "whatsapp:+15555550100", "women")
    assert r.status_code == 200

    mock_send_sms["sms"].assert_called_once()
    to, body = mock_send_sms["sms"].call_args.args
    assert to == "+15555550100"
    assert "connect your x" in body.lower()

    with Session(engine) as s:
        u = s.exec(select(User).where(User.phone == "+15555550100")).one()
        assert u.state == ConvState.AWAITING_X
        assert u.preferred_gender == "women"


def test_x_yes_sends_connect_link_and_schedules_calibration(client, mock_send_sms, engine, monkeypatch):
    captured = {}

    async def fake_run_calibration(user_id, run_id=None):
        captured["user_id"] = user_id
        captured["run_id"] = run_id

    monkeypatch.setattr("app.sms.run_calibration", fake_run_calibration)
    monkeypatch.setattr(
        "app.sms.create_connect_session",
        lambda session, user_id, platform: "https://ottid.test/connect/x?token=abc",
    )

    with Session(engine) as s:
        s.add(User(phone="+15555550100", name="Sam", state=ConvState.AWAITING_X))
        s.commit()

    r = _post_sms(client, "whatsapp:+15555550100", "yes")
    assert r.status_code == 200

    bodies = [call.args[1] for call in mock_send_sms["sms"].call_args_list]
    assert any("connect/x" in body for body in bodies)
    assert any("saved" in body.lower() for body in bodies)
    assert any("profile progress" in body.lower() for body in bodies)
    assert "user_id" in captured
    assert captured["run_id"] is not None


def test_invalid_signature_rejected(client, mock_send_sms):
    from unittest.mock import patch

    with patch("app.sms.validate_signature", return_value=False):
        r = client.post(
            "/sms",
            data={"From": "whatsapp:+15555550100", "Body": "hi", "MessageSid": "SM1"},
            headers={"X-Twilio-Signature": "bad"},
        )
    assert r.status_code == 403


def test_legacy_sms_route_accepts_whatsapp_sender(client, mock_send_sms, engine):
    with Session(engine) as s:
        s.add(User(phone="+15555550100", name="Sam", state=ConvState.AWAITING_GENDER))
        s.commit()

    r = _post_sms(client, "whatsapp:+15555550100", "women", path="/sms")

    assert r.status_code == 200
    mock_send_sms["sms"].assert_called_once()
