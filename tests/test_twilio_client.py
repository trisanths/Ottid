from unittest.mock import MagicMock, patch

from app.twilio_client import (
    MessageDeliveryError,
    phone_from_whatsapp_address,
    send_sms,
    send_whatsapp,
    validate_signature,
    whatsapp_address,
)
from twilio.base.exceptions import TwilioRestException


@patch("app.twilio_client.Client")
@patch("app.twilio_client.get_settings")
def test_send_sms_calls_twilio(mock_get_settings, mock_client_cls):
    mock_get_settings.return_value = MagicMock(
        twilio_account_sid="ACtest",
        twilio_auth_token="tok",
        twilio_from_number="whatsapp:+15555550000",
    )
    mock_client = mock_client_cls.return_value
    send_sms("+15555550100", "hello")
    mock_client_cls.assert_called_once_with("ACtest", "tok")
    mock_client.messages.create.assert_called_once_with(
        to="whatsapp:+15555550100", from_="whatsapp:+15555550000", body="hello"
    )


@patch("app.twilio_client.Client")
@patch("app.twilio_client.get_settings")
def test_send_whatsapp_prefixes_plain_from_number(mock_get_settings, mock_client_cls):
    mock_get_settings.return_value = MagicMock(
        twilio_account_sid="ACtest",
        twilio_auth_token="tok",
        twilio_from_number="+15555550000",
    )
    mock_client = mock_client_cls.return_value
    send_whatsapp("whatsapp:+15555550100", "hello")
    mock_client.messages.create.assert_called_once_with(
        to="whatsapp:+15555550100", from_="whatsapp:+15555550000", body="hello"
    )


def test_whatsapp_address_helpers():
    assert whatsapp_address("+15555550100") == "whatsapp:+15555550100"
    assert whatsapp_address("whatsapp:+15555550100") == "whatsapp:+15555550100"
    assert phone_from_whatsapp_address("whatsapp:+15555550100") == "+15555550100"
    assert phone_from_whatsapp_address("+15555550100") == "+15555550100"


@patch("app.twilio_client.Client")
@patch("app.twilio_client.get_settings")
def test_send_whatsapp_wraps_twilio_errors(mock_get_settings, mock_client_cls):
    mock_get_settings.return_value = MagicMock(
        twilio_account_sid="ACtest",
        twilio_auth_token="tok",
        twilio_from_number="whatsapp:+15555550000",
    )
    mock_client = mock_client_cls.return_value
    mock_client.messages.create.side_effect = TwilioRestException(
        status=400,
        uri="/Messages",
        msg="Sandbox number has not joined",
        code=63015,
    )

    try:
        send_whatsapp("+15555550100", "hello")
    except MessageDeliveryError as exc:
        assert exc.code == 63015
        assert "join the sandbox" in str(exc)
    else:
        raise AssertionError("expected MessageDeliveryError")


@patch("app.twilio_client.RequestValidator")
@patch("app.twilio_client.get_settings")
def test_validate_signature_delegates_to_twilio(mock_get_settings, mock_validator_cls):
    mock_get_settings.return_value = MagicMock(twilio_auth_token="tok")
    validator = mock_validator_cls.return_value
    validator.validate.return_value = True
    ok = validate_signature("https://x/sms", {"Body": "hi"}, "sig123")
    mock_validator_cls.assert_called_once_with("tok")
    validator.validate.assert_called_once_with("https://x/sms", {"Body": "hi"}, "sig123")
    assert ok is True
