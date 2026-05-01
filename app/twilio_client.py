from twilio.request_validator import RequestValidator
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client

from app.config import get_settings


WHATSAPP_PREFIX = "whatsapp:"


class MessageDeliveryError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None):
        super().__init__(message)
        self.code = code


def whatsapp_address(value: str) -> str:
    value = value.strip()
    if value.lower().startswith(WHATSAPP_PREFIX):
        number = value[len(WHATSAPP_PREFIX):]
    else:
        number = value
    return f"{WHATSAPP_PREFIX}{number}"


def phone_from_whatsapp_address(value: str) -> str:
    value = value.strip()
    if value.lower().startswith(WHATSAPP_PREFIX):
        return value[len(WHATSAPP_PREFIX):]
    return value


def send_whatsapp(to: str, body: str) -> None:
    settings = get_settings()
    client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
    try:
        client.messages.create(
            to=whatsapp_address(to),
            from_=whatsapp_address(settings.twilio_from_number),
            body=body,
        )
    except TwilioRestException as exc:
        raise MessageDeliveryError(_friendly_twilio_error(exc), code=exc.code) from exc


def send_sms(to: str, body: str) -> None:
    send_whatsapp(to, body)


def validate_signature(url: str, params: dict, signature: str) -> bool:
    settings = get_settings()
    validator = RequestValidator(settings.twilio_auth_token)
    return validator.validate(url, params, signature)


def _friendly_twilio_error(exc: TwilioRestException) -> str:
    code = exc.code
    message = str(exc.msg or exc)
    lowered = message.lower()
    if "sandbox" in lowered or code in {63015, 63016, 63018}:
        return (
            "WhatsApp delivery failed. If you are using the Twilio sandbox, first join the "
            "sandbox from that phone in WhatsApp, then try signup again."
        )
    if code in {20003, 20404} or "authenticate" in lowered or "credentials" in lowered:
        return "WhatsApp delivery failed because the Twilio credentials look invalid."
    if code in {21606, 63007} or "from" in lowered:
        return (
            "WhatsApp delivery failed because TWILIO_FROM_NUMBER is not an approved "
            "WhatsApp sender or sandbox number."
        )
    return f"WhatsApp delivery failed through Twilio: {message}"
