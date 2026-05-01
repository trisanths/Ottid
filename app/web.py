from datetime import datetime, timezone
from pathlib import Path

import phonenumbers
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

import app.db as _db
from app.conversation import welcome_messages
from app.models import ConvState, User
from app.twilio_client import MessageDeliveryError, send_sms


TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter()


def _normalize_phone(raw: str) -> str | None:
    try:
        parsed = phonenumbers.parse(raw, "US")
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(parsed):
        return None
    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)


@router.get("/", response_class=HTMLResponse)
def signup_form(request: Request):
    return templates.TemplateResponse(request, "signup.html", {"error": None})


@router.post("/signup", response_class=HTMLResponse)
def signup(
    request: Request,
    name: str = Form(..., min_length=1, max_length=80),
    phone: str = Form(...),
    whatsapp_consent: str = Form(...),
):
    e164 = _normalize_phone(phone)
    if e164 is None:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": "That phone number didn't parse. Use a valid US number."},
            status_code=400,
        )

    now = datetime.now(timezone.utc)
    with Session(_db.get_engine()) as session:
        existing = session.exec(select(User).where(User.phone == e164)).first()
        if existing is None:
            user = User(phone=e164, name=name, state=ConvState.AWAITING_GENDER)
        else:
            user = existing
            user.name = name
            user.state = ConvState.AWAITING_GENDER
            user.preferred_gender = None
            user.reddit_consent = False
            user.x_consent = False
            user.pinterest_consent = False
            user.awaiting_retry = False
            user.updated_at = now
        session.add(user)
        session.commit()

    try:
        for msg in welcome_messages(name):
            send_sms(e164, msg)
    except MessageDeliveryError as exc:
        return templates.TemplateResponse(
            request,
            "signup.html",
            {"error": str(exc)},
            status_code=502,
        )

    return templates.TemplateResponse(request, "done.html", {"phone": e164})
