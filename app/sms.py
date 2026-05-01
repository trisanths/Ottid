from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, Request
from fastapi.responses import Response
from sqlmodel import Session, select

from app.calibration import create_calibration_run, run_calibration
from app.connection_links import calibration_progress_url, connect_sms, create_connect_session
from app.conversation import advance
from app.db import get_engine
from app.models import User
from app.twilio_client import phone_from_whatsapp_address, send_sms, validate_signature


router = APIRouter()

EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response/>'


@router.post("/sms")
@router.post("/whatsapp")
async def inbound_sms(
    request: Request,
    background_tasks: BackgroundTasks,
    From: str = Form(...),
    Body: str = Form(...),
    MessageSid: str = Form(...),
) -> Response:
    form = await request.form()
    params = {k: v for k, v in form.items()}
    signature = request.headers.get("X-Twilio-Signature", "")
    url = str(request.url)
    if not validate_signature(url, params, signature):
        raise HTTPException(status_code=403, detail="invalid twilio signature")

    with Session(get_engine()) as session:
        inbound_phone = phone_from_whatsapp_address(From)
        user = session.exec(select(User).where(User.phone == inbound_phone)).first()
        if user is None:
            return Response(content=EMPTY_TWIML, media_type="application/xml")

        result = advance(user, Body)

        for field, value in result.user_updates.items():
            setattr(user, field, value)
        user.state = result.next_state
        user.updated_at = datetime.now(timezone.utc)
        session.add(user)
        session.flush()

        connect_reply = None
        if result.connect_platform is not None and user.id is not None:
            connect_url = create_connect_session(session, user.id, result.connect_platform)
            connect_reply = connect_sms(result.connect_platform, connect_url)

        calibration_run_id = None
        progress_reply = None
        if result.schedule_calibration and user.id is not None:
            calibration_run = create_calibration_run(session, user.id)
            calibration_run_id = calibration_run.id
            progress_reply = f"profile progress: {calibration_progress_url(calibration_run.token)}"

        session.commit()

        user_id = user.id
        phone = user.phone
        replies = list(result.replies)
        if connect_reply:
            replies.insert(0, connect_reply)
        if progress_reply:
            replies.append(progress_reply)
        schedule = result.schedule_calibration

    for reply in replies:
        send_sms(phone, reply)

    if schedule and user_id is not None:
        background_tasks.add_task(run_calibration, user_id, calibration_run_id)

    return Response(content=EMPTY_TWIML, media_type="application/xml")
