from dataclasses import dataclass, field

from app.models import ConvState, Platform, User
from app.platforms import (
    CONNECT_FLOW,
    PINTEREST_PROMPT,
    REDDIT_PROMPT,
    SAVED_MESSAGE,
    X_PROMPT,
)


WELCOME_TEMPLATE = (
    "hey {name}, thanks for choosing me to help set you up on a date! "
    "lets start off with the basics."
)
GENDER_PROMPT = "preferred gender(s)?"
RETRY_TEMPLATE = "sorry, didn't catch that - {prompt} (yes/no)"
CALIBRATED_MESSAGE = (
    "profile calibrated! ready to start looking for your next date ❤️"
)

YES_TOKENS = {"y", "yes", "yeah", "yep", "sure", "ok", "okay"}
NO_TOKENS = {"n", "no", "nope", "nah", "skip"}


@dataclass
class ConversationResult:
    next_state: ConvState
    replies: list[str] = field(default_factory=list)
    user_updates: dict = field(default_factory=dict)
    schedule_calibration: bool = False
    connect_platform: Platform | None = None


def welcome_messages(name: str) -> list[str]:
    return [WELCOME_TEMPLATE.format(name=name), GENDER_PROMPT]


def parse_yes_no(text: str) -> bool | None:
    norm = text.strip().lower()
    if norm in YES_TOKENS:
        return True
    if norm in NO_TOKENS:
        return False
    return None


def advance(user: User, inbound: str) -> ConversationResult:
    if user.state == ConvState.AWAITING_GENDER:
        gender = inbound.strip()
        first = CONNECT_FLOW[0]
        return ConversationResult(
            next_state=first.state,
            replies=[first.prompt],
            user_updates={"preferred_gender": gender, "awaiting_retry": False},
        )

    for step in CONNECT_FLOW:
        if user.state != step.state:
            continue
        parsed = parse_yes_no(inbound)
        if parsed is None and not user.awaiting_retry:
            return ConversationResult(
                next_state=step.state,
                replies=[RETRY_TEMPLATE.format(prompt=step.prompt)],
                user_updates={"awaiting_retry": True},
            )
        consent_value = bool(parsed) if parsed is not None else False
        updates = {step.consent_field: consent_value, "awaiting_retry": False}
        schedule = step.next_state == ConvState.CALIBRATING
        return ConversationResult(
            next_state=step.next_state,
            replies=[step.next_message],
            user_updates=updates,
            schedule_calibration=schedule,
            connect_platform=step.platform if consent_value else None,
        )

    # CALIBRATING and DONE: ignore all inbound.
    return ConversationResult(next_state=user.state)
