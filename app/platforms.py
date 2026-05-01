from dataclasses import dataclass

from app.models import ConvState, Platform


@dataclass(frozen=True)
class PlatformStep:
    platform: Platform
    state: ConvState
    consent_field: str
    prompt: str
    next_state: ConvState
    next_message: str


PINTEREST_PROMPT = "connect your pinterest?"
X_PROMPT = "connect your x?"
REDDIT_PROMPT = "connect your reddit?"

SAVED_MESSAGE = "your profile has been saved!"

PLATFORM_DISPLAY = {
    Platform.PINTEREST: "Pinterest",
    Platform.X: "X",
    Platform.REDDIT: "Reddit",
}

CONNECT_FLOW = [
    PlatformStep(
        platform=Platform.X,
        state=ConvState.AWAITING_X,
        consent_field="x_consent",
        prompt=X_PROMPT,
        next_state=ConvState.CALIBRATING,
        next_message=SAVED_MESSAGE,
    ),
]


def platform_display(platform: Platform) -> str:
    return PLATFORM_DISPLAY[platform]
