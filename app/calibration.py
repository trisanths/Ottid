import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from secrets import token_urlsafe

from sqlmodel import Session, select

from app.appearance_profiler import build_appearance_profile
from app.config import get_settings
from app.conversation import CALIBRATED_MESSAGE
from app.db import get_engine
from app.models import CalibrationRun, ConvState, SocialItem, User
from app.profile_synthesis import synthesize
from app.signal_fusion import fuse_signals
from app.social_ingest import collect_social_data_for_user
from app.text_analyzer import analyze_text
from app.twilio_client import send_sms

logger = logging.getLogger(__name__)

CALIBRATION_FAILED_MESSAGE = (
    "profile calibration hit a snag, but your saved profile data is safe. "
    "we're looking into it."
)

# Keys used to stash intermediate results in profile_json between stages.
# Stripped before writing the final profile.
_CK_APPEARANCE = "_ck_appearance"
_CK_TEXT = "_ck_text"
_CK_FUSED = "_ck_fused"


def create_calibration_run(session: Session, user_id: int) -> CalibrationRun:
    run = CalibrationRun(
        token=token_urlsafe(24),
        user_id=user_id,
        status="queued",
        progress_percent=5,
    )
    session.add(run)
    session.flush()
    return run


def _read_checkpoints(run_id: int | None) -> dict:
    """Return saved intermediate stage results, if any look usable."""
    if run_id is None:
        return {}
    with Session(get_engine()) as session:
        run = session.get(CalibrationRun, run_id)
        if run is None or not run.profile_json or run.profile_json == "{}":
            return {}
        try:
            data = json.loads(run.profile_json)
        except Exception:
            return {}
        ck = {k: data[k] for k in (_CK_APPEARANCE, _CK_TEXT, _CK_FUSED) if k in data}
        if not ck:
            return {}
        # Invalidate checkpoints where both appearance and text came back empty —
        # that means the previous run failed to collect data (e.g. all API calls failed).
        appearance = ck.get(_CK_APPEARANCE, {})
        text = ck.get(_CK_TEXT, {})
        if (appearance.get("item_count", 0) == 0
                and not text.get("entity_graph")
                and not text.get("communication_fingerprint")):
            logger.info("Discarding empty checkpoints — will re-run analysis stages")
            return {}
        return ck


def _save_checkpoints(run_id: int | None, checkpoints: dict) -> None:
    """Merge checkpoint data into profile_json so a resume can skip these stages."""
    if run_id is None:
        return
    with Session(get_engine()) as session:
        run = session.get(CalibrationRun, run_id)
        if run is None:
            return
        try:
            existing = json.loads(run.profile_json) if run.profile_json else {}
        except Exception:
            existing = {}
        existing.update(checkpoints)
        run.profile_json = json.dumps(existing, ensure_ascii=True, separators=(",", ":"))
        run.updated_at = datetime.now(timezone.utc)
        session.add(run)
        session.commit()


async def run_calibration(user_id: int, run_id: int | None = None) -> None:
    started = time.monotonic()
    checkpoints = _read_checkpoints(run_id)
    resuming = bool(checkpoints)
    logger.info(
        "=== Calibration %s: user=%s run=%s ===",
        "resume" if resuming else "start",
        user_id, run_id,
    )
    try:
        settings = get_settings()

        with Session(get_engine()) as session:
            user = session.get(User, user_id)
            if user is None or user.state != ConvState.CALIBRATING:
                logger.info("Calibration aborted: user not in CALIBRATING state")
                return
            user_name = user.name
            preferred_gender = user.preferred_gender
            phone = user.phone

        # ── Stage 1: collect ──────────────────────────────────────────────
        if not resuming:
            await _mark_run(run_id, status="collecting", progress_percent=10, started=True)
            logger.info("[1/5] Fetching social data from connected accounts...")
            t0 = time.monotonic()
            ingested = await collect_social_data_for_user(user_id, get_engine())
            logger.info("[1/5] Ingested %d items in %.1fs", ingested, time.monotonic() - t0)
        else:
            logger.info("[1/5] SKIP collect (resuming from checkpoint)")
            await _mark_run(run_id, status="collecting", progress_percent=10, started=True)

        with Session(get_engine()) as session:
            items = session.exec(
                select(SocialItem).where(SocialItem.user_id == user_id)
            ).all()

        logger.info("Items in DB: %d (visual: %d, text: %d)",
                    len(items),
                    sum(1 for i in items if i.image_url),
                    sum(1 for i in items if i.text or i.title))

        if not items:
            logger.warning("No items to analyze — finalizing with empty profile")
            await _finalize(user_id, run_id, phone, {
                "version": "synthesis.v3",
                "item_count": 0,
                "profile_card": {"headline": "Not enough data yet", "confidence": 0.0},
            })
            return

        # ── Stage 2: visual + text analysis ──────────────────────────────
        if _CK_APPEARANCE in checkpoints and _CK_TEXT in checkpoints:
            appearance_result = checkpoints[_CK_APPEARANCE]
            text_result = checkpoints[_CK_TEXT]
            logger.info("[2/5] SKIP analyzers (loaded from checkpoint — archetypes: %d, entities: %d)",
                        len(appearance_result.get("archetypes", [])),
                        len(text_result.get("entity_graph", [])))
            await _mark_run(run_id, status="embedding", progress_percent=50)
        else:
            await _mark_run(run_id, status="embedding", progress_percent=25)
            logger.info("[2/5] Running visual + text analyzers concurrently...")
            t0 = time.monotonic()
            appearance_result, text_result = await asyncio.gather(
                build_appearance_profile(list(items), settings),
                analyze_text(list(items), settings),
            )
            logger.info("[2/5] Done in %.1fs (archetypes: %d, entities: %d, topics: %d)",
                        time.monotonic() - t0,
                        len(appearance_result.get("archetypes", [])),
                        len(text_result.get("entity_graph", [])),
                        len(text_result.get("discovered_clusters", [])))
            _save_checkpoints(run_id, {
                _CK_APPEARANCE: appearance_result,
                _CK_TEXT: text_result,
            })

        # ── Stage 3: fuse ─────────────────────────────────────────────────
        if _CK_FUSED in checkpoints:
            fused = checkpoints[_CK_FUSED]
            logger.info("[3/5] SKIP fusion (loaded from checkpoint — entities: %d)",
                        len(fused.get("entity_graph", [])))
            await _mark_run(run_id, status="fusing", progress_percent=76)
        else:
            await _mark_run(run_id, status="fusing", progress_percent=75)
            logger.info("[3/5] Fusing signals...")
            fused = fuse_signals(appearance_result, text_result)
            logger.info("[3/5] Done (entities: %d, contradictions: %d)",
                        len(fused.get("entity_graph", [])), len(fused.get("contradictions", [])))
            _save_checkpoints(run_id, {_CK_FUSED: fused})

        # ── Stage 4: synthesize ───────────────────────────────────────────
        await _mark_run(run_id, status="synthesizing", progress_percent=88)
        logger.info("[4/5] Synthesizing profile card...")
        t0 = time.monotonic()
        profile = await synthesize(
            items=list(items),
            fused=fused,
            user_name=user_name,
            preferred_gender=preferred_gender,
            settings=settings,
        )
        logger.info("[4/5] Done in %.1fs — headline: %r",
                    time.monotonic() - t0,
                    profile.get("profile_card", {}).get("headline", "(none)"))

        # Strip internal checkpoint keys before storing the final profile
        for k in (_CK_APPEARANCE, _CK_TEXT, _CK_FUSED):
            profile.pop(k, None)

        await asyncio.sleep(5)
        logger.info("[5/5] Finalizing...")
        await _finalize(user_id, run_id, phone, profile)
        logger.info("=== Calibration complete: user=%s in %.1fs ===",
                    user_id, time.monotonic() - started)

    except Exception as exc:
        logger.exception("Calibration failed for user=%s: %s", user_id, exc)
        await _mark_failed(run_id, exc)
        phone = _phone_for_user(user_id)
        if phone:
            try:
                send_sms(phone, CALIBRATION_FAILED_MESSAGE)
            except Exception:
                pass


async def _finalize(
    user_id: int,
    run_id: int | None,
    phone: str,
    profile: dict,
) -> None:
    now = datetime.now(timezone.utc)
    with Session(get_engine()) as session:
        user = session.get(User, user_id)
        if user is not None:
            user.state = ConvState.DONE
            user.updated_at = now
            session.add(user)

        if run_id is not None:
            run = session.get(CalibrationRun, run_id)
            if run is not None:
                run.status = "complete"
                run.progress_percent = 100
                run.profile_json = json.dumps(profile, ensure_ascii=True, separators=(",", ":"))
                run.error = None
                run.completed_at = now
                run.updated_at = now
                session.add(run)
        session.commit()

    try:
        send_sms(phone, CALIBRATED_MESSAGE)
    except Exception:
        logger.warning("Could not send calibrated SMS to %s — profile saved and complete", phone)


async def _mark_run(
    run_id: int | None,
    *,
    status: str,
    progress_percent: int,
    started: bool = False,
) -> None:
    if run_id is None:
        return
    with Session(get_engine()) as session:
        run = session.get(CalibrationRun, run_id)
        if run is None:
            return
        run.status = status
        run.progress_percent = progress_percent
        run.error = None
        if started and run.started_at is None:
            run.started_at = datetime.now(timezone.utc)
        run.updated_at = datetime.now(timezone.utc)
        session.add(run)
        session.commit()


async def _mark_failed(run_id: int | None, exc: Exception) -> None:
    if run_id is None:
        return
    with Session(get_engine()) as session:
        run = session.get(CalibrationRun, run_id)
        if run is None:
            return
        run.status = "failed"
        run.error = str(exc)[:500]
        run.updated_at = datetime.now(timezone.utc)
        session.add(run)
        session.commit()


def _phone_for_user(user_id: int) -> str | None:
    with Session(get_engine()) as session:
        user = session.get(User, user_id)
        return user.phone if user is not None else None
