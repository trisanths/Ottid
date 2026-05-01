from unittest.mock import patch, AsyncMock
import json

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from app.calibration import create_calibration_run, run_calibration
from app.models import ConvState, Platform, SocialItem, User


@pytest.fixture
def engine():
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(eng)
    return eng


def _add_user_with_item(session, engine, phone="+12025550100"):
    u = User(phone=phone, name="Sam", state=ConvState.CALIBRATING)
    session.add(u)
    session.flush()
    session.add(SocialItem(
        user_id=u.id, platform=Platform.X, source_type="liked_post",
        source_id="x1", text="hello world", raw_json="{}",
    ))
    return u


@pytest.mark.asyncio
@patch("app.calibration.send_sms")
@patch("app.calibration.asyncio.sleep")
@patch("app.calibration.collect_social_data_for_user", new_callable=AsyncMock)
@patch("app.calibration.build_appearance_profile", new_callable=AsyncMock)
@patch("app.calibration.analyze_text", new_callable=AsyncMock)
@patch("app.calibration.synthesize", new_callable=AsyncMock)
async def test_run_calibration_sleeps_sends_and_marks_done(
    mock_synthesize, mock_analyze_text, mock_build_appearance,
    mock_collect, mock_sleep, mock_send_sms, engine
):
    async def _noop(_): return None
    mock_sleep.side_effect = _noop
    mock_collect.return_value = 1
    mock_build_appearance.return_value = {"aesthetic_profile": [], "physical_preference_raw": [], "archetypes": [], "item_count": 0, "confidence": 0.0}
    mock_analyze_text.return_value = {"entity_graph": [], "interest_graph": {}, "communication_fingerprint": {}, "relationship_values": {}, "discovered_clusters": [], "life_stage": {}}
    mock_synthesize.return_value = {"version": "synthesis.v3", "profile_card": {"headline": "Test", "confidence": 0.7}}

    with Session(engine) as s:
        u = _add_user_with_item(s, engine)
        s.commit()
        user_id = u.id

    with patch("app.calibration.get_engine", return_value=engine):
        await run_calibration(user_id)

    mock_sleep.assert_awaited_once_with(5)
    mock_send_sms.assert_called_once()
    args, _ = mock_send_sms.call_args
    assert args[0] == "+12025550100"
    assert "calibrated" in args[1]

    with Session(engine) as s:
        u2 = s.get(User, user_id)
        assert u2.state == ConvState.DONE


@pytest.mark.asyncio
@patch("app.calibration.send_sms")
@patch("app.calibration.asyncio.sleep")
@patch("app.calibration.collect_social_data_for_user", new_callable=AsyncMock)
@patch("app.calibration.build_appearance_profile", new_callable=AsyncMock)
@patch("app.calibration.analyze_text", new_callable=AsyncMock)
@patch("app.calibration.synthesize", new_callable=AsyncMock)
async def test_run_calibration_persists_profile_json(
    mock_synthesize, mock_analyze_text, mock_build_appearance,
    mock_collect, mock_sleep, mock_send_sms, engine
):
    async def _noop(_): return None
    mock_sleep.side_effect = _noop
    mock_collect.return_value = 1
    mock_build_appearance.return_value = {"aesthetic_profile": [], "physical_preference_raw": [], "archetypes": [], "item_count": 1, "confidence": 0.8}
    mock_analyze_text.return_value = {"entity_graph": [], "interest_graph": {}, "communication_fingerprint": {}, "relationship_values": {}, "discovered_clusters": [], "life_stage": {}}
    mock_synthesize.return_value = {"version": "synthesis.v3", "profile_card": {"headline": "Thoughtful communicator", "confidence": 0.8}}

    with Session(engine) as s:
        u = _add_user_with_item(s, engine)
        run = create_calibration_run(s, u.id)
        s.commit()
        user_id, run_id = u.id, run.id

    with patch("app.calibration.get_engine", return_value=engine):
        await run_calibration(user_id, run_id)

    with Session(engine) as s:
        run = s.exec(select(type(run)).where(type(run).id == run_id)).one()
        profile = json.loads(run.profile_json)

    assert run.status == "complete"
    assert run.progress_percent == 100
    assert profile["version"] == "synthesis.v3"
    assert profile["profile_card"]["headline"]


@pytest.mark.asyncio
@patch("app.calibration.send_sms")
@patch("app.calibration.asyncio.sleep")
@patch("app.calibration.collect_social_data_for_user", new_callable=AsyncMock)
@patch("app.calibration.build_appearance_profile", new_callable=AsyncMock)
@patch("app.calibration.analyze_text", new_callable=AsyncMock)
@patch("app.calibration.synthesize", new_callable=AsyncMock)
async def test_run_calibration_marks_run_failed_on_error(
    mock_synthesize, mock_analyze_text, mock_build_appearance,
    mock_collect, mock_sleep, mock_send_sms, engine
):
    async def _noop(_): return None
    mock_sleep.side_effect = _noop
    mock_collect.return_value = 1
    mock_build_appearance.side_effect = RuntimeError("boom")

    with Session(engine) as s:
        u = _add_user_with_item(s, engine)
        run = create_calibration_run(s, u.id)
        s.commit()
        user_id, run_id = u.id, run.id

    with patch("app.calibration.get_engine", return_value=engine):
        await run_calibration(user_id, run_id)

    with Session(engine) as s:
        failed = s.exec(select(type(run)).where(type(run).id == run_id)).one()

    assert failed.status == "failed"
    assert "boom" in failed.error
    mock_send_sms.assert_called_once()


@pytest.mark.asyncio
@patch("app.calibration.send_sms")
@patch("app.calibration.asyncio.sleep")
@patch("app.calibration.collect_social_data_for_user", new_callable=AsyncMock)
@patch("app.calibration.build_appearance_profile", new_callable=AsyncMock)
@patch("app.calibration.analyze_text", new_callable=AsyncMock)
@patch("app.calibration.synthesize", new_callable=AsyncMock)
async def test_run_calibration_v3_uses_new_pipeline(
    mock_synthesize, mock_analyze_text, mock_build_appearance,
    mock_collect, mock_sleep, mock_send_sms, engine,
):
    from sqlmodel import Session
    from app.models import PlatformAccount
    from app.calibration import create_calibration_run

    async def _noop(_): return None
    mock_sleep.side_effect = _noop
    mock_collect.return_value = 1
    mock_build_appearance.return_value = {"aesthetic_profile": [], "physical_preference_raw": [], "archetypes": [], "item_count": 0, "confidence": 0.0}
    mock_analyze_text.return_value = {"entity_graph": [], "interest_graph": {}, "communication_fingerprint": {}, "relationship_values": {}, "discovered_clusters": [], "life_stage": {}}
    mock_synthesize.return_value = {"version": "synthesis.v3", "profile_card": {"headline": "Test", "confidence": 0.7}}

    with Session(engine) as s:
        u = _add_user_with_item(s, engine)
        s.add(PlatformAccount(user_id=u.id, platform=Platform.X))
        run = create_calibration_run(s, u.id)
        s.commit()
        user_id, run_id = u.id, run.id

    with patch("app.calibration.get_engine", return_value=engine):
        await run_calibration(user_id, run_id)

    mock_build_appearance.assert_called_once()
    mock_analyze_text.assert_called_once()
    mock_synthesize.assert_called_once()
    mock_send_sms.assert_called_once()

    with Session(engine) as s:
        from app.models import CalibrationRun
        run = s.exec(select(CalibrationRun).where(CalibrationRun.id == run_id)).one()
        assert run.status == "complete"
        assert run.progress_percent == 100
        profile = json.loads(run.profile_json)
        assert profile["version"] == "synthesis.v3"
