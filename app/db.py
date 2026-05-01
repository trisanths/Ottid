from collections.abc import Iterator
from contextlib import contextmanager

from sqlmodel import Session, SQLModel, create_engine, select

from app.config import get_settings


def make_engine(database_url: str | None = None):
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = make_engine()
    return _engine


def init_db() -> None:
    SQLModel.metadata.create_all(get_engine())
    _recover_stuck_calibrations()


def _recover_stuck_calibrations() -> None:
    """Mark any in-flight calibrations as failed on startup — their background
    tasks died with the previous process and won't resume."""
    from datetime import datetime, timezone

    from app.models import CalibrationRun

    active_states = {"queued", "collecting", "embedding", "fusing", "synthesizing", "analyzing"}
    with Session(get_engine()) as session:
        stuck = session.exec(
            select(CalibrationRun).where(CalibrationRun.status.in_(active_states))
        ).all()
        for run in stuck:
            run.status = "failed"
            run.error = "Server restarted while calibrating. Please re-run signup to retry."
            run.updated_at = datetime.now(timezone.utc)
            session.add(run)
        session.commit()


@contextmanager
def session_scope() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session
