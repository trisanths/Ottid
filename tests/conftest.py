from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine


@pytest.fixture(autouse=True)
def default_env(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", "whatsapp:+15555550000")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://ottid.test")
    for key in (
        "PINTEREST_CLIENT_ID",
        "PINTEREST_CLIENT_SECRET",
        "X_CLIENT_ID",
        "X_CLIENT_SECRET",
        "REDDIT_CLIENT_ID",
        "REDDIT_CLIENT_SECRET",
    ):
        monkeypatch.setenv(key, "")


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(eng)
    return eng


@pytest.fixture
def app_with_engine(engine):
    with patch("app.db._engine", engine), patch("app.db.get_engine", return_value=engine):
        from app.main import create_app
        app = create_app()
        yield app


@pytest.fixture
def client(app_with_engine):
    return TestClient(app_with_engine)


@pytest.fixture
def mock_send_sms():
    with patch("app.web.send_sms") as web_send, patch("app.sms.send_sms") as sms_send:
        yield {"web": web_send, "sms": sms_send}


@pytest.fixture(autouse=True)
def mock_signature_validation():
    try:
        import app.sms  # noqa: F401
    except ImportError:
        yield
        return
    with patch("app.sms.validate_signature", return_value=True):
        yield
