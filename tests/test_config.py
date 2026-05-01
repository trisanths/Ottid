import os
from app.config import Settings


def test_settings_loads_from_env(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", "whatsapp:+15555550000")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.com")
    s = Settings()
    assert s.twilio_account_sid == "ACtest"
    assert s.twilio_auth_token == "tok"
    assert s.twilio_from_number == "whatsapp:+15555550000"
    assert s.database_url == "sqlite:///:memory:"
    assert s.public_base_url == "https://example.com"


def test_database_url_default(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    monkeypatch.setenv("TWILIO_FROM_NUMBER", "whatsapp:+15555550000")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.com")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    s = Settings()
    assert s.database_url == "sqlite:///./ottid.db"
