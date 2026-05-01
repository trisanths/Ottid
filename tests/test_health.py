def test_healthz_reports_database_ok(client):
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["database"] is True


def test_readyz_requires_social_provider_configuration(client):
    response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["providers"] == {
        "pinterest": False,
        "x": False,
        "reddit": False,
    }


def test_readyz_passes_when_required_configuration_exists(client, monkeypatch):
    monkeypatch.setenv("PINTEREST_CLIENT_ID", "pin")
    monkeypatch.setenv("PINTEREST_CLIENT_SECRET", "secret")
    monkeypatch.setenv("X_CLIENT_ID", "x")
    monkeypatch.setenv("REDDIT_CLIENT_ID", "reddit")

    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
