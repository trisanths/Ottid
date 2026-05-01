import httpx

from app.http_utils import request_with_retries


def test_request_with_retries_retries_429(monkeypatch):
    calls = {"count": 0}

    def handler(request):
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr("app.http_utils.time.sleep", lambda _: None)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        response = request_with_retries(client, "GET", "https://api.example.test")

    assert response.status_code == 200
    assert calls["count"] == 2
