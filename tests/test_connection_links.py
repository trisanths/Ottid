from urllib.parse import parse_qs, urlparse

from sqlmodel import Session

from app.connection_links import create_connect_session
from app.models import OAuthSession, Platform, User


def test_create_connect_session_persists_state_and_returns_public_link(engine):
    with Session(engine) as session:
        user = User(phone="+15555550100", name="Sam")
        session.add(user)
        session.commit()
        session.refresh(user)

        link = create_connect_session(session, user.id, Platform.PINTEREST)
        session.commit()

        parsed = urlparse(link)
        token = parse_qs(parsed.query)["token"][0]
        oauth_session = session.get(OAuthSession, 1)

    assert link.startswith("https://ottid.test/connect/pinterest")
    assert oauth_session.state == token
    assert oauth_session.platform == Platform.PINTEREST


def test_unconfigured_connect_page_shows_callback(client, engine):
    with Session(engine) as session:
        user = User(phone="+15555550100", name="Sam")
        session.add(user)
        session.commit()
        session.refresh(user)
        link = create_connect_session(session, user.id, Platform.REDDIT)
        session.commit()

    path = urlparse(link).path + "?" + urlparse(link).query
    response = client.get(path)

    assert response.status_code == 200
    assert "Reddit is ready for credentials" in response.text
    assert "/oauth/reddit/callback" in response.text
