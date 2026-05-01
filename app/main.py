import logging

from fastapi import FastAPI

from app.db import init_db
from app.health import router as health_router
from app.oauth import router as oauth_router
from app.sms import router as sms_router
from app.web import router as web_router


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    if not app_logger.handlers:
        app_logger.addHandler(handler)
    app_logger.propagate = False


_configure_logging()


def create_app() -> FastAPI:
    app = FastAPI(title="Ottid")
    init_db()
    app.include_router(health_router)
    app.include_router(web_router)
    app.include_router(oauth_router)
    app.include_router(sms_router)
    return app


app = create_app()
