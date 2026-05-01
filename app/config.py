from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_from_number: str
    database_url: str = "sqlite:///./ottid.db"
    public_base_url: str
    openai_api_key: str | None = None
    openai_profile_model: str = "gpt-4o"
    openai_extraction_model: str = "gpt-4o-mini"
    openai_profile_timeout_seconds: float = 30.0
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = 256
    openai_vision_model: str = "gpt-4o"
    openai_vision_timeout_seconds: float = 45.0
    vision_max_images_per_calibration: int = 24
    pinterest_client_id: str | None = None
    pinterest_client_secret: str | None = None
    x_client_id: str | None = None
    x_client_secret: str | None = None
    reddit_client_id: str | None = None
    reddit_client_secret: str | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def get_settings() -> Settings:
    return Settings()
