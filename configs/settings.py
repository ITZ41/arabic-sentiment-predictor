"""Application settings via Pydantic v2 BaseSettings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central config — loads from .env or env vars."""

    # --- App ---
    app_name: str = "Arabic Sentiment Predictor"
    app_version: str = "0.1.0"
    debug: bool = False
    secret_key: str = Field(default="change-me-in-production")

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/arabic_sentiment"
    )
    sync_database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/arabic_sentiment"
    )

    # --- Twitter/X API v2 ---
    twitter_bearer_token: str = ""
    twitter_api_key: str = ""
    twitter_api_secret: str = ""
    twitter_access_token: str = ""
    twitter_access_secret: str = ""

    # --- Reddit (PRAW) ---
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "arabic-sentiment-predictor/0.1.0"

    # --- YouTube Data API ---
    youtube_api_key: str = ""

    # --- Model ---
    sentiment_model_path: str = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
    dialect_model_path: str = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
    confidence_threshold: float = 0.72
    batch_size: int = 32
    device: str = "auto"  # auto | cuda | cpu

    # --- Trend Detection ---
    spike_zscore_threshold: float = 2.5
    rolling_window_hours: int = 48
    forecast_periods: int = 7  # days

    # --- Alerts ---
    alert_email_smtp_host: str = ""
    alert_email_smtp_port: int = 587
    alert_email_from: str = ""
    alert_email_password: str = ""
    alert_webhook_url: str = ""

    # --- Ingestion ---
    ingestion_interval_minutes: int = 60
    max_tweets_per_fetch: int = 100
    default_track_keywords: list[str] = ["السعودية", "مصر", "الخليج", "العربية"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
