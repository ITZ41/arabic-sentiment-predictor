"""Pydantic v2 schemas for API request/response validation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# --- Sentiment ---

class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Arabic text to classify")
    dialect: str | None = Field(None, description="Optional dialect hint")

    @field_validator("text")
    @classmethod
    def must_contain_arabic(cls, v: str) -> str:
        if not any("؀" <= c <= "ۿ" for c in v):
            raise ValueError("Text must contain Arabic characters")
        return v


class SentimentResponse(BaseModel):
    label: str
    confidence: float
    positive_score: float
    negative_score: float
    neutral_score: float
    model_version: str


# --- Trends ---

class TrendQuery(BaseModel):
    topic: str = Field(..., min_length=1, max_length=256)
    from_date: datetime | None = Field(None, alias="from")
    to_date: datetime | None = Field(None, alias="to")
    granularity: str = Field("daily", pattern="^(hourly|daily)$")


class TrendPoint(BaseModel):
    period_start: datetime
    positive_count: int
    negative_count: int
    neutral_count: int
    avg_sentiment_score: float
    post_volume: int


class TrendResponse(BaseModel):
    topic: str
    granularity: str
    data: list[TrendPoint]
    forecast: list[dict[str, Any]] | None = None


# --- Sentiment Summary ---

class SentimentSummary(BaseModel):
    topic: str
    period_start: datetime
    period_end: datetime
    total_posts: int
    positive_pct: float
    negative_pct: float
    neutral_pct: float
    avg_confidence: float
    top_positive: list[str] = []
    top_negative: list[str] = []


# --- Dialect Breakdown ---

class DialectBreakdown(BaseModel):
    dialect: str
    count: int
    percentage: float
    avg_sentiment_score: float


class DialectResponse(BaseModel):
    topic: str
    total_posts: int
    breakdowns: list[DialectBreakdown]


# --- Alerts ---

class AlertSubscribeRequest(BaseModel):
    topic: str
    channel: str = Field(..., pattern="^(email|webhook)$")
    target: str  # email address or webhook URL
    min_zscore: float = Field(2.5, ge=1.0, le=5.0)


class AlertResponse(BaseModel):
    id: int
    topic: str
    detected_at: datetime
    z_score: float
    direction: str
    baseline_avg: float
    current_avg: float


# --- Ingestion ---

class IngestionRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=256)
    twitter_limit: int = Field(100, ge=1, le=100)
    reddit_limit: int = Field(50, ge=1, le=100)
    youtube_videos: int = Field(5, ge=1, le=20)


class IngestionResponse(BaseModel):
    topic: str
    twitter_fetched: int
    reddit_fetched: int
    youtube_fetched: int
    new_posts_stored: int
    status: str = "ok"
