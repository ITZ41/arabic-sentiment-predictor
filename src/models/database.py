"""SQLAlchemy 2.0 async models + session management."""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import AsyncGenerator

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship

from configs.settings import settings


class Base(DeclarativeBase):
    pass


class SourceType(str, enum.Enum):
    TWITTER = "twitter"
    REDDIT = "reddit"
    YOUTUBE = "youtube"


class SentimentLabel(str, enum.Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class DialectLabel(str, enum.Enum):
    MSA = "msa"
    GULF = "gulf"
    EGYPTIAN = "egyptian"
    LEVANTINE = "levantine"
    MAGHREBI = "maghrebi"
    UNKNOWN = "unknown"


class RawPost(Base):
    """Raw ingested social media content."""

    __tablename__ = "raw_posts"
    __table_args__ = (
        Index("ix_raw_posts_source_timestamp", "source", "timestamp"),
        Index("ix_raw_posts_dialect", "dialect_label"),
    )

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    external_id = Column(String(64), unique=True, nullable=False, index=True)
    source = Column(Enum(SourceType), nullable=False)
    text = Column(Text, nullable=False)
    timestamp = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    metadata_ = Column("metadata", JSON, default=dict)
    dialect_label = Column(Enum(DialectLabel), default=DialectLabel.UNKNOWN)
    created_at = Column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relationships
    sentiment = relationship("SentimentResult", back_populates="post", uselist=False)


class SentimentResult(Base):
    """Model prediction per post."""

    __tablename__ = "sentiment_results"
    __table_args__ = (
        Index("ix_sentiment_label_confidence", "label", "confidence"),
    )

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    post_id = Column(BigInteger, ForeignKey("raw_posts.id"), unique=True, nullable=False)
    label = Column(Enum(SentimentLabel), nullable=False)
    confidence = Column(Float, nullable=False)
    positive_score = Column(Float, default=0.0)
    negative_score = Column(Float, default=0.0)
    neutral_score = Column(Float, default=0.0)
    model_version = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    post = relationship("RawPost", back_populates="sentiment")


class TrendAggregation(Base):
    """Pre-computed sentiment aggregates per topic/period."""

    __tablename__ = "trend_aggregations"
    __table_args__ = (
        Index("ix_trend_topic_period", "topic", "period_start", "granularity"),
    )

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    topic = Column(String(256), nullable=False)
    period_start = Column(DateTime(timezone=True), nullable=False)
    period_end = Column(DateTime(timezone=True), nullable=False)
    granularity = Column(String(8), nullable=False)  # hourly | daily
    positive_count = Column(Integer, default=0)
    negative_count = Column(Integer, default=0)
    neutral_count = Column(Integer, default=0)
    avg_confidence = Column(Float, default=0.0)
    avg_sentiment_score = Column(Float, default=0.0)  # -1 to 1
    post_volume = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class SentimentShiftAlert(Base):
    """Detected sentiment spike/shift events."""

    __tablename__ = "sentiment_shift_alerts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    topic = Column(String(256), nullable=False)
    detected_at = Column(DateTime(timezone=True), nullable=False)
    z_score = Column(Float, nullable=False)
    direction = Column(String(8), nullable=False)  # positive | negative
    window_start = Column(DateTime(timezone=True), nullable=False)
    window_end = Column(DateTime(timezone=True), nullable=False)
    baseline_avg = Column(Float, nullable=False)
    current_avg = Column(Float, nullable=False)
    notified = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# --- Engine / Session ---

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    pool_size=20,
    max_overflow=10,
)

async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for async DB sessions."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Create all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
