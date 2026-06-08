"""FastAPI route handlers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    AlertResponse,
    AlertSubscribeRequest,
    DialectResponse,
    DialectBreakdown,
    IngestionRequest,
    IngestionResponse,
    SentimentRequest,
    SentimentResponse,
    SentimentSummary,
    TrendQuery,
    TrendResponse,
    TrendPoint,
)
from src.forecasting.trend_detector import TrendDetector
from src.ingestion.pipeline import IngestionPipeline
from src.models.database import (
    DialectLabel,
    RawPost,
    SentimentLabel,
    SentimentResult,
    SentimentShiftAlert,
    SourceType,
    TrendAggregation,
    get_session,
)
from src.models.sentiment_classifier import SentimentClassifier
from src.nlp.dialect_detector import DialectDetector
from src.nlp.preprocessor import ArabicPreprocessor

router = APIRouter()

# --- Lazy singletons ---
_classifier: SentimentClassifier | None = None
_dialect_detector: DialectDetector | None = None
_preprocessor = ArabicPreprocessor()
_trend_detector = TrendDetector()


def get_classifier() -> SentimentClassifier:
    global _classifier
    if _classifier is None:
        _classifier = SentimentClassifier()
        _classifier.load()
    return _classifier


def get_dialect_detector() -> DialectDetector:
    global _dialect_detector
    if _dialect_detector is None:
        _dialect_detector = DialectDetector()
        _dialect_detector.load()
    return _dialect_detector


# --- Sentiment Prediction ---

@router.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest) -> dict[str, Any]:
    """Classify sentiment of Arabic text."""
    classifier = get_classifier()
    result = classifier.predict(request.text)
    return {
        "label": result["label"].value if isinstance(result["label"], SentimentLabel) else result["label"],
        "confidence": result["confidence"],
        "positive_score": result["positive_score"],
        "negative_score": result["negative_score"],
        "neutral_score": result["neutral_score"],
        "model_version": result["model_version"],
    }


@router.post("/predict/batch")
async def predict_batch(requests: list[SentimentRequest]) -> list[dict[str, Any]]:
    """Batch sentiment classification."""
    classifier = get_classifier()
    texts = [r.text for r in requests]
    results = classifier.predict_batch(texts)
    return [
        {
            "label": r["label"].value if isinstance(r["label"], SentimentLabel) else r["label"],
            "confidence": r["confidence"],
            "positive_score": r["positive_score"],
            "negative_score": r["negative_score"],
            "neutral_score": r["neutral_score"],
            "model_version": r["model_version"],
        }
        for r in results
    ]


# --- Trends ---

@router.get("/trends", response_model=TrendResponse)
async def get_trends(
    topic: str = Query(...),
    from_date: datetime | None = Query(None, alias="from"),
    to_date: datetime | None = Query(None, alias="to"),
    granularity: str = Query("daily", pattern="^(hourly|daily)$"),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Get sentiment trend data for a topic."""
    if not from_date:
        from_date = datetime.now(timezone.utc) - timedelta(days=30)
    if not to_date:
        to_date = datetime.now(timezone.utc)

    stmt = (
        select(TrendAggregation)
        .where(
            TrendAggregation.topic == topic,
            TrendAggregation.period_start >= from_date,
            TrendAggregation.period_end <= to_date,
            TrendAggregation.granularity == granularity,
        )
        .order_by(TrendAggregation.period_start)
    )
    result = await session.execute(stmt)
    rows = result.scalars().all()

    data = [
        {
            "period_start": r.period_start,
            "positive_count": r.positive_count,
            "negative_count": r.negative_count,
            "neutral_count": r.neutral_count,
            "avg_sentiment_score": r.avg_sentiment_score,
            "post_volume": r.post_volume,
        }
        for r in rows
    ]

    # Generate forecast if enough data
    forecast = None
    if len(data) >= 7:
        import pandas as pd
        df = pd.DataFrame(data)
        try:
            forecast_df = _trend_detector.forecast_sentiment(df)
            forecast = forecast_df.tail(7).to_dict(orient="records")
        except Exception as e:
            logger.warning(f"Forecast failed: {e}")

    return {
        "topic": topic,
        "granularity": granularity,
        "data": data,
        "forecast": forecast,
    }


# --- Sentiment Summary ---

@router.get("/sentiment/summary")
async def get_sentiment_summary(
    topic: str = Query(...),
    days: int = Query(7, ge=1, le=90),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Get sentiment summary for a topic over N days."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    stmt = (
        select(
            func.count(SentimentResult.id).label("total"),
            func.sum(
                func.case((SentimentResult.label == SentimentLabel.POSITIVE, 1), else_=0)
            ).label("positive"),
            func.sum(
                func.case((SentimentResult.label == SentimentLabel.NEGATIVE, 1), else_=0)
            ).label("negative"),
            func.sum(
                func.case((SentimentResult.label == SentimentLabel.NEUTRAL, 1), else_=0)
            ).label("neutral"),
            func.avg(SentimentResult.confidence).label("avg_confidence"),
        )
        .join(RawPost, RawPost.id == SentimentResult.post_id)
        .where(
            RawPost.text.contains(topic),
            SentimentResult.created_at >= cutoff,
        )
    )
    result = await session.execute(stmt)
    row = result.one()

    total = row.total or 0
    if total == 0:
        raise HTTPException(404, f"No data for topic '{topic}' in last {days} days")

    return {
        "topic": topic,
        "period_start": cutoff,
        "period_end": datetime.now(timezone.utc),
        "total_posts": total,
        "positive_pct": round((row.positive or 0) / total * 100, 1),
        "negative_pct": round((row.negative or 0) / total * 100, 1),
        "neutral_pct": round((row.neutral or 0) / total * 100, 1),
        "avg_confidence": round(float(row.avg_confidence or 0), 3),
    }


# --- Dialect Breakdown ---

@router.get("/dialects/breakdown", response_model=DialectResponse)
async def get_dialect_breakdown(
    topic: str = Query(...),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Get dialect distribution for a topic."""
    stmt = (
        select(
            RawPost.dialect_label,
            func.count(RawPost.id).label("count"),
            func.avg(
                func.case(
                    (SentimentResult.label == SentimentLabel.POSITIVE, 1.0),
                    (SentimentResult.label == SentimentLabel.NEGATIVE, -1.0),
                    else_=0.0,
                )
            ).label("avg_sentiment"),
        )
        .join(SentimentResult, SentimentResult.post_id == RawPost.id)
        .where(RawPost.text.contains(topic))
        .group_by(RawPost.dialect_label)
    )
    result = await session.execute(stmt)
    rows = result.all()

    total = sum(r.count for r in rows) or 1
    breakdowns = [
        {
            "dialect": r.dialect_label.value if r.dialect_label else "unknown",
            "count": r.count,
            "percentage": round(r.count / total * 100, 1),
            "avg_sentiment_score": round(float(r.avg_sentiment or 0), 3),
        }
        for r in rows
    ]

    return {"topic": topic, "total_posts": total, "breakdowns": breakdowns}


# --- Ingestion ---

@router.post("/ingest", response_model=IngestionResponse)
async def trigger_ingestion(request: IngestionRequest) -> dict[str, Any]:
    """Manually trigger data ingestion for a topic."""
    pipeline = IngestionPipeline()
    try:
        results = await pipeline.ingest_topic(
            topic=request.topic,
            twitter_limit=request.twitter_limit,
            reddit_limit=request.reddit_limit,
            youtube_videos=request.youtube_videos,
        )
        return {
            "topic": request.topic,
            "twitter_fetched": results["twitter"],
            "reddit_fetched": results["reddit"],
            "youtube_fetched": results["youtube"],
            "new_posts_stored": results["total"],
            "status": "ok",
        }
    finally:
        await pipeline.close()


# --- Alerts ---

@router.get("/alerts", response_model=list[AlertResponse])
async def get_alerts(
    topic: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    session: AsyncSession = Depends(get_session),
) -> list[dict[str, Any]]:
    """Get recent sentiment shift alerts."""
    stmt = select(SentimentShiftAlert).order_by(
        SentimentShiftAlert.detected_at.desc()
    ).limit(limit)

    if topic:
        stmt = stmt.where(SentimentShiftAlert.topic == topic)

    result = await session.execute(stmt)
    alerts = result.scalars().all()

    return [
        {
            "id": a.id,
            "topic": a.topic,
            "detected_at": a.detected_at,
            "z_score": a.z_score,
            "direction": a.direction,
            "baseline_avg": a.baseline_avg,
            "current_avg": a.current_avg,
        }
        for a in alerts
    ]


@router.post("/alerts/subscribe")
async def subscribe_to_alerts(
    request: AlertSubscribeRequest,
    session: AsyncSession = Depends(get_session),
) -> dict[str, str]:
    """Subscribe to sentiment shift alerts for a topic."""
    # Store subscription (simplified — extend with dedicated Subscription model)
    logger.info(
        f"New alert subscription: topic={request.topic}, "
        f"channel={request.channel}, target={request.target}"
    )
    return {"status": "subscribed", "topic": request.topic}
