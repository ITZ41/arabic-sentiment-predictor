"""Trend detection + Prophet forecasting for Arabic sentiment time series."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from prophet import Prophet

from configs.settings import settings


class TrendDetector:
    """Detect sentiment spikes and forecast trajectories."""

    def __init__(
        self,
        zscore_threshold: float | None = None,
        rolling_window_hours: int | None = None,
    ) -> None:
        self.zscore_threshold = zscore_threshold or settings.spike_zscore_threshold
        self.rolling_window = rolling_window_hours or settings.rolling_window_hours

    def detect_spikes(
        self,
        df: pd.DataFrame,
        value_col: str = "avg_sentiment_score",
        timestamp_col: str = "period_start",
    ) -> list[dict[str, Any]]:
        """
        Detect sentiment spikes using rolling z-score.

        Args:
            df: DataFrame with timestamp and sentiment score columns.
            value_col: Column name for sentiment values.
            timestamp_col: Column name for timestamps.

        Returns:
            List of spike events with z_score, direction, window info.
        """
        if df.empty or len(df) < 3:
            return []

        df = df.sort_values(timestamp_col).copy()

        # Rolling statistics
        rolling = df[value_col].rolling(
            window=min(self.rolling_window, len(df)),
            min_periods=2,
        )
        rolling_mean = rolling.mean()
        rolling_std = rolling.std()

        # Z-score
        df["z_score"] = (df[value_col] - rolling_mean) / rolling_std.replace(0, np.nan)

        # Find spikes
        spikes = df[df["z_score"].abs() > self.zscore_threshold].copy()

        events = []
        for _, row in spikes.iterrows():
            direction = "positive" if row["z_score"] > 0 else "negative"
            window_start = row[timestamp_col] - timedelta(hours=self.rolling_window)
            events.append({
                "topic": row.get("topic", ""),
                "detected_at": row[timestamp_col],
                "z_score": float(row["z_score"]),
                "direction": direction,
                "window_start": window_start,
                "window_end": row[timestamp_col],
                "baseline_avg": float(rolling_mean.loc[row.name]),
                "current_avg": float(row[value_col]),
            })

        if events:
            logger.warning(f"Detected {len(events)} sentiment spike(s)")
        return events

    def forecast_sentiment(
        self,
        df: pd.DataFrame,
        periods: int | None = None,
        timestamp_col: str = "period_start",
        value_col: str = "avg_sentiment_score",
    ) -> pd.DataFrame:
        """
        Forecast sentiment trajectory using Facebook Prophet.

        Args:
            df: Historical data with ds (timestamp) and y (value) columns.
            periods: Number of future periods to forecast.
            timestamp_col: Name of timestamp column.
            value_col: Name of value column.

        Returns:
            DataFrame with forecast, yhat_lower, yhat_upper, trend, changepoints.
        """
        periods = periods or settings.forecast_periods

        # Prophet requires 'ds' and 'y' columns
        prophet_df = df[[timestamp_col, value_col]].rename(
            columns={timestamp_col: "ds", value_col: "y"}
        )

        model = Prophet(
            changepoint_prior_scale=0.05,
            daily_seasonality=True,
            weekly_seasonality=True,
            interval_width=0.95,
        )
        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=periods, freq="D")
        forecast = model.predict(future)

        # Identify changepoints
        changepoints = model.changepoints[
            np.abs(np.diff(forecast["trend"])) > 0.01
        ]

        logger.info(
            f"Forecast complete: {periods} days, {len(changepoints)} changepoints detected"
        )

        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]]

    def aggregate_to_timeseries(
        self,
        records: list[dict[str, Any]],
        topic: str,
        granularity: str = "daily",
    ) -> pd.DataFrame:
        """
        Convert raw sentiment records to time series DataFrame.

        Args:
            records: List of dicts with 'timestamp', 'sentiment_score', 'label'.
            topic: Topic keyword for grouping.
            granularity: 'hourly' or 'daily'.

        """
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)

        freq = "h" if granularity == "hourly" else "D"

        agg = df.resample(freq).agg(
            positive_count=("label", lambda x: (x == "positive").sum()),
            negative_count=("label", lambda x: (x == "negative").sum()),
            neutral_count=("label", lambda x: (x == "neutral").sum()),
            avg_sentiment_score=("sentiment_score", "mean"),
            avg_confidence=("confidence", "mean"),
            post_volume=("label", "count"),
        ).reset_index()

        agg.rename(columns={"timestamp": "period_start"}, inplace=True)
        agg["topic"] = topic
        agg["granularity"] = granularity

        return agg
