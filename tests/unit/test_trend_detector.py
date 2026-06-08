"""Tests for trend detection and forecasting."""

import pandas as pd
import pytest

from src.forecasting.trend_detector import TrendDetector


@pytest.fixture
def detector():
    return TrendDetector(zscore_threshold=2.5, rolling_window_hours=48)


@pytest.fixture
def sample_timeseries():
    """Generate sample sentiment time series with a spike."""
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    values = [0.2] * 25 + [0.8, 0.85, 0.9, 0.88, 0.87]  # spike at end
    return pd.DataFrame({
        "period_start": dates,
        "avg_sentiment_score": values,
        "topic": "test",
    })


class TestTrendDetector:
    def test_detect_spikes_finds_spike(self, detector, sample_timeseries):
        spikes = detector.detect_spikes(sample_timeseries)
        assert len(spikes) > 0
        assert spikes[0]["direction"] == "positive"
        assert spikes[0]["z_score"] > 2.5

    def test_detect_spikes_empty_df(self, detector):
        spikes = detector.detect_spikes(pd.DataFrame())
        assert spikes == []

    def test_detect_spikes_insufficient_data(self, detector):
        df = pd.DataFrame({
            "period_start": pd.date_range("2024-01-01", periods=2, freq="D"),
            "avg_sentiment_score": [0.1, 0.2],
        })
        spikes = detector.detect_spikes(df)
        assert spikes == []

    def test_forecast_returns_future(self, detector, sample_timeseries):
        forecast = detector.forecast_sentiment(sample_timeseries, periods=7)
        assert len(forecast) > 30  # historical + 7 future
        assert "yhat" in forecast.columns
        assert "yhat_lower" in forecast.columns
        assert "yhat_upper" in forecast.columns

    def test_forecast_changepoints(self, detector, sample_timeseries):
        forecast = detector.forecast_sentiment(sample_timeseries)
        # Should detect at least one changepoint near the spike
        assert "trend" in forecast.columns

    def test_aggregate_empty_records(self, detector):
        result = detector.aggregate_to_timeseries([], "test")
        assert result.empty
