import numpy as np
import pandas as pd

from forecasting_dashboard import (
    _bounded_interval,
    build_forecast_index,
    generate_synthetic_forecasts,
    infer_series_frequency,
)


def test_infer_series_frequency_defaults_to_daily_when_unknown():
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-08")]
    )
    assert infer_series_frequency(idx) == "D"


def test_build_forecast_index_respects_monthly_frequency():
    idx = pd.date_range("2025-01-01", periods=3, freq="MS")
    forecast_idx = build_forecast_index(idx, periods=2)
    expected = pd.DatetimeIndex([pd.Timestamp("2025-04-01"), pd.Timestamp("2025-05-01")])
    pd.testing.assert_index_equal(forecast_idx, expected)


def test_bounded_interval_grows_with_confidence_level():
    forecast = np.array([100.0, 110.0, 120.0])
    lower_80, upper_80 = _bounded_interval(forecast, confidence_level=80, base_width=0.05)
    lower_95, upper_95 = _bounded_interval(forecast, confidence_level=95, base_width=0.05)
    assert np.all((upper_95 - lower_95) > (upper_80 - lower_80))


def test_generate_synthetic_forecasts_is_deterministic_for_same_seed():
    values = np.array([100.0, 101.0, 103.0, 104.0])
    a = generate_synthetic_forecasts(values, forecast_periods=6, confidence_level=95, seed=42)
    b = generate_synthetic_forecasts(values, forecast_periods=6, confidence_level=95, seed=42)
    pd.testing.assert_frame_equal(a, b)
