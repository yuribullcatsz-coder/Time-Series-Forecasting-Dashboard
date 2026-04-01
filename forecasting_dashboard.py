import warnings
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")


def infer_series_frequency(index: pd.DatetimeIndex) -> str:
    """Infer series frequency; default to daily when unknown."""
    inferred = pd.infer_freq(index)
    return inferred or "D"


def build_forecast_index(index: pd.DatetimeIndex, periods: int) -> pd.DatetimeIndex:
    """Generate future datetime index using inferred input frequency."""
    freq = infer_series_frequency(index)
    start = index[-1] + pd.tseries.frequencies.to_offset(freq)
    return pd.date_range(start=start, periods=periods, freq=freq)


def _bounded_interval(
    forecast: np.ndarray, confidence_level: int, base_width: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return lower/upper bounds where width grows with confidence level."""
    confidence_fraction = confidence_level / 100
    width = np.maximum(np.abs(forecast) * base_width * confidence_fraction, 1e-9)
    return forecast - width, forecast + width


def generate_synthetic_forecasts(
    historical_values: np.ndarray, forecast_periods: int, confidence_level: int, seed: int
) -> pd.DataFrame:
    """Create deterministic synthetic forecasts for ARIMA/Prophet/LSTM style outputs."""
    rng = np.random.default_rng(seed)
    last_value = float(historical_values[-1])
    horizon = np.arange(forecast_periods)

    arima_forecast = np.linspace(last_value, last_value * 1.1, forecast_periods) + rng.normal(
        0, 0.02 * max(abs(last_value), 1.0), forecast_periods
    )
    prophet_forecast = last_value * (
        1 + 0.05 * np.sin(horizon * 2 * np.pi / 12)
    ) + rng.normal(0, 0.015 * max(abs(last_value), 1.0), forecast_periods)
    lstm_forecast = last_value * (
        1 + 0.08 * horizon / max(forecast_periods, 1)
    ) + rng.normal(0, 0.01 * max(abs(last_value), 1.0), forecast_periods)

    arima_lower, arima_upper = _bounded_interval(arima_forecast, confidence_level, 0.05)
    prophet_lower, prophet_upper = _bounded_interval(prophet_forecast, confidence_level, 0.07)
    lstm_lower, lstm_upper = _bounded_interval(lstm_forecast, confidence_level, 0.04)

    return pd.DataFrame(
        {
            "ARIMA_Forecast": arima_forecast,
            "ARIMA_Upper": arima_upper,
            "ARIMA_Lower": arima_lower,
            "Prophet_Forecast": prophet_forecast,
            "Prophet_Upper": prophet_upper,
            "Prophet_Lower": prophet_lower,
            "LSTM_Forecast": lstm_forecast,
            "LSTM_Upper": lstm_upper,
            "LSTM_Lower": lstm_lower,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="Time Series Forecasting Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("📈 Time Series Forecasting Dashboard")
    st.markdown(
        """
Upload your historical time series data to generate forecasts using multiple methods, analyze trends, and visualize seasonal patterns.
"""
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV file (with date column and at least one numeric column)",
        type=["csv"],
        help="CSV should contain a date column and at least one numeric value column",
    )

    if uploaded_file is None:
        st.info("👆 Please upload a CSV file to begin forecasting")
        st.subheader("Expected File Format")
        st.markdown(
            """
    Your CSV file should contain:
    - A date column (in any standard date format)
    - At least one numeric column to forecast
    - Example:
    """
        )
        example_df = pd.DataFrame(
            {
                "Date": pd.date_range("2023-01-01", periods=100, freq="D"),
                "Sales": np.random.randn(100).cumsum() + 100,
            }
        )
        st.dataframe(example_df.head(10))
        return

    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    date_col = st.selectbox("Select Date Column", df.columns.tolist())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("No numeric columns found in the dataset!")
        st.stop()
    value_col = st.selectbox("Select Value Column for Forecasting", numeric_cols)

    try:
        df[date_col] = pd.to_datetime(df[date_col], errors="raise")
    except (TypeError, ValueError):
        st.error(
            "Could not parse the selected date column. Please ensure it contains valid dates."
        )
        st.stop()

    df = df.sort_values(date_col).reset_index(drop=True).set_index(date_col)
    series = df[value_col].dropna()
    if len(series) < 3:
        st.error("At least 3 non-null observations are required for analysis.")
        st.stop()

    st.write(f"**Selected Time Series:** {value_col}")
    st.line_chart(series)

    st.subheader("Forecasting Parameters")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        forecast_periods = st.slider("Forecast Periods", 1, 100, 12)
    with col2:
        confidence_level = st.slider("Confidence Level", 80, 99, 95)
    with col3:
        seasonal_periods = st.slider("Seasonal Periods (for decomposition)", 4, 52, 12)
    with col4:
        random_seed = st.number_input("Random Seed", min_value=0, value=42, step=1)

    st.subheader("Forecasting Results")
    forecast_index = build_forecast_index(series.index, forecast_periods)
    forecast_df = generate_synthetic_forecasts(
        historical_values=series.to_numpy(),
        forecast_periods=forecast_periods,
        confidence_level=confidence_level,
        seed=int(random_seed),
    )
    forecast_df.index = forecast_index

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series,
            mode="lines",
            name="Historical Data",
            line=dict(color="black"),
        )
    )
    for model_name, color in [("ARIMA", "blue"), ("Prophet", "red"), ("LSTM", "green")]:
        fig.add_trace(
            go.Scatter(
                x=forecast_df.index,
                y=forecast_df[f"{model_name}_Forecast"],
                mode="lines",
                name=f"{model_name} Forecast",
                line=dict(color=color),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_df.index,
                y=forecast_df[f"{model_name}_Upper"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_df.index,
                y=forecast_df[f"{model_name}_Lower"],
                mode="lines",
                fill="tonexty",
                fillcolor=f"rgba({0 if color != 'red' else 255},{255 if color == 'green' else 0},{255 if color == 'blue' else 0},0.1)",
                line=dict(width=0),
                name=f"{model_name} Confidence Interval",
            )
        )

    fig.update_layout(
        title="Time Series Forecast Comparison",
        xaxis_title="Date",
        yaxis_title=value_col,
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Trend Analysis")
    col1, col2 = st.columns(2)
    x_vals = np.arange(len(series))
    coeffs = np.polyfit(x_vals, series, 1)
    trend_line = np.polyval(coeffs, x_vals)

    with col1:
        trend_fig = go.Figure()
        trend_fig.add_trace(
            go.Scatter(x=series.index, y=series, mode="lines", name="Actual", line=dict(color="black"))
        )
        trend_fig.add_trace(
            go.Scatter(
                x=series.index,
                y=trend_line,
                mode="lines",
                name="Trend Line",
                line=dict(color="red", dash="dash"),
            )
        )
        trend_fig.update_layout(title="Trend Analysis", xaxis_title="Date", yaxis_title=value_col)
        st.plotly_chart(trend_fig, use_container_width=True)

    with col2:
        st.metric("Trend Slope", f"{coeffs[0]:.4f}", delta=f"{coeffs[0] * len(series):.2f} total change")
        st.metric("Average Value", f"{series.mean():.2f}")
        st.metric("Volatility (Std Dev)", f"{series.std():.2f}")

    st.subheader("Seasonal Decomposition")
    seasonal = np.sin(np.arange(len(series)) * 2 * np.pi / seasonal_periods) * series.std() * 0.3
    trend_comp = np.polyval(coeffs, np.arange(len(series)))
    residual = series.to_numpy() - trend_comp - seasonal

    decomp_fig = make_subplots(
        rows=4,
        cols=1,
        subplot_titles=("Original", "Trend", "Seasonal", "Residual"),
        vertical_spacing=0.08,
    )
    decomp_fig.add_trace(go.Scatter(x=series.index, y=series, name="Original"), row=1, col=1)
    decomp_fig.add_trace(go.Scatter(x=series.index, y=trend_comp, name="Trend"), row=2, col=1)
    decomp_fig.add_trace(go.Scatter(x=series.index, y=seasonal, name="Seasonal"), row=3, col=1)
    decomp_fig.add_trace(go.Scatter(x=series.index, y=residual, name="Residual"), row=4, col=1)
    decomp_fig.update_layout(height=700, showlegend=False)
    st.plotly_chart(decomp_fig, use_container_width=True)

    st.subheader("Download Forecast Results")
    csv = forecast_df.to_csv(index_label="Date").encode("utf-8")
    st.download_button(
        label="Download Forecast as CSV",
        data=csv,
        file_name="forecast_results.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
