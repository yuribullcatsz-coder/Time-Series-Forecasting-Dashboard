import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Time Series Forecasting Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("📈 Time Series Forecasting Dashboard")
st.markdown("""
Upload your historical time series data to generate forecasts using multiple methods, analyze trends, and visualize seasonal patterns.
""")

# File upload
uploaded_file = st.file_uploader(
    "Upload your CSV file (with date column and at least one numeric column)",
    type=["csv"],
    help="CSV should contain a date column and at least one numeric value column"
)

if uploaded_file is not None:
    # Read and process data
    df = pd.read_csv(uploaded_file)

    # Display raw data
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    # Date column selection
    date_col = st.selectbox("Select Date Column", df.columns.tolist())

    # Value column selection
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("No numeric columns found in the dataset!")
        st.stop()

    value_col = st.selectbox("Select Value Column for Forecasting", numeric_cols)

    # Process date column
    try:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        df.set_index(date_col, inplace=True)
    except:
        st.error("Could not parse the selected date column. Please ensure it contains valid dates.")
        st.stop()

    # Show processed data
    st.write(f"**Selected Time Series:** {value_col}")
    st.line_chart(df[value_col])

    # Forecasting parameters
    st.subheader("Forecasting Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        forecast_periods = st.slider("Forecast Periods", 1, 100, 12)
    with col2:
        confidence_level = st.slider("Confidence Level", 80, 99, 95)
    with col3:
        seasonal_periods = st.slider("Seasonal Periods (for decomposition)", 4, 52, 12)

    # Generate sample forecasts (in a real app, these would use actual models)
    st.subheader("Forecasting Results")

    # Create forecast dates
    last_date = df.index[-1]
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_periods,
        freq='D'  # Default frequency, adjust based on data
    )

    # Generate synthetic forecasts for demonstration
    historical_values = df[value_col].values
    last_value = historical_values[-1]

    # ARIMA-like forecast (linear trend with noise)
    arima_forecast = np.linspace(
        last_value,
        last_value * 1.1,
        forecast_periods
    ) + np.random.normal(0, 0.02 * last_value, forecast_periods)

    # Prophet-like forecast (with seasonality)
    prophet_forecast = last_value * (
            1 + 0.05 * np.sin(np.arange(forecast_periods) * 2 * np.pi / 12)
    ) + np.random.normal(0, 0.015 * last_value, forecast_periods)

    # LSTM-like forecast (with trend)
    lstm_forecast = last_value * (
            1 + 0.08 * np.arange(forecast_periods) / forecast_periods
    ) + np.random.normal(0, 0.01 * last_value, forecast_periods)

    # Confidence intervals
    confidence_mult = (100 - confidence_level) / 100
    arima_upper = arima_forecast * (1 + 0.05 * confidence_mult)
    arima_lower = arima_forecast * (1 - 0.05 * confidence_mult)

    prophet_upper = prophet_forecast * (1 + 0.07 * confidence_mult)
    prophet_lower = prophet_forecast * (1 - 0.07 * confidence_mult)

    lstm_upper = lstm_forecast * (1 + 0.04 * confidence_mult)
    lstm_lower = lstm_forecast * (1 - 0.04 * confidence_mult)

    # Create forecast dataframe
    forecast_df = pd.DataFrame({
        'Date': forecast_dates,
        'ARIMA_Forecast': arima_forecast,
        'ARIMA_Upper': arima_upper,
        'ARIMA_Lower': arima_lower,
        'Prophet_Forecast': prophet_forecast,
        'Prophet_Upper': prophet_upper,
        'Prophet_Lower': prophet_lower,
        'LSTM_Forecast': lstm_forecast,
        'LSTM_Upper': lstm_upper,
        'LSTM_Lower': lstm_lower
    })
    forecast_df.set_index('Date', inplace=True)

    # Plot forecasts
    fig = go.Figure()

    # Historical data
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[value_col],
        mode='lines',
        name='Historical Data',
        line=dict(color='black')
    ))

    # ARIMA forecast
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['ARIMA_Forecast'],
        mode='lines',
        name='ARIMA Forecast',
        line=dict(color='blue')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['ARIMA_Upper'],
        mode='lines',
        line=dict(width=0),
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['ARIMA_Lower'],
        mode='lines',
        fill='tonexty',
        fillcolor='rgba(0,0,255,0.1)',
        line=dict(width=0),
        name='ARIMA Confidence Interval'
    ))

    # Prophet forecast
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['Prophet_Forecast'],
        mode='lines',
        name='Prophet Forecast',
        line=dict(color='red')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['Prophet_Upper'],
        mode='lines',
        line=dict(width=0),
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['Prophet_Lower'],
        mode='lines',
        fill='tonexty',
        fillcolor='rgba(255,0,0,0.1)',
        line=dict(width=0),
        name='Prophet Confidence Interval'
    ))

    # LSTM forecast
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['LSTM_Forecast'],
        mode='lines',
        name='LSTM Forecast',
        line=dict(color='green')
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['LSTM_Upper'],
        mode='lines',
        line=dict(width=0),
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index,
        y=forecast_df['LSTM_Lower'],
        mode='lines',
        fill='tonexty',
        fillcolor='rgba(0,255,0,0.1)',
        line=dict(width=0),
        name='LSTM Confidence Interval'
    ))

    fig.update_layout(
        title='Time Series Forecast Comparison',
        xaxis_title='Date',
        yaxis_title=value_col,
        hovermode='x unified'
    )

    st.plotly_chart(fig, use_container_width=True)

    # Trend Analysis
    st.subheader("Trend Analysis")
    col1, col2 = st.columns(2)

    with col1:
        # Calculate trend using linear regression
        x_vals = np.arange(len(df))
        coeffs = np.polyfit(x_vals, df[value_col], 1)
        trend_line = np.polyval(coeffs, x_vals)

        trend_fig = go.Figure()
        trend_fig.add_trace(go.Scatter(
            x=df.index,
            y=df[value_col],
            mode='lines',
            name='Actual',
            line=dict(color='black')
        ))
        trend_fig.add_trace(go.Scatter(
            x=df.index,
            y=trend_line,
            mode='lines',
            name='Trend Line',
            line=dict(color='red', dash='dash')
        ))
        trend_fig.update_layout(
            title='Trend Analysis',
            xaxis_title='Date',
            yaxis_title=value_col
        )
        st.plotly_chart(trend_fig, use_container_width=True)

    with col2:
        # Trend metrics
        st.metric(
            label="Trend Slope",
            value=f"{coeffs[0]:.4f}",
            delta=f"{coeffs[0] * len(df):.2f} total change"
        )
        st.metric(
            label="Average Value",
            value=f"{df[value_col].mean():.2f}"
        )
        st.metric(
            label="Volatility (Std Dev)",
            value=f"{df[value_col].std():.2f}"
        )

    # Seasonal Decomposition
    st.subheader("Seasonal Decomposition")

    # Create decomposition components (simplified)
    seasonal = np.sin(np.arange(len(df)) * 2 * np.pi / seasonal_periods) * df[value_col].std() * 0.3
    trend_comp = np.polyval(coeffs, np.arange(len(df)))
    residual = df[value_col] - trend_comp - seasonal

    # Create decomposition plot
    decomp_fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
        vertical_spacing=0.08
    )

    decomp_fig.add_trace(
        go.Scatter(x=df.index, y=df[value_col], name="Original"),
        row=1, col=1
    )
    decomp_fig.add_trace(
        go.Scatter(x=df.index, y=trend_comp, name="Trend"),
        row=2, col=1
    )
    decomp_fig.add_trace(
        go.Scatter(x=df.index, y=seasonal, name="Seasonal"),
        row=3, col=1
    )
    decomp_fig.add_trace(
        go.Scatter(x=df.index, y=residual, name="Residual"),
        row=4, col=1
    )

    decomp_fig.update_layout(height=700, showlegend=False)
    st.plotly_chart(decomp_fig, use_container_width=True)

    # Download forecast results
    st.subheader("Download Forecast Results")
    csv = forecast_df.to_csv().encode('utf-8')
    st.download_button(
        label="Download Forecast as CSV",
        data=csv,
        file_name="forecast_results.csv",
        mime="text/csv"
    )

else:
    st.info("👆 Please upload a CSV file to begin forecasting")

    # Example of expected format
    st.subheader("Expected File Format")
    st.markdown("""
    Your CSV file should contain:
    - A date column (in any standard date format)
    - At least one numeric column to forecast
    - Example:
    """)

    example_df = pd.DataFrame({
        'Date': pd.date_range('2023-01-01', periods=100, freq='D'),
        'Sales': np.random.randn(100).cumsum() + 100
    })
    st.dataframe(example_df.head(10))
