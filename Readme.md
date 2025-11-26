# Time Series Forecasting Dashboard

A comprehensive Streamlit application for time series forecasting that allows users to upload historical data and generate forecasts using multiple methodologies with visualizations.

## Features

- **Data Upload**: Upload CSV files with date and numeric columns
- **Multiple Forecasting Methods**:
  - ARIMA-style forecasting
  - Prophet-style forecasting
  - LSTM-style forecasting
- **Trend Analysis**: Linear trend calculation with visualization
- **Confidence Intervals**: Adjustable confidence levels for all forecasts
- **Seasonal Decomposition**: Visual breakdown of trend, seasonal, and residual components
- **Interactive Visualizations**: Plotly-based interactive charts
- **Export Functionality**: Download forecast results as CSV

## Requirements

- Python 3.7+
- Streamlit
- Pandas
- NumPy
- Plotly

## Installation

1. Clone or download the repository
2. Install dependencies:
   ```bash
   pip install streamlit pandas numpy plotly
   ```
3. Run the application:
   ```bash
   streamlit run forecasting_dashboard.py
   ```

## Usage

1. Run the application using the command above
2. Upload a CSV file containing:
   - A date column (in any standard date format)
   - At least one numeric column to forecast
3. Select the appropriate date and value columns
4. Adjust forecasting parameters:
   - Number of forecast periods
   - Confidence level
   - Seasonal periods for decomposition
5. View results including:
   - Forecast comparison chart
   - Trend analysis
   - Seasonal decomposition
6. Download forecast results as CSV

Your CSV file should contain:
- A date column (in any standard date format)
- At least one numeric column to forecast

Example:
```
Date,Sales
2023-01-01,100
2023-01-02,105
2023-01-03,98
...
```

## Note

This implementation uses synthetic forecasting methods for demonstration purposes. In a production environment, you would replace these with actual implementations of ARIMA, Prophet, and LSTM models using libraries like `statsmodels`, `fbprophet`, and `tensorflow`.
