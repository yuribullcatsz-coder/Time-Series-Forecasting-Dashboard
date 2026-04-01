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
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run forecasting_dashboard.py
   ```

## Testing

Run automated tests with:

```bash
pytest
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
   - Random seed for reproducible synthetic forecasts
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

<img width="1698" height="853" alt="image" src="https://github.com/user-attachments/assets/75f5d6ec-1d6d-4dbe-acc4-9de5502c1872" />

<img width="1719" height="761" alt="image" src="https://github.com/user-attachments/assets/a6e7b24b-5d38-478b-8eed-e41e17dd574d" />

<img width="1106" height="748" alt="image" src="https://github.com/user-attachments/assets/6c6a0cba-853c-42b1-8cd9-0eecef2152d8" />

<img width="1711" height="808" alt="image" src="https://github.com/user-attachments/assets/9023fee7-148c-41be-a30d-1cf1d20ca6c0" />





