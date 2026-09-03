# Task 3: Time Series Forecasting with ARIMA

## 📌 Overview

This task implements **ARIMA (AutoRegressive Integrated Moving Average)** for time series forecasting. ARIMA is one of the most widely used statistical methods for analyzing and forecasting sequential data. We apply it to the classic monthly airline passenger dataset.

## 📈 Model Details

| Property | Value |
|----------|-------|
| Model | ARIMA |
| Order | (p=2, d=1, q=2) |
| p | AR order — uses past 2 values |
| d | Differencing — 1st order (removes trend) |
| q | MA order — uses past 2 forecast errors |
| Library | `statsmodels` |

## ✈️ Dataset

| Property | Value |
|----------|-------|
| Name | AirPassengers |
| Source | `statsmodels` built-in (`sm.datasets.get_rdataset`) |
| Period | January 1949 – December 1960 |
| Observations | 144 monthly records |
| Train/Test | 120 months / 24 months |

## 📁 Folder Structure

```
task3_arima/
├── task3.ipynb       ← Main Jupyter Notebook
├── app.py            ← Streamlit interactive app
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

## 🔍 What's Covered in the Notebook

1. **Data Collection** — Load AirPassengers from statsmodels
2. **Data Exploration** — Time series plot, trend and seasonality identification
3. **Data Preparation:**
   - Log transformation (stabilize multiplicative variance)
   - ADF (Augmented Dickey-Fuller) test for stationarity
   - First-order differencing to achieve stationarity
4. **Model Selection:**
   - ACF plot → determines MA order (q)
   - PACF plot → determines AR order (p)
5. **Model Fitting** — `ARIMA(train, order=(2,1,2)).fit()`
6. **Model Evaluation** — MSE and RMSE on test set
7. **Forecasting:**
   - 24-month test period forecast vs actual
   - 12-month future forecast (1961)
8. **Visualization** — All forecasts plotted with comparison

## 🧠 ARIMA Component Explanation

| Component | Meaning |
|-----------|---------|
| **AR (p=2)** | Uses last 2 time steps to predict next value |
| **I (d=1)** | 1st differencing applied to make series stationary |
| **MA (q=2)** | Uses last 2 forecast errors to correct prediction |

## 📊 Results

- The ADF test confirms stationarity after log + differencing
- ARIMA(2,1,2) captures the overall trend effectively
- RMSE is approximately 20–30 passengers (on original scale)
- Seasonal patterns are partially captured; SARIMA would handle them better

## 🚀 Setup & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Jupyter Notebook

```bash
jupyter notebook task3.ipynb
```

### Run the Streamlit App

```bash
streamlit run app.py
```

The Streamlit app features:
- Adjustable p, d, q sliders
- Configurable train size and forecast horizon
- Live model refit and forecast plot
- MSE/RMSE metrics display
- Forecast table download

## 📦 Dependencies

```
pandas, numpy, matplotlib, statsmodels, streamlit
```

## 📚 References

- [statsmodels ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html)
- [ARIMA — Wikipedia](https://en.wikipedia.org/wiki/Autoregressive_integrated_moving_average)
- [AirPassengers Dataset](https://www.rdocumentation.org/packages/datasets/versions/3.6.2/topics/AirPassengers)
