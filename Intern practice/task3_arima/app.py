import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Task 3: ARIMA Forecasting", page_icon="📈", layout="wide")
st.title("📈 Task 3: Time Series Forecasting with ARIMA")
st.markdown("Interactive ARIMA forecasting on the monthly airline passenger dataset.")

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    raw = sm.datasets.get_rdataset("AirPassengers", "datasets").data
    raw.columns = ["time", "passengers"]
    raw["date"] = pd.date_range(start="1949-01", periods=len(raw), freq="MS")
    return raw.set_index("date")["passengers"]

data = load_data()
log_data = np.log(data)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ ARIMA Parameters")
p = st.sidebar.slider("p (AR order)", 0, 5, 2)
d = st.sidebar.slider("d (Differencing)", 0, 2, 1)
q = st.sidebar.slider("q (MA order)", 0, 5, 2)
forecast_horizon = st.sidebar.slider("Forecast Horizon (months)", 6, 36, 12)
train_size = st.sidebar.slider("Training months", 60, 132, 120)

# ── Historical Data Plot ──────────────────────────────────────────────────────
st.subheader("🛫 Historical Airline Passengers")
fig0, ax0 = plt.subplots(figsize=(12, 3))
ax0.plot(data, color="#3498db", linewidth=1.8)
ax0.set_title("Monthly Airline Passengers (1949–1960)")
ax0.set_ylabel("Passengers")
st.pyplot(fig0)
plt.close()

# ── Train ARIMA ───────────────────────────────────────────────────────────────
st.subheader(f"🔧 ARIMA({p},{d},{q}) Results")
train = log_data[:train_size]
test  = log_data[train_size:]

try:
    with st.spinner("Fitting ARIMA model..."):
        model = ARIMA(train, order=(p, d, q))
        fitted = model.fit()

    # Test forecast
    forecast_log = fitted.forecast(steps=len(test))
    forecast_vals = np.exp(forecast_log)
    test_actual   = np.exp(test)

    mse  = mean_squared_error(test_actual, forecast_vals)
    rmse = np.sqrt(mse)

    col1, col2, col3 = st.columns(3)
    col1.metric("ARIMA Order", f"({p},{d},{q})")
    col2.metric("Test MSE",  f"{mse:.1f}")
    col3.metric("Test RMSE", f"{rmse:.1f} passengers")

    # Forecast vs Actual Plot
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(np.exp(train), label="Training", color="#3498db", linewidth=1.5)
    ax1.plot(test_actual,   label="Actual (Test)", color="#2ecc71", linewidth=1.8)
    ax1.plot(forecast_vals, label=f"Forecast (RMSE={rmse:.1f})",
             color="#e74c3c", linewidth=1.8, linestyle="--")
    ax1.set_title(f"ARIMA({p},{d},{q}) — Test Forecast")
    ax1.set_ylabel("Passengers")
    ax1.legend()
    st.pyplot(fig1)
    plt.close()

    # Future forecast
    st.subheader(f"🔭 Future Forecast (+{forecast_horizon} months)")
    future_model  = ARIMA(log_data, order=(p, d, q))
    future_fitted = future_model.fit()
    future_log    = future_fitted.forecast(steps=forecast_horizon)
    future_vals   = np.exp(future_log)
    future_idx    = pd.date_range(start="1961-01", periods=forecast_horizon, freq="MS")

    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(data,        label="Historical", color="#3498db", linewidth=1.5)
    ax2.plot(future_idx, future_vals, label=f"Future Forecast",
             color="#e74c3c", linewidth=2, linestyle="--", marker="o", markersize=4)
    ax2.set_title(f"ARIMA({p},{d},{q}) — {forecast_horizon}-Month Future Forecast")
    ax2.set_ylabel("Passengers")
    ax2.legend()
    st.pyplot(fig2)
    plt.close()

    # Table
    with st.expander("📋 Forecast Table"):
        forecast_df = pd.DataFrame({
            "Date": future_idx.strftime("%Y-%m"),
            "Forecasted Passengers": future_vals.round(0).astype(int)
        })
        st.dataframe(forecast_df, use_container_width=True)

except Exception as e:
    st.error(f"❌ Model failed to fit: {e}. Try adjusting p, d, q parameters.")

st.markdown("---")
st.caption("Task 3 | ML Internship | ARIMA Time Series Forecasting")
