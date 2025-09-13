import streamlit as st
import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_sales_data
from src.features import preprocess_sales_data
from src.models import train_prophet_model


# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="AI-Powered Sales Forecasting Dashboard", layout="wide")

st.title("📊 AI-Powered Sales Forecasting Dashboard")

# Sidebar controls

st.sidebar.header("⚙️ Settings")

uploaded_file = st.sidebar.file_uploader("Upload Sales Data (CSV)", type=["csv"])

forecast_periods = st.sidebar.slider("Forecast Weeks", min_value=4, max_value=52, value=12)


# -------------------------------
# Data Loading
# -------------------------------
if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using sample Walmart dataset (upload your own CSV to try with real data).")
    df = load_sales_data("data/Walmart.csv")

# Preprocess
df = preprocess_sales_data(df)

st.subheader("📌 Raw Sales Data Preview")
st.dataframe(df.head())


# -------------------------------
# Forecasting
# -------------------------------
if st.button("Run Forecast"):
    with st.spinner("Training AI model... please wait ⏳"):
        model, forecast = train_prophet_model(df, periods=forecast_periods)

    st.success("✅ Forecasting Complete!")

    # Plot forecast
    fig1 = model.plot(forecast)
    st.pyplot(fig1)

    # Components plot (trend/seasonality)
    fig2 = model.plot_components(forecast)
    st.pyplot(fig2)

    # Show forecasted data
    st.subheader("📈 Forecast Data")
    st.dataframe(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(20))
    

