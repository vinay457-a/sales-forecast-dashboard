import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

def train_prophet_model(df: pd.DataFrame, periods: int = 30):
    """
    Train a Prophet forecasting model on Walmart sales data.

    Args:
        df (pd.DataFrame): Preprocessed sales data (must include Date & Weekly_Sales).
        periods (int): Number of future days to forecast.

    Returns:
        model (Prophet): Trained Prophet model.
        forecast (pd.DataFrame): Forecasted sales.
    """
    # Prophet needs columns "ds" (date) and "y" (target)
    prophet_df = df.rename(columns={"Date": "ds", "Weekly_Sales": "y"})[["ds", "y"]]

    # Initialize Prophet
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.fit(prophet_df)

    # Future dataframe
    future = model.make_future_dataframe(periods=periods, freq="W")  # W = weekly forecast
    forecast = model.predict(future)

    return model, forecast


if __name__ == "__main__":
    from data_loader import load_sales_data
    from features import preprocess_sales_data

    # Load + preprocess data
    raw_df = load_sales_data("data/Walmart.csv")
    clean_df = preprocess_sales_data(raw_df)

    # Train Prophet
    model, forecast = train_prophet_model(clean_df, periods=20)

    print("✅ Forecasting complete!")
    print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())

    # Plot results
    fig = model.plot(forecast)
    plt.title("Sales Forecast")
    plt.show()

