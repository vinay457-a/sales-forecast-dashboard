import pandas as pd

def preprocess_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare Walmart sales data for forecasting.
    
    Args:
        df (pd.DataFrame): Raw Walmart sales dataset.
    
    Returns:
        pd.DataFrame: Preprocessed dataset with extra features.
    """
    # Ensure date column is datetime
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)


    # Sort by date
    df = df.sort_values("Date")

    # Add time-based features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week
    df["DayOfWeek"] = df["Date"].dt.dayofweek  # 0 = Monday, 6 = Sunday
    df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)

    # Handle missing values (fill with 0 for now)
    df = df.fillna(0)

    return df


if __name__ == "__main__":
    from data_loader import load_sales_data

    # Load raw data
    raw_df = load_sales_data("data/Walmart.csv")

    # Preprocess
    clean_df = preprocess_sales_data(raw_df)

    print("✅ Feature engineering complete!")
    print(clean_df.head())

