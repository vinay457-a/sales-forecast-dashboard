
import pandas as pd

def load_sales_data(file_path: str = "data/Walmart.csv") -> pd.DataFrame:
    df = pd.read_csv(file_path, parse_dates=["Date"])
    return df

if __name__ == "__main__":
    sales_df = load_sales_data()
    print("✅ Data loaded successfully!")
    print(sales_df.head())
