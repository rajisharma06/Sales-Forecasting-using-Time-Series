"""
Sales Forecasting — Time Series Demo
- Loads data/data/sales_sample.csv (date, sales)
- Trains ARIMA model (statsmodels) and RandomForest on lag features
- Evaluates using MAE and RMSE
- Saves the Random Forest model to models/rf_model.pkl
"""

import os
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt

DATA_PATH = os.path.join("data", "sales_sample.csv")

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df

def create_lag_features(series, n_lags=3):
    df = pd.DataFrame({"y": series})
    for lag in range(1, n_lags+1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse

def main():
    df = load_data()
    print("Loaded data:", df.shape)
    print(df.head())

    # --- ARIMA approach ---
    # Train on all but last 6 points, forecast last 6
    train_arima = df["sales"].iloc[:-6]
    test_arima = df["sales"].iloc[-6:]
    try:
        arima_model = ARIMA(train_arima, order=(1,1,1)).fit()
        arima_forecast = arima_model.forecast(steps=len(test_arima))
        mae_arima, rmse_arima = evaluate(test_arima, arima_forecast)
        print(f"ARIMA MAE: {mae_arima:.2f}, RMSE: {rmse_arima:.2f}")
    except Exception as e:
        print("ARIMA failed:", e)
        arima_forecast = [np.nan]*len(test_arima)
        mae_arima = rmse_arima = np.nan

    # --- Random Forest on lag features ---
    n_lags = 3
    lag_df = create_lag_features(df["sales"], n_lags=n_lags)
    X = lag_df[[f"lag_{i}" for i in range(1, n_lags+1)]].values
    y = lag_df["y"].values

    # train-test split: keep last 6 as test (align with ARIMA)
    test_size = 6
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    mae_rf, rmse_rf = evaluate(y_test, y_pred_rf)
    print(f"Random Forest MAE: {mae_rf:.2f}, RMSE: {rmse_rf:.2f}")

    # Save RF model
    os.makedirs("models", exist_ok=True)
    joblib.dump(rf, "models/rf_model.pkl")
    print("Saved Random Forest model to models/rf_model.pkl")

    # --- Plot results ---
    dates = df["date"].iloc[-6:]
    plt.figure(figsize=(8,4))
    plt.plot(dates, test_arima.values if hasattr(test_arima, "values") else test_arima, marker="o", label="Actual")
    if not np.all(np.isnan(arima_forecast)):
        plt.plot(dates, arima_forecast, marker="o", label="ARIMA Forecast")
    plt.plot(dates, y_pred_rf, marker="o", label="RF Forecast")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.title("Forecast vs Actual (last 6 periods)")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
