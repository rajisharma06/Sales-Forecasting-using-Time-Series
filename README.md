# Sales-Forecasting-using-Time-Series

Sales forecasting project using time-series techniques and simple ML models.

## Overview
This repository demonstrates two approaches to forecasting monthly sales:
1. **ARIMA (statsmodels)** — classic time-series model.
2. **Random Forest (scikit-learn)** — regression on lag features (machine-learning approach).

The code trains both models on a sample dataset and evaluates using MAE and RMSE.

## Files
- `main.py` — single script that runs data loading, preprocessing, modeling, evaluation, and saves the trained model.
- `data/sales_sample.csv` — sample monthly sales data for demo purposes.
- `models/` — directory where trained models are saved.
- `requirements.txt` — Python dependencies.
- `README.md` — this file.
- `LICENSE`, `.gitignore`

## Quick start
```bash
pip install -r requirements.txt
python main.py
```

## Notes
- Replace `data/sales_sample.csv` with your real dataset (date column named `date`, value column named `sales`).
- The Random Forest approach creates lag features; adjust `n_lags` in `main.py` as needed.
