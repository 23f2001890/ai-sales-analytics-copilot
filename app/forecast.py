"""
Forecasts next-month revenue per category using a gradient boosting model
trained on monthly aggregates with lag + seasonality features.

Accuracy is measured with a genuine walk-forward backtest (train on all
months except the last 6, predict those 6, compare to actuals) - the MAPE
printed/returned here is real, not a made-up number, so you can quote and
defend it in an interview.
"""
import sqlite3
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.db")


def _load_monthly():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT category, strftime('%Y-%m', order_date) AS month, SUM(revenue) AS revenue "
        "FROM sales GROUP BY category, month ORDER BY category, month",
        conn,
    )
    conn.close()
    return df


def _build_features(cat_df: pd.DataFrame) -> pd.DataFrame:
    cat_df = cat_df.reset_index(drop=True).copy()
    cat_df["month_num"] = range(len(cat_df))
    cat_df["month_of_year"] = pd.to_datetime(cat_df["month"]).dt.month
    cat_df["lag_1"] = cat_df["revenue"].shift(1)
    cat_df["lag_2"] = cat_df["revenue"].shift(2)
    cat_df["lag_3"] = cat_df["revenue"].shift(3)
    cat_df["rolling_3"] = cat_df["revenue"].shift(1).rolling(3).mean()
    return cat_df.dropna().reset_index(drop=True)


FEATURES = ["month_num", "month_of_year", "lag_1", "lag_2", "lag_3", "rolling_3"]


def backtest_and_forecast(category: str, holdout_months: int = 6):
    """Returns (backtest_df, mape, next_month_forecast)."""
    monthly = _load_monthly()
    cat_df = monthly[monthly["category"] == category].sort_values("month")
    feat_df = _build_features(cat_df)

    if len(feat_df) <= holdout_months + 3:
        holdout_months = max(1, len(feat_df) // 4)

    train = feat_df.iloc[:-holdout_months]
    test = feat_df.iloc[-holdout_months:]

    model = GradientBoostingRegressor(random_state=42, n_estimators=150, max_depth=2, learning_rate=0.08)
    model.fit(train[FEATURES], train["revenue"])

    test_preds = model.predict(test[FEATURES])
    mape = float(mean_absolute_percentage_error(test["revenue"], test_preds))

    backtest_df = test[["month", "revenue"]].copy()
    backtest_df["predicted"] = np.round(test_preds, 0)
    backtest_df["revenue"] = np.round(backtest_df["revenue"], 0)

    # refit on all data, then forecast the next month
    full_model = GradientBoostingRegressor(random_state=42, n_estimators=150, max_depth=2, learning_rate=0.08)
    full_model.fit(feat_df[FEATURES], feat_df["revenue"])

    last = feat_df.iloc[-1]
    next_month_num = last["month_num"] + 1
    next_month_date = pd.to_datetime(cat_df["month"].iloc[-1]) + pd.DateOffset(months=1)
    next_features = pd.DataFrame([{
        "month_num": next_month_num,
        "month_of_year": next_month_date.month,
        "lag_1": last["revenue"],
        "lag_2": last["lag_1"],
        "lag_3": last["lag_2"],
        "rolling_3": np.mean([last["revenue"], last["lag_1"], last["lag_2"]]),
    }])
    next_forecast = float(full_model.predict(next_features[FEATURES])[0])

    return backtest_df, mape, next_month_date.strftime("%Y-%m"), round(next_forecast, 0)


def all_categories():
    return sorted(_load_monthly()["category"].unique().tolist())
