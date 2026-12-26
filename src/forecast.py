"""Phase 6 Module A — Night Demand Forecasting (Bonus B2).

Uses cleaned post-launch night delivered orders (56 days: 2026-09-28 to 2026-11-22 IST;
pre-launch zero-service days are excluded). Evaluates Naive, Seasonal Naive (7d),
Holt-Winters Exponential Smoothing, and SARIMA using rolling-origin chronological
backtesting, selects the best model by out-of-sample WAPE, and generates a 28-day
forecast with 80% and 95% prediction intervals.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR

HORIZON_DAYS = 28
SEASONAL_PERIOD = 7
ROLLING_ORIGINS = (35, 42, 49)  # 5, 6, 7 weeks train -> 7-day OOS test each


def load_post_launch_daily_night_demand(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
) -> pd.DataFrame:
    """Load daily post-launch night delivered order counts (All Cities + per city)."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
                order_date,
                city,
                COUNT(*) AS night_orders
            FROM delivered_orders
            WHERE is_post_launch = TRUE
              AND is_night = TRUE
            GROUP BY order_date, city
            ORDER BY order_date, city
            """
        ).fetchdf()
    finally:
        con.close()

    df["order_date"] = pd.to_datetime(df["order_date"])
    full_idx = pd.date_range(df["order_date"].min(), df["order_date"].max(), freq="D")

    frames: list[pd.DataFrame] = []
    # Network total
    net = (
        df.groupby("order_date")["night_orders"]
        .sum()
        .reindex(full_idx, fill_value=0)
        .rename_axis("order_date")
        .reset_index()
    )
    net["series"] = "All Cities"
    frames.append(net)

    # Per-city series
    for city in sorted(df["city"].unique()):
        c_df = (
            df[df["city"] == city]
            .set_index("order_date")["night_orders"]
            .reindex(full_idx, fill_value=0)
            .rename_axis("order_date")
            .reset_index()
        )
        c_df["series"] = city
        frames.append(c_df)

    return pd.concat(frames, ignore_index=True)


def _predict_naive(train: np.ndarray, steps: int) -> np.ndarray:
    return np.full(steps, float(train[-1]), dtype=float)


def _predict_seasonal_naive(train: np.ndarray, steps: int, period: int = SEASONAL_PERIOD) -> np.ndarray:
    last_season = train[-period:]
    reps = int(np.ceil(steps / period))
    return np.tile(last_season, reps)[:steps].astype(float)


def _predict_holt_winters(train: np.ndarray, steps: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train.astype(float),
            trend="add",
            seasonal="add",
            seasonal_periods=SEASONAL_PERIOD,
            initialization_method="estimated",
        ).fit(optimized=True)
        return np.maximum(fit.forecast(steps), 0.0)


def _predict_sarima(train: np.ndarray, steps: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train.astype(float),
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, SEASONAL_PERIOD),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fit = model.fit(disp=False)
        return np.maximum(fit.forecast(steps), 0.0)


MODEL_PREDICTORS = {
    "Naive": _predict_naive,
    "Seasonal Naive (7d)": _predict_seasonal_naive,
    "Holt-Winters": _predict_holt_winters,
    "SARIMA (1,0,1)x(1,0,1,7)": _predict_sarima,
}


def compute_accuracy_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), and MAPE (%) safely."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom_sum = float(np.sum(np.abs(y_true)))
    wape = float(100.0 * np.sum(np.abs(err)) / denom_sum) if denom_sum > 0 else np.nan
    if np.all(y_true > 0):
        mape = float(100.0 * np.mean(np.abs(err) / y_true))
    else:
        mape = np.nan
    return {"mae": mae, "rmse": rmse, "wape_pct": wape, "mape_pct": mape}


def evaluate_models_rolling_origin(series_values: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run rolling-origin chronological backtesting across all candidate models."""
    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_PREDICTORS}
    oof_actuals: list[np.ndarray] = []

    for origin in ROLLING_ORIGINS:
        train = series_values[:origin]
        test = series_values[origin : origin + SEASONAL_PERIOD]
        oof_actuals.append(test)
        for name, fn in MODEL_PREDICTORS.items():
            try:
                pred = fn(train, len(test))
            except Exception:
                pred = _predict_seasonal_naive(train, len(test))
            oof_preds[name].append(pred)

    y_all = np.concatenate(oof_actuals)
    rows: list[dict[str, Any]] = []
    residuals_by_model: dict[str, np.ndarray] = {}

    for name in MODEL_PREDICTORS:
        yhat_all = np.concatenate(oof_preds[name])
        metrics = compute_accuracy_metrics(y_all, yhat_all)
        residuals_by_model[name] = y_all - yhat_all
        rows.append(
            {
                "model": name,
                "backtest_days": len(y_all),
                **metrics,
            }
        )

    comp_df = pd.DataFrame(rows).sort_values(["wape_pct", "rmse"]).reset_index(drop=True)
    comp_df["is_selected"] = False
    comp_df.loc[0, "is_selected"] = True
    return comp_df, residuals_by_model


def generate_28_day_forecast(
    daily_df: pd.DataFrame, horizon: int = HORIZON_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest, select best model, and forecast next 28 days for All Cities + each city."""
    all_comp: list[pd.DataFrame] = []
    all_forecasts: list[pd.DataFrame] = []

    for series_name, grp in daily_df.groupby("series"):
        grp = grp.sort_values("order_date").reset_index(drop=True)
        y = grp["night_orders"].to_numpy(dtype=float)
        last_date = grp["order_date"].max()

        comp_df, res_map = evaluate_models_rolling_origin(y)
        comp_df.insert(0, "series", series_name)
        all_comp.append(comp_df)

        best_model = str(comp_df.loc[0, "model"])
        pred_fn = MODEL_PREDICTORS[best_model]
        point_fc = pred_fn(y, horizon)

        # Out-of-sample residual std scaled gently with horizon week
        res_std = float(np.std(res_map[best_model], ddof=1))
        h_steps = np.arange(1, horizon + 1, dtype=float)
        scale = np.sqrt(1.0 + (h_steps - 1.0) / SEASONAL_PERIOD)
        sigma_h = res_std * scale

        fc_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        fc_weeks = ((h_steps - 1) // 7).astype(int) + 17  # Weeks 17-20

        all_forecasts.append(
            pd.DataFrame(
                {
                    "series": series_name,
                    "forecast_date": fc_dates.date,
                    "horizon_day": h_steps.astype(int),
                    "forecast_week": fc_weeks,
                    "model_used": best_model,
                    "predicted_orders": np.round(point_fc, 2),
                    "lower_80": np.round(np.maximum(point_fc - 1.2816 * sigma_h, 0.0), 2),
                    "upper_80": np.round(point_fc + 1.2816 * sigma_h, 2),
                    "lower_95": np.round(np.maximum(point_fc - 1.9600 * sigma_h, 0.0), 2),
                    "upper_95": np.round(point_fc + 1.9600 * sigma_h, 2),
                }
            )
        )

    return pd.concat(all_comp, ignore_index=True), pd.concat(all_forecasts, ignore_index=True)


def main(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run demand forecasting pipeline and export Phase 6 Module A reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    daily_df = load_post_launch_daily_night_demand(db_path=db_path)
    comp_df, fc_df = generate_28_day_forecast(daily_df)

    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    fc_df.to_csv(reports_dir / "forecast_results.csv", index=False)

    net_comp = comp_df[comp_df["series"] == "All Cities"]
    net_fc = fc_df[fc_df["series"] == "All Cities"]
    wk_summary = (
        net_fc.groupby("forecast_week", as_index=False)
        .agg(
            predicted_orders=("predicted_orders", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
        )
    )

    lines = [
        "# Demand Forecasting Methodology & Results (Bonus B2)",
        "",
        "## 1. Data Preparation",
        "",
        "- **Training window**: 56 post-launch days (`2026-09-28` to `2026-11-22` IST) of cleaned delivered night orders (00:00–03:59 IST).",
        "- **Pre-launch exclusion**: Weeks 1–8 (`2026-08-03` to `2026-09-27`) had zero night service by design and are excluded so they are not treated as zero-demand observations.",
        "",
        "## 2. Rolling-Origin Model Comparison (All Cities, 21 OOS Days across Weeks 14–16)",
        "",
        "| Model | MAE | RMSE | WAPE % | MAPE % | Selected |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for _, r in net_comp.iterrows():
        lines.append(
            f"| {r['model']} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['wape_pct']:.2f}% | {r['mape_pct']:.2f}% | {'Yes' if r['is_selected'] else 'No'} |"
        )

    lines.extend(
        [
            "",
            "## 3. Four-Week Forecast Summary (All Cities, Weeks 17–20)",
            "",
            "| Forecast Week | Predicted Night Orders | Heuristic 95% Lower | Heuristic 95% Upper |",
            "|---:|---:|---:|---:|",
        ]
    )
    for _, r in wk_summary.iterrows():
        lines.append(
            f"| Week {int(r['forecast_week'])} | {r['predicted_orders']:,.0f} | {r['lower_95']:,.0f} | {r['upper_95']:,.0f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Limitations & Uncertainty",
            "",
            "- Only **8 weeks (56 days)** of post-launch history exist; monthly/annual seasonality cannot be estimated.",
            "- Prediction intervals are derived from empirical out-of-sample backtest residuals scaled by $\\sqrt{1 + (h-1)/7}$, assuming stable promotional policy. Weekly and 28-day bounds sum daily bounds; they are heuristic uncertainty ranges, not calibrated aggregate 95% prediction intervals.",
            "- Changes to pricing or store hours may shift demand outside these historical-policy ranges.",
        ]
    )
    (reports_dir / "forecast_methodology.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Demand forecasting completed successfully.")


if __name__ == "__main__":
    main()
