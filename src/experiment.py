"""Phase 4 Experiment Analysis for Zippto Night Owl Intelligence.

Performs:
1. Randomization & Sample Ratio Mismatch (SRM) validation + pre-launch balance checks.
2. Intention-to-Treat (ITT) metrics for free_delivery vs control (all assigned users).
3. Statistical tests: two-proportion Z-test, Welch's t-test, and user-level /
   user-clustered bootstrap 95% confidence intervals (reproducible seed=42).
4. Weekly treatment effect (novelty effect) analysis across Weeks 9-16 + Plotly chart.
5. Incremental promotional economics & evidence-based business recommendations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR

RANDOM_SEED = 42
N_BOOTSTRAP = 2000
ALPHA = 0.05


def _bootstrap_diff_ci(
    treat_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute 95% bootstrap CI for (mean(treat) - mean(ctrl)) over independent users."""
    rng = np.random.default_rng(seed)
    n_t = len(treat_vals)
    n_c = len(ctrl_vals)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        t_sample = treat_vals[rng.integers(0, n_t, size=n_t)]
        c_sample = ctrl_vals[rng.integers(0, n_c, size=n_c)]
        diffs[i] = t_sample.mean() - c_sample.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _cluster_ratio_bootstrap_ci(
    treat_num: np.ndarray,
    treat_den: np.ndarray,
    ctrl_num: np.ndarray,
    ctrl_den: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """User-clustered bootstrap 95% CI for difference in ratio metrics (e.g., AOV, refund rate)."""
    rng = np.random.default_rng(seed)
    n_t = len(treat_num)
    n_c = len(ctrl_num)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx_t = rng.integers(0, n_t, size=n_t)
        idx_c = rng.integers(0, n_c, size=n_c)
        r_t = treat_num[idx_t].sum() / max(treat_den[idx_t].sum(), 1e-12)
        r_c = ctrl_num[idx_c].sum() / max(ctrl_den[idx_c].sum(), 1e-12)
        diffs[i] = r_t - r_c
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def load_user_experiment_frame(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    raw_dir: Path = RAW_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Load user-level ITT dataset (all assigned users), weekly panel, and total night store cost."""
    cost_sheet = json.loads((raw_dir / "cost_sheet.json").read_text(encoding="utf-8"))
    gm = float(cost_sheet["gross_margin_on_goods"])
    pkg = float(cost_sheet["packaging_cost_per_order"])

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # Ordered monetary sums make the reductions invariant to physical row order.
        con.execute("SET threads = 1")
        user_df = con.execute(
            f"""
            WITH user_orders AS (
                SELECT
                    o.customer_id,
                    SUM(CASE WHEN NOT o.is_post_launch THEN 1 ELSE 0 END) AS pre_orders,
                    SUM(CASE WHEN NOT o.is_post_launch THEN o.gmv ELSE 0.0 END ORDER BY o.order_id) AS pre_gmv,
                    SUM(CASE WHEN o.is_post_launch THEN 1 ELSE 0 END) AS post_orders,
                    SUM(CASE WHEN o.is_post_launch AND o.is_night THEN 1 ELSE 0 END) AS post_night_orders,
                    SUM(CASE WHEN o.is_post_launch AND NOT o.is_night THEN 1 ELSE 0 END) AS post_day_orders,
                    SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.gmv ELSE 0.0 END ORDER BY o.order_id) AS post_night_gmv,
                    SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.refund_amount ELSE 0.0 END ORDER BY o.order_id) AS post_night_refund,
                    SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.net_gmv ELSE 0.0 END ORDER BY o.order_id) AS post_night_net_gmv,
                    SUM(CASE WHEN o.is_post_launch AND o.is_night THEN o.delivery_fee ELSE 0.0 END ORDER BY o.order_id) AS post_night_delivery_fee,
                    SUM(
                        CASE
                            WHEN o.is_post_launch AND o.is_night
                            THEN ({gm} * (o.gmv - o.discount) + o.delivery_fee - c.rider_cost_per_order - {pkg})
                            ELSE 0.0
                        END ORDER BY o.order_id
                    ) AS post_night_variable_cm
                FROM delivered_orders o
                JOIN cost_rider_by_hour c ON o.order_hour = c.hour
                GROUP BY o.customer_id
            )
            SELECT
                e.customer_id,
                e.experiment_group,
                c.city,
                COALESCE(u.pre_orders, 0) AS pre_orders,
                COALESCE(u.pre_gmv, 0.0) AS pre_gmv,
                COALESCE(u.post_orders, 0) AS post_orders,
                COALESCE(u.post_night_orders, 0) AS post_night_orders,
                COALESCE(u.post_day_orders, 0) AS post_day_orders,
                COALESCE(u.post_night_gmv, 0.0) AS post_night_gmv,
                COALESCE(u.post_night_refund, 0.0) AS post_night_refund,
                COALESCE(u.post_night_net_gmv, 0.0) AS post_night_net_gmv,
                COALESCE(u.post_night_delivery_fee, 0.0) AS post_night_delivery_fee,
                COALESCE(u.post_night_variable_cm, 0.0) AS post_night_variable_cm
            FROM experiment_assignment e
            JOIN customers c ON e.customer_id = c.customer_id
            LEFT JOIN user_orders u ON e.customer_id = u.customer_id
            ORDER BY e.customer_id
            """
        ).fetchdf()

        weekly_user_df = con.execute(
            """
            WITH weeks AS (
                SELECT UNNEST(RANGE(9, 17)) AS order_week
            ),
            user_week_orders AS (
                SELECT
                    customer_id,
                    order_week,
                    COUNT(*) AS night_orders
                FROM delivered_orders
                WHERE is_post_launch = TRUE AND is_night = TRUE
                GROUP BY customer_id, order_week
            )
            SELECT
                e.customer_id,
                e.experiment_group,
                w.order_week,
                COALESCE(u.night_orders, 0) AS night_orders
            FROM experiment_assignment e
            CROSS JOIN weeks w
            LEFT JOIN user_week_orders u
                ON e.customer_id = u.customer_id AND w.order_week = u.order_week
            ORDER BY e.customer_id, w.order_week
            """
        ).fetchdf()

        total_night_store_cost = float(
            con.execute("SELECT SUM(night_store_cost_inr) FROM night_store_calendar").fetchone()[0]
        )
    finally:
        con.close()

    return user_df, weekly_user_df, total_night_store_cost


def run_randomization_checks(user_df: pd.DataFrame) -> pd.DataFrame:
    """Run SRM test and pre-launch baseline balance checks."""
    user_df = user_df.sort_values("customer_id", kind="stable").reset_index(drop=True)
    t_df = user_df[user_df["experiment_group"] == "free_delivery"]
    c_df = user_df[user_df["experiment_group"] == "control"]

    n_t = len(t_df)
    n_c = len(c_df)
    n_total = n_t + n_c

    # 1. Sample Ratio Mismatch (50/50 expected split)
    chi2_srm, p_srm = stats.chisquare([n_t, n_c], f_exp=[n_total / 2.0, n_total / 2.0])

    # 2. Pre-launch conversion rate
    t_pre_conv = (t_df["pre_orders"] > 0).astype(int)
    c_pre_conv = (c_df["pre_orders"] > 0).astype(int)
    z_conv, p_conv = proportions_ztest([t_pre_conv.sum(), c_pre_conv.sum()], [n_t, n_c])

    # 3. Pre-launch orders per user
    t_ord_stat, p_ord = stats.ttest_ind(t_df["pre_orders"], c_df["pre_orders"], equal_var=False)

    # 4. Pre-launch GMV per user
    t_gmv_stat, p_gmv = stats.ttest_ind(t_df["pre_gmv"], c_df["pre_gmv"], equal_var=False)

    # 5. City distribution balance
    ct_city = pd.crosstab(user_df["experiment_group"], user_df["city"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(ct_city)

    rows = [
        {
            "check_name": "Sample Ratio Mismatch (50/50 split)",
            "test_used": "Chi-Square Goodness-of-Fit",
            "free_delivery_value": float(n_t),
            "control_value": float(n_c),
            "statistic": float(chi2_srm),
            "p_value": float(p_srm),
            "balanced_at_alpha_0_05": bool(p_srm >= ALPHA),
        },
        {
            "check_name": "Pre-launch Order Conversion Rate (Weeks 1-8)",
            "test_used": "Two-Proportion Z-test",
            "free_delivery_value": float(t_pre_conv.mean()),
            "control_value": float(c_pre_conv.mean()),
            "statistic": float(z_conv),
            "p_value": float(p_conv),
            "balanced_at_alpha_0_05": bool(p_conv >= ALPHA),
        },
        {
            "check_name": "Pre-launch Orders per User (Weeks 1-8)",
            "test_used": "Welch's t-test",
            "free_delivery_value": float(t_df["pre_orders"].mean()),
            "control_value": float(c_df["pre_orders"].mean()),
            "statistic": float(t_ord_stat),
            "p_value": float(p_ord),
            "balanced_at_alpha_0_05": bool(p_ord >= ALPHA),
        },
        {
            "check_name": "Pre-launch GMV per User (Weeks 1-8)",
            "test_used": "Welch's t-test",
            "free_delivery_value": float(t_df["pre_gmv"].mean()),
            "control_value": float(c_df["pre_gmv"].mean()),
            "statistic": float(t_gmv_stat),
            "p_value": float(p_gmv),
            "balanced_at_alpha_0_05": bool(p_gmv >= ALPHA),
        },
        {
            "check_name": "City Assignment Balance",
            "test_used": "Chi-Square Test of Independence",
            "free_delivery_value": float(n_t),
            "control_value": float(n_c),
            "statistic": float(chi2_city),
            "p_value": float(p_city),
            "balanced_at_alpha_0_05": bool(p_city >= ALPHA),
        },
    ]
    return pd.DataFrame(rows)


def compute_experiment_results(
    user_df: pd.DataFrame, total_night_store_cost: float
) -> pd.DataFrame:
    """Compute ITT metrics, statistical tests, and 95% CIs.

    Canonical user ordering makes seeded bootstrap indices invariant to row order.
    """
    user_df = user_df.sort_values("customer_id", kind="stable").reset_index(drop=True)
    t_df = user_df[user_df["experiment_group"] == "free_delivery"]
    c_df = user_df[user_df["experiment_group"] == "control"]
    n_t, n_c = len(t_df), len(c_df)

    # Allocate shared night store cost equally per assigned user for total CM/user reporting
    fixed_cost_per_user = total_night_store_cost / (n_t + n_c)

    results: list[dict[str, Any]] = []

    def add_prop_metric(name: str, t_bin: np.ndarray, c_bin: np.ndarray) -> None:
        p_t, p_c = float(t_bin.mean()), float(c_bin.mean())
        z_stat, p_val = proportions_ztest([t_bin.sum(), c_bin.sum()], [len(t_bin), len(c_bin)])
        se = np.sqrt(p_t * (1 - p_t) / len(t_bin) + p_c * (1 - p_c) / len(c_bin))
        diff = p_t - p_c
        ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se
        lift = 100.0 * diff / p_c if p_c != 0 else np.nan
        results.append(
            {
                "metric": name,
                "analysis_type": "ITT (All Assigned Users)" if len(t_bin) == n_t else "Conditional (Night Buyers)",
                "test_used": "Two-Proportion Z-test",
                "free_delivery": p_t,
                "control": p_c,
                "abs_diff": diff,
                "pct_lift": lift,
                "ci_95_low": float(ci_lo),
                "ci_95_high": float(ci_hi),
                "p_value": float(p_val),
                "statistically_significant": bool(p_val < ALPHA),
            }
        )

    def add_mean_metric(name: str, t_vals: np.ndarray, c_vals: np.ndarray, seed_offset: int) -> None:
        m_t, m_c = float(t_vals.mean()), float(c_vals.mean())
        _, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)
        ci_lo, ci_hi = _bootstrap_diff_ci(t_vals, c_vals, seed=RANDOM_SEED + seed_offset)
        diff = m_t - m_c
        lift = 100.0 * diff / m_c if m_c > 0 else np.nan
        results.append(
            {
                "metric": name,
                "analysis_type": "ITT (All Assigned Users)",
                "test_used": "Welch's t-test + User Bootstrap CI",
                "free_delivery": m_t,
                "control": m_c,
                "abs_diff": diff,
                "pct_lift": lift,
                "ci_95_low": ci_lo,
                "ci_95_high": ci_hi,
                "p_value": float(p_val),
                "statistically_significant": bool(p_val < ALPHA),
            }
        )

    def add_ratio_metric(
        name: str,
        analysis_type: str,
        t_num: np.ndarray,
        t_den: np.ndarray,
        c_num: np.ndarray,
        c_den: np.ndarray,
        seed_offset: int,
    ) -> None:
        r_t = float(t_num.sum() / t_den.sum())
        r_c = float(c_num.sum() / c_den.sum())
        ci_lo, ci_hi = _cluster_ratio_bootstrap_ci(
            t_num, t_den, c_num, c_den, seed=RANDOM_SEED + seed_offset
        )
        diff = r_t - r_c
        lift = 100.0 * diff / r_c if r_c != 0 else np.nan
        # Approximate two-sided p-value from bootstrap SE
        rng = np.random.default_rng(RANDOM_SEED + seed_offset)
        boot_diffs = np.empty(N_BOOTSTRAP, dtype=float)
        nt, nc = len(t_num), len(c_num)
        for i in range(N_BOOTSTRAP):
            it = rng.integers(0, nt, size=nt)
            ic = rng.integers(0, nc, size=nc)
            boot_diffs[i] = (t_num[it].sum() / max(t_den[it].sum(), 1e-12)) - (
                c_num[ic].sum() / max(c_den[ic].sum(), 1e-12)
            )
        se = float(boot_diffs.std(ddof=1))
        z = diff / se if se > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        results.append(
            {
                "metric": name,
                "analysis_type": analysis_type,
                "test_used": "User-Clustered Bootstrap CI + Z-test",
                "free_delivery": r_t,
                "control": r_c,
                "abs_diff": diff,
                "pct_lift": lift,
                "ci_95_low": ci_lo,
                "ci_95_high": ci_hi,
                "p_value": p_val,
                "statistically_significant": bool(p_val < ALPHA),
            }
        )

    # 1. Night conversion rate
    add_prop_metric(
        "Night Conversion Rate (>=1 Night Order)",
        (t_df["post_night_orders"] >= 1).to_numpy(dtype=int),
        (c_df["post_night_orders"] >= 1).to_numpy(dtype=int),
    )

    # 2. Night orders per assigned user
    add_mean_metric(
        "Night Orders per Assigned User",
        t_df["post_night_orders"].to_numpy(dtype=float),
        c_df["post_night_orders"].to_numpy(dtype=float),
        seed_offset=1,
    )

    # 3. Overall post-launch order frequency per assigned user
    add_mean_metric(
        "Total Post-Launch Orders per Assigned User",
        t_df["post_orders"].to_numpy(dtype=float),
        c_df["post_orders"].to_numpy(dtype=float),
        seed_offset=2,
    )

    # 4. Night AOV (cluster-bootstrapped over users with night orders)
    t_buyers = t_df[t_df["post_night_orders"] > 0]
    c_buyers = c_df[c_df["post_night_orders"] > 0]
    add_ratio_metric(
        "Night Average Order Value (INR)",
        "User-Clustered (Night Orders)",
        t_buyers["post_night_gmv"].to_numpy(dtype=float),
        t_buyers["post_night_orders"].to_numpy(dtype=float),
        c_buyers["post_night_gmv"].to_numpy(dtype=float),
        c_buyers["post_night_orders"].to_numpy(dtype=float),
        seed_offset=3,
    )

    # 5. Night Net GMV per assigned user
    add_mean_metric(
        "Night Net GMV per Assigned User (INR)",
        t_df["post_night_net_gmv"].to_numpy(dtype=float),
        c_df["post_night_net_gmv"].to_numpy(dtype=float),
        seed_offset=4,
    )

    # 6. Night Variable CM per assigned user (incremental promotional economics)
    add_mean_metric(
        "Night Variable CM per Assigned User (INR, pre-store-fixed-cost)",
        t_df["post_night_variable_cm"].to_numpy(dtype=float),
        c_df["post_night_variable_cm"].to_numpy(dtype=float),
        seed_offset=5,
    )

    # 7. Night Total CM per assigned user (after equal per-user store-night cost allocation)
    add_mean_metric(
        "Night Total CM per Assigned User (INR, incl. allocated store cost)",
        (t_df["post_night_variable_cm"] - fixed_cost_per_user).to_numpy(dtype=float),
        (c_df["post_night_variable_cm"] - fixed_cost_per_user).to_numpy(dtype=float),
        seed_offset=6,
    )

    # 8. Night Repeat Purchase Rate (ITT: >=2 night orders / all assigned users)
    add_prop_metric(
        "Night Repeat Purchase Rate (ITT: >=2 Orders / Assigned User)",
        (t_df["post_night_orders"] >= 2).to_numpy(dtype=int),
        (c_df["post_night_orders"] >= 2).to_numpy(dtype=int),
    )

    # 9. Night Repeat Purchase Rate (Conditional among night buyers)
    add_prop_metric(
        "Night Repeat Purchase Rate (Conditional: >=2 / >=1 Night Order)",
        (t_buyers["post_night_orders"] >= 2).to_numpy(dtype=int),
        (c_buyers["post_night_orders"] >= 2).to_numpy(dtype=int),
    )

    # 10. Night Refund Rate (cluster-bootstrapped)
    add_ratio_metric(
        "Night Refund Rate (Refunded GMV / Gross GMV)",
        "User-Clustered (Night Orders)",
        t_buyers["post_night_refund"].to_numpy(dtype=float),
        t_buyers["post_night_gmv"].to_numpy(dtype=float),
        c_buyers["post_night_refund"].to_numpy(dtype=float),
        c_buyers["post_night_gmv"].to_numpy(dtype=float),
        seed_offset=7,
    )

    return pd.DataFrame(results)


def run_covariate_adjusted_sensitivity(user_df: pd.DataFrame) -> pd.DataFrame:
    """OLS with HC3 robust SEs adjusting for pre-launch conversion, orders, and city."""
    import statsmodels.formula.api as smf

    df = user_df.sort_values("customer_id", kind="stable").reset_index(drop=True).copy()
    df["treat"] = (df["experiment_group"] == "free_delivery").astype(int)
    df["pre_converted"] = (df["pre_orders"] > 0).astype(int)

    rows = []
    for outcome, label in [
        ("post_night_orders", "Night Orders per Assigned User (Adjusted)"),
        ("post_night_variable_cm", "Night Variable CM per Assigned User (Adjusted, INR)"),
    ]:
        fit = smf.ols(
            f"{outcome} ~ treat + pre_converted + pre_orders + C(city)", data=df
        ).fit(cov_type="HC3")
        coef = float(fit.params["treat"])
        se = float(fit.bse["treat"])
        pval = float(fit.pvalues["treat"])
        rows.append(
            {
                "outcome": label,
                "adjusted_diff": coef,
                "robust_se": se,
                "ci_95_low": coef - 1.96 * se,
                "ci_95_high": coef + 1.96 * se,
                "p_value": pval,
            }
        )
    return pd.DataFrame(rows)


def compute_weekly_treatment_effect(
    weekly_user_df: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Compute weekly treatment effect (Weeks 9-16) and save Plotly chart."""
    weekly_user_df = weekly_user_df.sort_values(["customer_id", "order_week"], kind="stable").reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for week in sorted(weekly_user_df["order_week"].unique()):
        w_df = weekly_user_df[weekly_user_df["order_week"] == week]
        t_vals = w_df.loc[w_df["experiment_group"] == "free_delivery", "night_orders"].to_numpy(dtype=float)
        c_vals = w_df.loc[w_df["experiment_group"] == "control", "night_orders"].to_numpy(dtype=float)

        m_t, m_c = float(t_vals.mean()), float(c_vals.mean())
        diff = m_t - m_c
        lift = 100.0 * diff / m_c if m_c > 0 else np.nan
        _, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)
        ci_lo, ci_hi = _bootstrap_diff_ci(t_vals, c_vals, n_boot=1000, seed=RANDOM_SEED + int(week))

        rows.append(
            {
                "order_week": int(week),
                "free_delivery_users": len(t_vals),
                "control_users": len(c_vals),
                "free_delivery_night_orders": int(t_vals.sum()),
                "control_night_orders": int(c_vals.sum()),
                "free_delivery_orders_per_user": m_t,
                "control_orders_per_user": m_c,
                "abs_diff": diff,
                "pct_lift": lift,
                "ci_95_low": ci_lo,
                "ci_95_high": ci_hi,
                "p_value": float(p_val),
            }
        )

    out = pd.DataFrame(rows)

    # Save interactive Plotly chart of weekly treatment lift with 95% CI
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=out["order_week"],
            y=out["abs_diff"],
            mode="lines+markers",
            name="Incremental Night Orders / User",
            error_y=dict(
                type="data",
                symmetric=False,
                array=(out["ci_95_high"] - out["abs_diff"]).tolist(),
                arrayminus=(out["abs_diff"] - out["ci_95_low"]).tolist(),
            ),
        )
    )
    fig.update_layout(
        title="Weekly Free-Delivery Treatment Effect (Weeks 9–16, 95% Bootstrap CI)",
        xaxis_title="Order Week (Week 9 = Launch)",
        yaxis_title="Incremental Night Orders per Assigned User",
        template="plotly_white",
    )
    fig.write_html(str(reports_dir / "weekly_treatment_effect.html"), div_id="weekly-treatment-effect")
    return out


def main(
    db_path: Path = PROCESSED_DATA_DIR / "zippto.duckdb",
    raw_dir: Path = RAW_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Run full Phase 4 experiment analysis and write reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    user_df, weekly_user_df, total_night_store_cost = load_user_experiment_frame(
        db_path=db_path, raw_dir=raw_dir
    )

    rand_df = run_randomization_checks(user_df)
    exp_df = compute_experiment_results(user_df, total_night_store_cost)
    sens_df = run_covariate_adjusted_sensitivity(user_df)
    weekly_df = compute_weekly_treatment_effect(weekly_user_df, reports_dir=reports_dir)

    rand_df.to_csv(reports_dir / "randomisation_checks.csv", index=False)
    exp_df.to_csv(reports_dir / "experiment_results.csv", index=False)
    sens_df.to_csv(reports_dir / "experiment_sensitivity.csv", index=False)
    weekly_df.to_csv(reports_dir / "weekly_treatment_effect.csv", index=False)

    # Novelty trend (slope of abs_diff across weeks 9..16)
    slope, _, r_val, p_trend, _ = stats.linregress(weekly_df["order_week"], weekly_df["abs_diff"])

    # Promotional economics summary
    t_df = user_df[user_df["experiment_group"] == "free_delivery"]
    c_df = user_df[user_df["experiment_group"] == "control"]
    inc_orders_per_user = float(t_df["post_night_orders"].mean() - c_df["post_night_orders"].mean())
    inc_var_cm_per_user = float(t_df["post_night_variable_cm"].mean() - c_df["post_night_variable_cm"].mean())
    total_inc_var_cm = inc_var_cm_per_user * len(t_df)

    pre_conv_row = rand_df[rand_df["check_name"] == "Pre-launch Order Conversion Rate (Weeks 1-8)"].iloc[0]
    conv_diff_pp = 100 * (pre_conv_row["free_delivery_value"] - pre_conv_row["control_value"])
    imbalance = not bool(pre_conv_row["balanced_at_alpha_0_05"])
    demo = bool(user_df["customer_id"].astype(str).str.startswith("DEMO_").all())
    def is_sig(p: float) -> str:
        return "statistically significant" if p < ALPHA else "not statistically significant"
    first = weekly_df.iloc[0]
    last = weekly_df.iloc[-1]
    order_row = exp_df[exp_df["metric"] == "Night Orders per Assigned User"].iloc[0]

    lines = [
        "# Phase 4 - Free-Delivery Experiment Analysis",
        "",
        "**SYNTHETIC DEMONSTRATION DATA - NOT ACTUAL COMPETITION RESULTS.**" if demo else "**Official dataset analysis (private).**",
        "",
        "## 1. Randomization & Baseline Balance",
        "",
        f"- Assigned users: **{len(user_df):,}** (free_delivery: {len(t_df):,}, control: {len(c_df):,}; {user_df['customer_id'].duplicated().sum()} duplicate user IDs).",
        f"- SRM test (50/50 split): p = **{rand_df.loc[0, 'p_value']:.4f}** (balanced: {rand_df.loc[0, 'balanced_at_alpha_0_05']}).",
        *[
            f"- {r['check_name']}: treatment={r['free_delivery_value']:.4f}, control={r['control_value']:.4f}, p={r['p_value']:.4g}; balanced={r['balanced_at_alpha_0_05']}."
            for _, r in rand_df.iloc[2:].iterrows()
        ],
        f"- Pre-launch conversion rate (>=1 order in Weeks 1-8): **{pre_conv_row['free_delivery_value']*100:.2f}%** vs **{pre_conv_row['control_value']*100:.2f}%** ({conv_diff_pp:+.2f} pp, p={pre_conv_row['p_value']:.4f}, {'imbalanced' if imbalance else 'no evidence of imbalance'}). Covariate-adjusted sensitivity is reported below.",
        "",
        "## 2. Intention-to-Treat (ITT) Results",
        "",
        "| Metric | Type | Free Delivery | Control | Abs Diff | % Lift | 95% CI (Diff) | p-value |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for _, r in exp_df.iterrows():
        lift_str = f"{r['pct_lift']:+.2f}%" if pd.notna(r["pct_lift"]) else "N/A (neg base)"
        lines.append(
            f"| {r['metric']} | {r['analysis_type']} | {r['free_delivery']:.4f} | {r['control']:.4f} | "
            f"{r['abs_diff']:+.4f} | {lift_str} | [{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}] | {r['p_value']:.4g} |"
        )

    lines.extend(
        [
            "",
            "*Note: Conditional metrics (Night AOV, Conditional Repeat Rate, Night Refund Rate) condition on post-treatment buyers/orders and may reflect selection effects. Seeded bootstrap uses canonical user/week order and ordered SQL monetary sums for reproducibility.*",
            "",
            "## 3. Covariate-Adjusted Sensitivity Analysis (OLS with HC3 Robust SEs)",
            "",
            f"Adjusting for pre_converted, pre_orders, and city accounts for measured baseline differences (pre-launch conversion difference {conv_diff_pp:+.2f} pp):",
            "",
            "| Outcome | Adjusted Diff | Robust SE | 95% CI | p-value |",
            "|---|---:|---:|---|---:|",
        ]
    )
    for _, sr in sens_df.iterrows():
        lines.append(
            f"| {sr['outcome']} | {sr['adjusted_diff']:+.4f} | {sr['robust_se']:.4f} | "
            f"[{sr['ci_95_low']:+.4f}, {sr['ci_95_high']:+.4f}] | {sr['p_value']:.4g} |"
        )

    lines.extend(
        [
            "",
            "## 4. Novelty Effect Across Weeks 9–16",
            "",
            f"- Weekly night-order lift: **{first['pct_lift']:+.2f}%** in Week {int(first['order_week'])} to **{last['pct_lift']:+.2f}%** in Week {int(last['order_week'])} (last-week p={last['p_value']:.4f}; linear absolute-difference slope **{slope:+.5f}** per week, p={p_trend:.4f}).",
            f"- Last-week lift was {is_sig(last['p_value'])}; this is not proof of the effect after fee reinstatement.",
            "- See `reports/weekly_treatment_effect.csv` and `reports/weekly_treatment_effect.html`.",
            "",
            "## 5. Promotional Economics & Business Interpretation",
            "",
            f"- **Incremental night orders per treatment user**: {inc_orders_per_user:+.4f}",
            f"- **Incremental variable CM per treatment user**: ₹{inc_var_cm_per_user:+.2f} (total across {len(t_df):,} treatment users: **₹{total_inc_var_cm:+,.2f}**)",
            f"- Shared night-store fixed costs (INR {total_night_store_cost:,.2f}) are invariant to treatment assignment; incremental variable CM isolates the promotional economics.",
            f"- Night-order lift {order_row['pct_lift']:+.2f}% was {is_sig(order_row['p_value'])}. The measured variable CM difference per assigned treatment user was INR {inc_var_cm_per_user:+.2f}; assess the service's separate unit economics before expansion.",
        ]
    )
    (reports_dir / "experiment_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Phase 4 experiment analysis completed successfully.")


if __name__ == "__main__":
    main()
