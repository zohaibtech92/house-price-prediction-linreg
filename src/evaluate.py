"""Step 9: evaluate the final model on the TEST split.

The test split is scored once. The model is not changed afterwards.

Run from anywhere:  python src/evaluate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

try:  # imported from the notebook (repo root on the path)
    from src.features import require
    from src.interpret import load_fitted
    from src.pipeline import OUTLIER_COL, OUTLIER_LIMIT, SEED, get_split
    from src.train import drop_redundant, rmse_log, rmse_usd, run_cv
except ModuleNotFoundError:  # run as a script from src/
    from features import require
    from interpret import load_fitted
    from pipeline import OUTLIER_COL, OUTLIER_LIMIT, SEED, get_split
    from train import drop_redundant, rmse_log, rmse_usd, run_cv

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_09_evaluation.md"
TABLES = ROOT / "reports" / "tables"
PRED_CSV = TABLES / "step_09_test_predictions.csv"
FENCE = "`" * 3

N_BOOT = 1000
BASELINE_FEATURES = ["overall_qual", "gr_liv_area"]


def pct(b):
    return (np.exp(b) - 1) * 100


def metric_row(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_pred - y_true) / y_true * 100
    return {
        "rows": len(y_true),
        "rmse_log": rmse_log(y_true, y_pred),
        "rmse_usd": rmse_usd(y_true, y_pred),
        "mae_usd": float(np.mean(np.abs(y_pred - y_true))),
        "median_pct_error": float(np.median(ape)),
        "within_10pct": float(np.mean(ape <= 10) * 100),
        "within_20pct": float(np.mean(ape <= 20) * 100),
        "r2_log": float(r2_score(np.log1p(y_true), np.log1p(y_pred))),
        "r2_usd": float(r2_score(y_true, y_pred)),
    }


def bootstrap_ci(y_true, y_pred, n_boot=N_BOOT):
    """95% interval for three metrics by resampling the test houses."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    stats = {"rmse_log": [], "mae_usd": [], "median_pct_error": []}
    for ix in idx:
        yt, yp = y_true[ix], y_pred[ix]
        stats["rmse_log"].append(rmse_log(yt, yp))
        stats["mae_usd"].append(float(np.mean(np.abs(yp - yt))))
        stats["median_pct_error"].append(float(np.median(np.abs(yp - yt) / yt * 100)))
    return pd.DataFrame(
        {k: np.percentile(v, [2.5, 97.5]) for k, v in stats.items()},
        index=["ci_low", "ci_high"]).T


def evaluate():
    saved, prep, lin, X_fit, y_fit, Xt = load_fitted()
    model = saved["model"]
    X_train, X_test, y_train, y_test = get_split()

    X_te = drop_redundant(X_test)
    require(X_te, BASELINE_FEATURES)
    assert list(X_te.columns) == list(drop_redundant(X_train).columns)
    y_te = y_test.to_numpy(dtype=float)
    small = (X_te[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()

    preds = {"Final OLS": np.asarray(model.predict(X_te)).ravel()}
    two = LinearRegression().fit(X_fit[BASELINE_FEATURES], np.log1p(y_fit))
    preds["Two-feature OLS"] = np.expm1(two.predict(X_te[BASELINE_FEATURES]))
    preds["Training median"] = np.full(len(y_te), float(np.median(y_fit)))

    def table(mask):
        return pd.DataFrame(
            {name: metric_row(y_te[mask], p[mask]) for name, p in preds.items()}).T

    metrics_small = table(small)
    metrics_all = table(np.ones(len(y_te), dtype=bool))
    ci = bootstrap_ci(y_te[small], preds["Final OLS"][small])

    Xd = drop_redundant(X_train)
    cv, _ = run_cv(Xd, y_train, LinearRegression, saved["large_houses_removed"])

    df = pd.DataFrame({"actual": y_te, "predicted": preds["Final OLS"]}, index=X_te.index)
    df["log_error"] = np.log1p(df["predicted"]) - np.log1p(df["actual"])
    df["pct_error"] = (df["predicted"] - df["actual"]) / df["actual"] * 100
    df["in_scope"] = small
    for c in ["gr_liv_area", "overall_qual", "neighborhood"]:
        df[c] = X_te[c]

    s = df[df["in_scope"]].copy()
    s["price_band"] = pd.qcut(
        s["actual"], 5, labels=["Q1 cheapest", "Q2", "Q3", "Q4", "Q5 priciest"])
    quint = s.groupby("price_band", observed=True).agg(
        rows=("actual", "size"),
        min_price=("actual", "min"),
        max_price=("actual", "max"),
        mean_log_error=("log_error", "mean"),
        median_pct_error=("pct_error", lambda v: float(np.median(np.abs(v)))),
    )
    quint["mean_pct_bias"] = pct(quint["mean_log_error"])
    quint = quint[["rows", "min_price", "max_price", "mean_pct_bias", "median_pct_error"]]

    worst = df.reindex(df["pct_error"].abs().sort_values(ascending=False).index).head(10)
    worst = worst[["actual", "predicted", "pct_error", "gr_liv_area",
                   "overall_qual", "neighborhood"]]

    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRED_CSV, index_label="row")

    return {
        "preds": df, "metrics_small": metrics_small, "metrics_all": metrics_all,
        "ci": ci, "cv": cv, "quintiles": quint, "worst": worst,
        "n_test": len(df), "n_scope": int(small.sum()),
        "n_large_test": int((~small).sum()),
        "n_fit": len(X_fit), "large_removed": bool(saved["large_houses_removed"]),
    }


def block(df, digits=2):
    d = df.round(digits)
    return f"{FENCE}\n{d.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def compare(a, b):
    d = (1 - a / b) * 100
    return f"{abs(d):.0f}% {'lower' if d >= 0 else 'higher'}"


def main():
    r = evaluate()
    ms, ma, ci, cv, quint, worst = (r["metrics_small"], r["metrics_all"], r["ci"],
                                    r["cv"], r["quintiles"], r["worst"])
    fmt = lambda v: f"{v:.6g}"

    fin = ms.loc["Final OLS", "rmse_log"]
    two = ms.loc["Two-feature OLS", "rmse_log"]
    med = ms.loc["Training median", "rmse_log"]
    baseline_text = (
        f"On RMSE (log), the final model is {compare(fin, med)} than always predicting the "
        f"training median and {compare(fin, two)} than a model that uses only "
        f"`overall_qual` and `gr_liv_area`.")

    cv_mean = float(cv["rmse_log_small"].mean())
    lo, hi = ci.loc["rmse_log", "ci_low"], ci.loc["rmse_log", "ci_high"]
    if lo <= cv_mean <= hi:
        cv_text = (
            f"The cross-validation estimate from Step 7 ({cv_mean:.4f}) lies inside the 95% "
            f"bootstrap interval of the test RMSE ({lo:.4f} to {hi:.4f}), so test and "
            f"cross-validation agree within sampling noise.")
    else:
        cv_text = (
            f"The cross-validation estimate from Step 7 ({cv_mean:.4f}) lies outside the 95% "
            f"bootstrap interval of the test RMSE ({lo:.4f} to {hi:.4f}). The test set is "
            f"small, so some gap can happen by chance, but a gap like this deserves a look "
            f"in Step 10.")

    q1 = quint["mean_pct_bias"].iloc[0]
    q5 = quint["mean_pct_bias"].iloc[-1]
    if q1 > 0 and q5 < 0:
        band_text = (
            f"On average the model over-predicts the cheapest band ({q1:+.1f}%) and "
            f"under-predicts the priciest band ({q5:+.1f}%). That pattern is common when a "
            f"model pulls its predictions toward the average. Step 10 examines it properly.")
    else:
        band_text = (
            f"Average error in the cheapest band is {q1:+.1f}% and in the priciest band "
            f"{q5:+.1f}% (positive means over-prediction). Step 10 examines systematic "
            f"patterns properly.")

    print("== 1. SETUP ==")
    print(f"Test houses: {r['n_test']} | up to {OUTLIER_LIMIT} sq ft: {r['n_scope']} | "
          f"above: {r['n_large_test']}")
    print(f"Final model trained on {r['n_fit']} rows | large houses removed from "
          f"training: {r['large_removed']}")

    print(f"\n== 2. TEST METRICS, houses up to {OUTLIER_LIMIT} sq ft (headline) ==")
    print(ms.round(2).to_string(float_format=fmt))
    print(baseline_text)

    print("\n== 3. TEST METRICS, all test houses ==")
    print(ma.round(2).to_string(float_format=fmt))

    print("\n== 4. UNCERTAINTY (95% bootstrap interval, final model, headline scope) ==")
    print(ci.round(4).to_string(float_format=fmt))

    print("\n== 5. CROSS-VALIDATION (Step 7, training rows) vs TEST ==")
    print(f"CV mean RMSE (log), validation houses up to {OUTLIER_LIMIT} sq ft: {cv_mean:.4f}")
    print(f"Test RMSE (log), same scope: {fin:.4f}")
    print(cv_text)

    print("\n== 6. WHAT THE AVERAGE HIDES: ERROR BY PRICE BAND (headline scope) ==")
    print(quint.round(2).to_string(float_format=fmt))
    print(band_text)

    print("\n== 7. TEN LARGEST PERCENTAGE ERRORS (all test houses) ==")
    print(worst.round(1).to_string(float_format=fmt))

    print(f"\nSaved {PRED_CSV.relative_to(ROOT)}")

    large_text = (
        f"{r['n_large_test']} test house(s) are above {OUTLIER_LIMIT} sq ft. The two metric "
        f"tables differ only by those houses." if r["n_large_test"] else
        f"No test house is above {OUTLIER_LIMIT} sq ft, so both metric tables are identical.")

    text = f"""# Step 9: Model Evaluation

Code: [`src/evaluate.py`](../src/evaluate.py) | Notebook: [`notebooks/09_evaluation.ipynb`](../notebooks/09_evaluation.ipynb)
All test predictions: [`step_09_test_predictions.csv`](tables/step_09_test_predictions.csv)

## Protocol
- The test split ({r["n_test"]} houses) was scored **once**. The model was not changed after seeing these results. Any further tuning would need cross-validation on the training rows and a fresh evaluation set, otherwise the reported score is optimistic.
- The final model is the plain OLS fitted in Step 7 on {r["n_fit"]} training rows (large houses removed from training: {"yes" if r["large_removed"] else "no"}). The same redundant-column drop was applied to the test rows.
- **Headline scope:** houses up to {OUTLIER_LIMIT} sq ft ({r["n_scope"]} test houses), the population Step 7 used for its decisions. {large_text}

## What the metrics mean
| Metric | Tells you | Hides |
|---|---|---|
| RMSE (log) | typical error in log-price units; for small values roughly a typical percentage error | treats over- and under-prediction alike |
| RMSE ($) | typical error in dollars, large misses count extra | dominated by expensive houses |
| MAE ($) | average absolute miss in dollars | how bad the worst misses are |
| Median % error | the miss that half of the houses beat | the tail |
| Within 10% / 20% | share of houses predicted inside that margin | how far off the rest are |
| R² (log), R² ($) | share of price variation explained | large errors on individual houses |

## Results: houses up to {OUTLIER_LIMIT} sq ft
Two baselines give the numbers a reference point: always predicting the training median price, and a linear model with only `overall_qual` and `gr_liv_area`.

{block(ms)}

{baseline_text}

![Metrics vs baselines](figures/09_metrics_vs_baselines.png)

## Results: all test houses
{block(ma)}

## How certain are these numbers?
The test set is small, so each metric carries sampling noise. 95% bootstrap intervals (1,000 resamples of the test houses, final model, headline scope):

{block(ci, 4)}

## Test vs cross-validation
{cv_text}

## What the average hides: error by price band
Houses up to {OUTLIER_LIMIT} sq ft, split into five price bands. `mean_pct_bias` is the average signed error (positive means the model over-predicts); `median_pct_error` is the typical absolute miss.

{block(quint)}

{band_text}

![Error by price band](figures/09_error_by_price_band.png)

## The ten largest misses
{block(worst, 1)}

![Predicted vs actual](figures/09_predicted_vs_actual.png)

## Limitations
- This data covers sales in one city (Ames, Iowa) from 2006 to 2010. The model says nothing about other places or later years.
- The split is random, not by date. A model predicting future sales would be tested on later years, which is usually harder.
- A few hundred test houses give noisy estimates, as the intervals show.
- The model is a plain linear model: it cannot represent interactions (for example, quality mattering more in some neighborhoods) unless they are added as features.

## Not done yet
- Residual diagnostics (Step 10) and the final write-up (Step 11).

## Next step
Step 10: Residual analysis
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
