"""Step 10: residual diagnostics for the final linear regression.

Diagnoses only. The model is not changed.

Run from anywhere:  python src/residuals.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:  # imported from the notebook (repo root on the path)
    from src.interpret import load_fitted
    from src.pipeline import OUTLIER_COL, OUTLIER_LIMIT, get_split
    from src.train import drop_redundant
except ModuleNotFoundError:  # run as a script from src/
    from interpret import load_fitted
    from pipeline import OUTLIER_COL, OUTLIER_LIMIT, get_split
    from train import drop_redundant

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_10_residuals.md"
TABLES = ROOT / "reports" / "tables"
FENCE = "`" * 3

Z = 1.96
PARTIAL_FEATURES = ["gr_liv_area", "overall_qual", "house_age", "total_bsmt_sf"]

# thresholds fixed before looking at results
CURV_LIMIT = 0.25
SPREAD_LOW, SPREAD_HIGH = 0.67, 1.5
SKEW_LIMIT, KURT_LIMIT = 0.5, 1.0


def pct(b):
    return (np.exp(b) - 1) * 100


def stats_row(res, scaled):
    return {
        "rows": len(res),
        "mean": float(np.mean(res)),
        "sd": float(np.std(res, ddof=1)),
        "skew": float(stats.skew(res)),
        "excess_kurtosis": float(stats.kurtosis(res)),
        "pct_beyond_3_sigma": float(np.mean(np.abs(scaled) > 3) * 100),
    }


def diagnose():
    saved, prep, lin, X_fit, y_fit, Xt = load_fitted()
    model = saved["model"]
    n = len(Xt)
    names = list(Xt.columns)
    num_cols = list(prep.transformers_[0][2])

    A = np.column_stack([np.ones(n), Xt.to_numpy(dtype=float)])
    p = A.shape[1]
    beta = np.concatenate([[lin.intercept_], lin.coef_])
    y_log = np.log1p(np.asarray(y_fit, dtype=float))
    fitted = A @ beta
    resid = y_log - fitted  # actual minus predicted, log scale

    XtX_inv = np.linalg.pinv(A.T @ A)
    sigma2 = float(resid @ resid) / (n - p)
    sigma = float(np.sqrt(sigma2))
    h = np.einsum("ij,jk,ik->i", A, XtX_inv, A)
    std_resid = resid / np.sqrt(sigma2 * (1 - h))
    cooks = (resid ** 2 / (p * sigma2)) * h / (1 - h) ** 2

    # classical and robust (HC3) standard errors
    se_classic = np.sqrt(np.diag(sigma2 * XtX_inv))
    w = resid / (1 - h)
    meat = (A * w[:, None]).T @ (A * w[:, None])
    se_hc3 = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
    se_ratio = se_hc3[1:] / se_classic[1:]

    # pattern vs fitted values and spread, by decile / quintile of fitted values
    dec = pd.DataFrame({"fitted": fitted, "resid": resid,
                        "bin": pd.qcut(fitted, 10, labels=False, duplicates="drop")})
    decile = dec.groupby("bin").agg(
        rows=("resid", "size"), fitted_mean=("fitted", "mean"),
        mean_resid=("resid", "mean"), sd_resid=("resid", "std"))
    decile.index = [f"D{int(i) + 1}" for i in decile.index]
    curv = float(decile["mean_resid"].abs().max() / sigma)
    quint = pd.qcut(fitted, 5, labels=False, duplicates="drop")
    spread = float(resid[quint == quint.max()].std() / resid[quint == 0].std())

    # Breusch-Pagan (Koenker) test
    e2 = resid ** 2
    fit_e2 = A @ np.linalg.lstsq(A, e2, rcond=None)[0]
    r2_bp = 1 - np.sum((e2 - fit_e2) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    bp_lm = float(n * r2_bp)
    bp_p = float(stats.chi2.sf(bp_lm, p - 1))

    # test-split residuals (headline scope), for comparison only
    _, X_test, _, y_test = get_split()
    X_te = drop_redundant(X_test)
    keep = (X_te[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()
    pred_te = np.asarray(model.predict(X_te)).ravel()
    resid_te = (np.log1p(y_test.to_numpy(dtype=float)) - np.log1p(pred_te))[keep]
    summary = pd.DataFrame({
        "training rows (in-sample)": stats_row(resid, std_resid),
        "test rows (headline scope)": stats_row(resid_te, resid_te / sigma),
    }).T

    # influence
    infl = pd.DataFrame({
        "cooks_d": cooks, "leverage": h, "std_resid": std_resid,
        "actual": y_fit.to_numpy(dtype=float), "predicted": np.expm1(fitted),
    }, index=X_fit.index)
    for c in ["gr_liv_area", "overall_qual", "neighborhood"]:
        infl[c] = X_fit[c].to_numpy()
    n_cook = int((cooks > 4 / n).sum())
    n_cook_1 = int((cooks > 1).sum())
    n_lev = int((h > 2 * p / n).sum())

    # partial residuals for key features
    partial = {}
    for feat in PARTIAL_FEATURES:
        if feat in num_cols:
            col = f"num__{feat}"
            partial[feat] = {
                "x": X_fit[feat].to_numpy(dtype=float),
                "pr": resid + lin.coef_[names.index(col)] * Xt[col].to_numpy(dtype=float),
            }

    # robust vs classical intervals for numeric features
    rows = []
    for c in num_cols:
        i = names.index(f"num__{c}") + 1
        b = beta[i]
        rows.append({
            "feature": c, "coef": b, "pct_per_sd": pct(b),
            "classic_low": pct(b - Z * se_classic[i]),
            "classic_high": pct(b + Z * se_classic[i]),
            "robust_low": pct(b - Z * se_hc3[i]),
            "robust_high": pct(b + Z * se_hc3[i]),
            "se_ratio": se_hc3[i] / se_classic[i],
        })
    robust = pd.DataFrame(rows).set_index("feature")
    robust["classic_signif"] = (robust["classic_low"] > 0) | (robust["classic_high"] < 0)
    robust["robust_signif"] = (robust["robust_low"] > 0) | (robust["robust_high"] < 0)
    robust = robust.reindex(robust["coef"].abs().sort_values(ascending=False).index)
    changed = robust[robust["classic_signif"] != robust["robust_signif"]]

    return {
        "n": n, "p": p, "sigma": sigma, "fitted": fitted, "resid": resid,
        "std_resid": std_resid, "decile": decile, "curv": curv, "spread": spread,
        "bp_lm": bp_lm, "bp_p": bp_p, "summary": summary,
        "skew": float(stats.skew(std_resid)),
        "kurt": float(stats.kurtosis(std_resid)),
        "infl": infl, "n_cook": n_cook, "n_cook_1": n_cook_1, "n_lev": n_lev,
        "partial": partial, "robust": robust, "changed": changed,
        "se_ratio_median": float(np.median(se_ratio)),
        "se_ratio_max": float(np.max(se_ratio)),
        "large_removed": bool(saved["large_houses_removed"]),
    }


def block(df, digits=2):
    d = df.round(digits)
    return f"{FENCE}\n{d.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def main():
    r = diagnose()
    n, p = r["n"], r["p"]
    flag_curv = r["curv"] > CURV_LIMIT
    flag_spread = not (SPREAD_LOW <= r["spread"] <= SPREAD_HIGH)
    flag_norm = abs(r["skew"]) > SKEW_LIMIT or abs(r["kurt"]) > KURT_LIMIT
    top_infl = r["infl"].sort_values("cooks_d", ascending=False).head(10)
    top_infl = top_infl[["cooks_d", "leverage", "std_resid", "actual", "predicted",
                         "gr_liv_area", "overall_qual", "neighborhood"]]
    changed = r["changed"]
    robust = r["robust"]
    fmt = lambda v: f"{v:.6g}"

    TABLES.mkdir(parents=True, exist_ok=True)
    robust.drop(columns="coef").to_csv(TABLES / "step_10_robust_numeric_coefficients.csv")

    print("== 1. SETUP ==")
    print(f"Training rows: {n} | parameters (with intercept): {p} | "
          f"residual SD (log scale): {r['sigma']:.4f}")

    print("\n== 2. RESIDUAL SUMMARY (actual - predicted, log scale) ==")
    print(r["summary"].round(3).to_string(float_format=fmt))

    print("\n== 3. PATTERN VS FITTED VALUES ==")
    print(r["decile"].round(3).to_string(float_format=fmt))
    print(f"Largest decile-mean residual: {r['curv']:.2f} residual SDs "
          f"(flag above {CURV_LIMIT}) -> {'FLAGGED' if flag_curv else 'not flagged'}")

    print("\n== 4. SPREAD OF ERRORS ==")
    print(f"Residual SD, top fitted quintile / bottom quintile: {r['spread']:.2f} "
          f"(flag outside {SPREAD_LOW} to {SPREAD_HIGH}) -> "
          f"{'FLAGGED' if flag_spread else 'not flagged'}")
    print(f"Breusch-Pagan LM = {r['bp_lm']:.1f}, p = {r['bp_p']:.3g} "
          "(with this many rows, judge by the ratio above)")

    print("\n== 5. NORMALITY ==")
    print(f"Skewness {r['skew']:.2f} | excess kurtosis {r['kurt']:.2f} -> "
          f"{'FLAGGED' if flag_norm else 'not flagged'}")

    print("\n== 6. INFLUENCE ==")
    print(f"Cook's D above 4/n: {r['n_cook']} houses | above 1: {r['n_cook_1']} | "
          f"leverage above 2p/n: {r['n_lev']}")
    print(top_infl.round(3).to_string(float_format=fmt))

    print("\n== 7. CLASSICAL VS ROBUST (HC3) STANDARD ERRORS ==")
    print(f"Median ratio robust/classical: {r['se_ratio_median']:.2f} | "
          f"largest: {r['se_ratio_max']:.2f}")
    print(f"Numeric features whose significance changes: {len(changed)}")
    if len(changed):
        print(changed[["classic_signif", "robust_signif"]].to_string())

    print(f"\nSaved {(TABLES / 'step_10_robust_numeric_coefficients.csv').relative_to(ROOT)}")

    cons = []
    if flag_spread:
        cons.append(
            "- The error spread differs across price levels, so the classical confidence "
            "intervals in Step 8, which assume a constant spread, are not fully reliable. "
            "The robust (HC3) intervals below do not make that assumption and should be "
            "preferred for any claim about whether a coefficient is distinguishable from zero.")
    else:
        cons.append(
            "- The error spread is roughly constant across price levels, so the classical "
            "intervals in Step 8 are reasonable. Robust intervals are shown for comparison.")
    if flag_norm:
        cons.append(
            "- The errors are not close to normal (see skewness and kurtosis). With thousands "
            "of rows, coefficient intervals are still approximately valid, but prediction "
            "intervals that assume normal errors would not be.")
    else:
        cons.append("- The errors are close enough to normal for the usual intervals.")
    if flag_curv:
        cons.append(
            "- Residuals show a systematic pattern against the fitted values: some price "
            "ranges are over- or under-predicted on average. The linear form misses "
            "something (see the decile table and the partial-residual plots).")
    else:
        cons.append("- No systematic pattern against the fitted values at the pre-set threshold.")
    cons_text = "\n".join(cons)

    if len(changed):
        changed_text = (
            "Numeric features whose 95% interval changes between excluding and including 0 "
            "when robust errors are used: "
            + ", ".join(
                f"`{f}` ({'significant' if row['classic_signif'] else 'not significant'} → "
                f"{'significant' if row['robust_signif'] else 'not significant'})"
                for f, row in changed.iterrows()) + ".")
    else:
        changed_text = ("No numeric feature changes between 'interval excludes 0' and "
                        "'interval includes 0' when robust errors are used.")

    text = f"""# Step 10: Residual Analysis

Code: [`src/residuals.py`](../src/residuals.py) | Notebook: [`notebooks/10_residuals.ipynb`](../notebooks/10_residuals.ipynb)
Robust vs classical intervals, all numeric features: [`csv`](tables/step_10_robust_numeric_coefficients.csv)

## Protocol
- Residual = actual − predicted on the log scale, computed on the {n} training rows the model was fitted on ({p} parameters including the intercept, residual SD {r["sigma"]:.4f}). Test residuals are shown once for comparison.
- **This step diagnoses and documents. The model is unchanged** from the one evaluated in Step 9.
- Thresholds were fixed before looking at results: pattern flagged above {CURV_LIMIT} residual SDs; spread flagged if the top/bottom quintile SD ratio is outside {SPREAD_LOW} to {SPREAD_HIGH}; normality flagged if |skewness| > {SKEW_LIMIT} or |excess kurtosis| > {KURT_LIMIT}. With this many rows formal tests reject almost anything, so we judge by size of effect.

## Summary
| Check | Result | Reading |
|---|---|---|
| Pattern vs fitted values | largest decile-mean residual = {r["curv"]:.2f} SDs | {"Systematic pattern" if flag_curv else "No systematic pattern"} |
| Spread of errors | top/bottom quintile SD ratio = {r["spread"]:.2f}; Breusch-Pagan p = {r["bp_p"]:.3g} | {"Spread differs across price levels" if flag_spread else "Roughly constant spread"} |
| Normality | skewness {r["skew"]:.2f}, excess kurtosis {r["kurt"]:.2f} | {"Departs from normal" if flag_norm else "Close to normal"} |
| Influence | {r["n_cook"]} houses with Cook's D above 4/n (max {r["infl"]["cooks_d"].max():.3f}) | see table below |
| Robust errors | median robust/classical SE ratio {r["se_ratio_median"]:.2f}; {len(changed)} numeric feature(s) change significance | see section below |

What this means:

{cons_text}

## Residual summary: training vs test
Residuals on the log scale. `pct_beyond_3_sigma` is the share of residuals more than 3 residual SDs from zero (about 0.3% under a normal distribution).

{block(r["summary"], 3)}

## Pattern against fitted values
Training rows split into ten groups by fitted value (D1 lowest predicted price, D10 highest). A flat `mean_resid` near 0 is what a well-specified model looks like; `sd_resid` shows the error spread in each group.

{block(r["decile"], 3)}

![Residuals vs fitted](figures/10_residuals_vs_fitted.png)

## Normality
![Q-Q plot and histogram](figures/10_qq_and_histogram.png)

## Linearity of key features
Partial-residual plots: the part of the log price not explained by the other features, plotted against one feature. The red line is the average in each bin. A straight, rising or falling line means the linear form fits; a bend means the effect is not linear.

![Partial residuals](figures/10_partial_residuals.png)

## Influential houses
Cook's D measures how much the fit would change if one house were removed. The ten most influential training houses:

{block(top_infl, 3)}

- {r["n_cook"]} of {n} houses exceed the common rule of thumb 4/n, and {r["n_cook_1"]} exceed 1. {r["n_lev"]} houses have unusually high leverage (above 2p/n).
- Influential does not mean wrong. Check whether these houses share a neighborhood, size or quality level before deciding anything about them.

![Influence](figures/10_influence.png)

## Do the Step 8 conclusions survive robust errors?
Robust (HC3) standard errors do not assume a constant error spread. The median robust/classical ratio is {r["se_ratio_median"]:.2f} (largest {r["se_ratio_max"]:.2f}); a ratio above 1 means the classical interval was too narrow. {changed_text}

Top 15 numeric features by size of effect (percent change in price per +1 standard deviation):

{block(robust.head(15).drop(columns=["coef", "classic_signif", "robust_signif"]))}

## Ideas for a future version (not applied)
The model stays as evaluated in Step 9. If these diagnostics point to problems, candidates for a later iteration, each to be tested with cross-validation on the training rows and then evaluated on a fresh split:
- squared terms or bins for features whose partial-residual plot bends (for example `house_age`)
- interactions, such as quality × neighborhood
- log transforms of skewed area features
- keeping the floor and basement components instead of the totals
- reporting robust standard errors by default

## Next step
Step 11: Final write-up and portfolio polish
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
