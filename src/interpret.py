"""Step 8: interpret the coefficients of the trained linear regression.

Uses only the training rows. The target is log(1 + price), so a coefficient b means
a multiplicative effect exp(b), i.e. a percent change of (exp(b) - 1) * 100.

Run from anywhere:  python src/interpret.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:  # imported from the notebook (repo root on the path)
    from src.pipeline import OUTLIER_COL, OUTLIER_LIMIT, get_split
    from src.train import MODEL_PATH, drop_redundant
except ModuleNotFoundError:  # run as a script from src/
    from pipeline import OUTLIER_COL, OUTLIER_LIMIT, get_split
    from train import MODEL_PATH, drop_redundant

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_08_interpretation.md"
TABLES = ROOT / "reports" / "tables"
FENCE = "`" * 3

Z = 1.96  # 95% interval (normal approximation; n is in the thousands)
RARE_MIN_ROWS = 30

# (feature, amount, wording) for plain-English examples
EXAMPLES = [
    ("gr_liv_area", 100, "+100 sq ft"),
    ("total_bsmt_sf", 100, "+100 sq ft"),
    ("lot_area", 1000, "+1,000 sq ft"),
    ("overall_qual", 1, "+1 quality level"),
    ("kitchen_qual", 1, "+1 kitchen quality level"),
    ("house_age", 10, "+10 years older"),
    ("total_bath", 1, "+1 bathroom"),
    ("garage_cars", 1, "+1 garage space"),
]


def load_fitted():
    """Load the saved model and rebuild exactly the rows it was trained on."""
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    X_train, _, y_train, _ = get_split()
    X_fit, y_fit = drop_redundant(X_train), y_train
    if saved["large_houses_removed"]:
        keep = (X_fit[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()
        X_fit, y_fit = X_fit[keep], y_fit[keep]
    prep = model.regressor_.named_steps["prep"]
    lin = model.regressor_.named_steps["model"]
    Xt = prep.transform(X_fit)
    assert Xt.shape[1] == lin.coef_.shape[0], "model and rebuilt data do not match"
    assert np.allclose(np.log1p(model.predict(X_fit)), lin.predict(Xt)), \
        "rebuilt training rows do not reproduce the model's predictions"
    return saved, prep, lin, X_fit, y_fit, Xt


def pct(b):
    return (np.exp(b) - 1) * 100


def analyze():
    saved, prep, lin, X_fit, y_fit, Xt = load_fitted()
    n = len(Xt)
    names = list(Xt.columns)
    num_cols = list(prep.transformers_[0][2])
    nominal_cols = list(prep.transformers_[1][2])
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    enc = prep.named_transformers_["cat"].named_steps["onehot"]
    scale = pd.Series(scaler.scale_, index=num_cols)
    assert names[:len(num_cols)] == [f"num__{c}" for c in num_cols]

    # standard errors (classical OLS formula, on the log scale)
    y_log = np.log1p(np.asarray(y_fit, dtype=float))
    A = np.column_stack([np.ones(n), Xt.to_numpy(dtype=float)])
    beta = np.concatenate([[lin.intercept_], lin.coef_])
    resid = y_log - A @ beta
    sigma2 = float(resid @ resid) / (n - A.shape[1])
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    coef = pd.Series(lin.coef_, index=names)
    se = pd.Series(np.sqrt(np.diag(cov))[1:], index=names)

    # variance inflation factors from the inverse correlation matrix
    M = Xt.to_numpy(dtype=float)
    ok = M.std(axis=0) > 0
    C = np.corrcoef(M[:, ok], rowvar=False)
    try:
        inv = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(C)
    vif = pd.Series(np.nan, index=names)
    vif.loc[np.array(names)[ok]] = np.diag(inv)
    corr = pd.Series({nm: np.corrcoef(Xt[nm], y_log)[0, 1] for nm in names})

    rows = []
    for c in num_cols:
        nm = f"num__{c}"
        b, s, sd = coef[nm], se[nm], scale[c]
        rows.append({
            "feature": c, "std": sd, "coef_per_sd": b, "se_per_sd": s,
            "pct_per_sd": pct(b),
            "ci_low_pct": pct(b - Z * s), "ci_high_pct": pct(b + Z * s),
            "coef_per_unit": b / sd, "pct_per_unit": pct(b / sd),
            "vif": vif[nm], "corr_with_logprice": corr[nm],
        })
    num = pd.DataFrame(rows).set_index("feature")
    num["ci_excludes_zero"] = (num["ci_low_pct"] > 0) | (num["ci_high_pct"] < 0)
    num["sign_flip"] = ((np.sign(num["coef_per_sd"]) != np.sign(num["corr_with_logprice"]))
                        & (num["corr_with_logprice"].abs() > 0.2))
    num = num.reindex(num["coef_per_sd"].abs().sort_values(ascending=False).index)

    cat_names = names[len(num_cols):]
    rows, k = [], 0
    for i, col in enumerate(nominal_cols):
        cats = list(enc.categories_[i])
        drop = int(enc.drop_idx_[i])
        for j, level in enumerate(cats):
            if j == drop:
                continue
            nm = cat_names[k]
            k += 1
            assert nm == f"cat__{col}_{level}", f"unexpected column name {nm}"
            b, s = coef[nm], se[nm]
            rows.append({
                "column": col, "level": level, "reference": cats[drop],
                "n_rows": int(Xt[nm].sum()), "coef": b, "se": s,
                "pct_vs_reference": pct(b),
                "ci_low_pct": pct(b - Z * s), "ci_high_pct": pct(b + Z * s),
                "vif": vif[nm],
            })
    assert k == len(cat_names)
    cat = pd.DataFrame(rows)

    ex_rows = []
    for feat, amount, wording in EXAMPLES:
        if feat not in num.index:
            continue
        r = num.loc[feat]
        b = r["coef_per_unit"] * amount
        s = r["se_per_sd"] / r["std"] * amount
        ex_rows.append({
            "change": f"{feat}: {wording}",
            "pct_change_in_price": pct(b),
            "ci_low_pct": pct(b - Z * s), "ci_high_pct": pct(b + Z * s),
        })
    examples = pd.DataFrame(ex_rows).set_index("change")

    return {
        "num": num, "cat": cat, "examples": examples, "n": n,
        "features": len(names), "intercept": float(lin.intercept_),
        "sigma": float(np.sqrt(sigma2)),
        "large_removed": bool(saved["large_houses_removed"]),
        "dropped": saved["dropped_columns"],
    }


def block(df, cols=None, digits=2):
    d = df if cols is None else df[cols]
    d = d.round(digits)
    return f"{FENCE}\n{d.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def names_list(items):
    return ", ".join(f"`{x}`" for x in items) if len(items) else "none"


def main():
    r = analyze()
    num, cat, examples = r["num"], r["cat"], r["examples"]

    TABLES.mkdir(parents=True, exist_ok=True)
    num.to_csv(TABLES / "step_08_numeric_coefficients.csv")
    cat.to_csv(TABLES / "step_08_categorical_coefficients.csv", index=False)

    top = num.head(15)
    top_cols = ["std", "pct_per_sd", "ci_low_pct", "ci_high_pct", "pct_per_unit", "vif"]
    not_sig = num.index[~num["ci_excludes_zero"]].tolist()
    high_vif = num.loc[num["vif"] > 10, "vif"].sort_values(ascending=False).round(1)
    mid_vif = num.loc[(num["vif"] > 5) & (num["vif"] <= 10), "vif"].round(1)
    flips = num[num["sign_flip"]]

    big = cat[cat["n_rows"] >= RARE_MIN_ROWS].copy()
    big["feature"] = big["column"] + "=" + big["level"].astype(str)
    big = big.set_index("feature")
    top_cat = big.reindex(big["coef"].abs().sort_values(ascending=False).index).head(15)
    n_rare = int((cat["n_rows"] < RARE_MIN_ROWS).sum())
    cat_cols = ["reference", "n_rows", "pct_vs_reference", "ci_low_pct", "ci_high_pct"]
    nb = cat[cat["column"] == "neighborhood"].set_index("level").sort_values("pct_vs_reference")
    nb_ref = nb["reference"].iloc[0]

    print("== 1. MODEL ==")
    print(f"Trained on {r['n']} rows, {r['features']} features after preprocessing")
    print(f"Large houses removed from training: {r['large_removed']}")
    print(f"Residual standard deviation (log scale): {r['sigma']:.4f}")

    print("\n== 2. STRONGEST NUMERIC EFFECTS (per +1 standard deviation, 95% interval) ==")
    print(top[top_cols].round(2).to_string(float_format=lambda v: f"{v:.6g}"))

    print("\n== 3. PLAIN-ENGLISH EXAMPLES ==")
    print(examples.round(2).to_string(float_format=lambda v: f"{v:.6g}"))

    print("\n== 4. CAN WE TRUST THEM? ==")
    print(f"Numeric features whose 95% interval includes 0: {len(not_sig)} of {len(num)}")
    print("  ", not_sig if not_sig else "none")
    print("VIF above 10:", high_vif.to_dict() if len(high_vif) else "none")
    print("VIF between 5 and 10:", mid_vif.to_dict() if len(mid_vif) else "none")
    print("Sign flips (alone the feature correlates with price one way, in the model the other):")
    print("  ", flips.index.tolist() if len(flips) else "none")

    print("\n== 5. TEXT-COLUMN EFFECTS (differences from the reference level) ==")
    print(f"Dummy columns: {len(cat)} | with fewer than {RARE_MIN_ROWS} training rows: {n_rare}")
    print(top_cat[cat_cols].round(2).to_string(float_format=lambda v: f"{v:.6g}"))
    print(f"Neighborhood reference level: {nb_ref}")

    print(f"\nSaved CSVs in {TABLES.relative_to(ROOT)}/")

    bullets = "\n".join(
        f"- `{f}`: {row['pct_per_sd']:+.1f}% for +1 standard deviation "
        f"(std {row['std']:.4g}), 95% interval {row['ci_low_pct']:+.1f}% to "
        f"{row['ci_high_pct']:+.1f}%"
        for f, row in num.head(5).iterrows())
    vif_text = (
        f"- VIF above 10 (strong overlap with other features): "
        f"{', '.join(f'`{k}` ({v})' for k, v in high_vif.items()) if len(high_vif) else 'none'}\n"
        f"- VIF between 5 and 10: "
        f"{', '.join(f'`{k}` ({v})' for k, v in mid_vif.items()) if len(mid_vif) else 'none'}")
    flip_text = (
        f"Features whose coefficient has the opposite sign to their simple correlation with "
        f"price: {names_list(flips.index.tolist())}. When this happens the feature overlaps "
        f"with others, so its coefficient should not be read on its own."
        if len(flips) else
        "No feature has a coefficient with the opposite sign to its simple correlation with price.")
    scope = (f"The large houses (above {OUTLIER_LIMIT} sq ft) were removed from training, so "
             f"these statements apply to houses up to {OUTLIER_LIMIT} sq ft."
             if r["large_removed"] else
             "The large houses were kept in training.")

    text = f"""# Step 8: Interpreting Coefficients

Code: [`src/interpret.py`](../src/interpret.py) | Notebook: [`notebooks/08_interpretation.ipynb`](../notebooks/08_interpretation.ipynb)
Full tables: [`numeric`](tables/step_08_numeric_coefficients.csv), [`text columns`](tables/step_08_categorical_coefficients.csv)

This step describes the model as fitted on the training rows ({r["n"]} rows, {r["features"]} features after preprocessing). It uses no test data and reports no performance. {scope}

## How to read the numbers
- The target is `log(1 + saleprice)`, so a coefficient `b` is a **multiplicative** effect: price changes by `(exp(b) − 1) × 100` percent, holding the other features in the model fixed.
- Numeric features were standardized. `pct_per_sd` is the effect of **+1 standard deviation** of the feature. Dividing the coefficient by the standard deviation gives the effect **per real unit** (`pct_per_unit`): per sq ft, per quality level, per year.
- Text columns were one-hot encoded with one level dropped. A dummy coefficient is the percent difference between that level and the **reference level** of its column.
- Intervals are 95% confidence intervals from the classical OLS formula (residual standard deviation {r["sigma"]:.4f} on the log scale).

## Strongest numeric effects
{bullets}

Top 15 by size of effect (`std` is the feature's standard deviation, the unit for `pct_per_sd`):

{block(num.head(15), top_cols)}

![Numeric coefficients](figures/08_numeric_coefficients.png)

## In real units
{block(examples)}

Read each row as: two otherwise similar houses, one with the stated difference, differ in expected price by this percentage.

## Which coefficients can be trusted?
- **Distinguishable from zero:** {len(num) - len(not_sig)} of {len(num)} numeric features have a 95% interval that excludes 0. The rest: {names_list(not_sig)}. For these the data does not show a clear effect once the other features are included.
- **Overlap between features (VIF):**

{vif_text}

  A VIF above 5 to 10 means the feature is largely predictable from the others, so its coefficient is unstable and credit is split between overlapping features.

![VIF](figures/08_vif.png)

- **Sign check:** {flip_text}

## Text columns
- The table shows the 15 largest effects among levels with at least {RARE_MIN_ROWS} training rows. Each is a difference from the reference level in `reference`.
- {n_rare} of {len(cat)} dummy columns are built from fewer than {RARE_MIN_ROWS} training rows. Their coefficients rest on very few houses and should not be interpreted.

{block(top_cat, cat_cols)}

Neighborhood is the clearest example. The reference level is `{nb_ref}`; every row is the percent difference in price between that neighborhood and `{nb_ref}`, for otherwise similar houses:

{block(nb, ["n_rows", "pct_vs_reference", "ci_low_pct", "ci_high_pct"])}

![Neighborhood effects](figures/08_neighborhood_effects.png)

## Caveats
1. **Association, not causation.** A coefficient describes how prices differ between houses that are otherwise alike in the model. It does not say that adding a bathroom will raise a given house's price by that amount.
2. **Ordinal codes assume equal steps.** The quality columns were coded 0 to 5, so one level up is treated as the same size of change everywhere on the scale.
3. **Overlapping features split credit.** Look at the VIF before reading any single coefficient.
4. **The intervals assume the OLS conditions hold** (roughly constant error spread, independent errors). Residual plots in Step 10 will check this. If they fail, these intervals are too narrow.
5. **Rare levels are unreliable.** Dummy coefficients with few supporting rows are noise.
6. **Totals were kept in place of their parts** (Step 7). `gr_liv_area` and `total_bsmt_sf` therefore stand for total area, and the model cannot separate floors or finished from unfinished basement.

## Not done yet
- Performance on unseen data (Step 9) and residual diagnostics (Step 10).

## Next step
Step 9: Model evaluation
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
