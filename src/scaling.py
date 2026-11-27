"""Step 5: feature scaling (illustration and decisions).

Nothing here is saved as data. Scalers are fitted on all rows ONLY to illustrate
what they do. In the real pipeline (Step 6) the scaler is fitted on the training
split only.

Run from anywhere:  python src/scaling.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

try:  # imported from the notebook (repo root on the path)
    from src.features import STEP4, TARGET, load_processed, require
except ModuleNotFoundError:  # run as a script from src/
    from features import STEP4, TARGET, load_processed, require

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_05_scaling.md"
FENCE = "`" * 3

ILLUSTRATION_COLUMN = "lot_area"
DEMO_FEATURES = [
    "lot_area", "gr_liv_area", "total_bsmt_sf", "garage_area",
    "house_age", "total_bath", "overall_qual",
]
DOMINATED_THRESHOLD = 0.95


def numeric_features(df):
    return df.drop(columns=TARGET).select_dtypes(include="number")


def scale_table(df):
    """Min, max and standard deviation of every numeric feature."""
    X = numeric_features(df)
    table = pd.DataFrame({"min": X.min(), "max": X.max(), "std": X.std()})
    return table.sort_values("std", ascending=False)


def dominated_columns(df, threshold=DOMINATED_THRESHOLD):
    """Numeric columns where one single value covers almost every row."""
    X = numeric_features(df)
    share = X.apply(lambda s: s.value_counts(normalize=True).iloc[0])
    return share[share > threshold].sort_values(ascending=False).round(3)


def scaler_comparison(df, col=ILLUSTRATION_COLUMN):
    """Apply three scalers to one skewed column (illustration only)."""
    require(df, [col])
    x = df[[col]]
    versions = {
        "original": x[col].to_numpy(dtype=float),
        "StandardScaler": StandardScaler().fit_transform(x)[:, 0],
        "MinMaxScaler": MinMaxScaler().fit_transform(x)[:, 0],
        "RobustScaler": RobustScaler().fit_transform(x)[:, 0],
    }
    rows = []
    for name, v in versions.items():
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        rows.append({
            "version": name, "min": v.min(), "max": v.max(), "mean": v.mean(),
            "std": v.std(), "median": med, "iqr": q3 - q1,
        })
    table = pd.DataFrame(rows).set_index("version")
    share_low = float((versions["MinMaxScaler"] < 0.1).mean() * 100)
    return versions, table, share_low


def coefficient_demo(df):
    """Fit OLS and Ridge on raw and on standardized features (in-sample, illustration)."""
    require(df, DEMO_FEATURES + [TARGET])
    X = df[DEMO_FEATURES]
    y = np.log1p(df[TARGET])
    std = X.std(ddof=0)  # StandardScaler uses the population standard deviation
    Xs = StandardScaler().fit_transform(X)

    ols_raw = LinearRegression().fit(X, y)
    ols_std = LinearRegression().fit(Xs, y)
    ridge_raw = Ridge(alpha=10).fit(X, y)
    ridge_std = Ridge(alpha=10).fit(Xs, y)

    table = pd.DataFrame({
        "feature_std": std.values,
        "coef_raw": ols_raw.coef_,
        "coef_standardized": ols_std.coef_,
        "standardized_converted_back": ols_std.coef_ / std.values,
    }, index=DEMO_FEATURES)
    table["rank_by_raw"] = table["coef_raw"].abs().rank(ascending=False).astype(int)
    table["rank_by_standardized"] = (
        table["coef_standardized"].abs().rank(ascending=False).astype(int))

    diff_ols = float(np.abs(ols_raw.predict(X) - ols_std.predict(Xs)).max())
    diff_ridge = float(np.abs(ridge_raw.predict(X) - ridge_std.predict(Xs)).max())
    return table, diff_ols, diff_ridge


def block(df):
    return f"{FENCE}\n{df.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def main():
    df = load_processed(STEP4)
    require(df, [TARGET])

    st = scale_table(df)
    nonzero = st[st["std"] > 0]
    zero_var = st.index[st["std"] == 0].tolist()
    ratio = nonzero["std"].max() / nonzero["std"].min()
    largest, smallest = nonzero.head(5), nonzero.tail(5)
    dom = dominated_columns(df)

    versions, comp, share_low = scaler_comparison(df)
    coef, d_ols, d_ridge = coefficient_demo(df)

    print("== 1. SCALE DIFFERENCES BETWEEN FEATURES ==")
    print(f"Numeric features: {len(st)}")
    print("Largest standard deviations:")
    print(largest.to_string(float_format=lambda v: f"{v:.6g}"))
    print("Smallest standard deviations:")
    print(smallest.to_string(float_format=lambda v: f"{v:.6g}"))
    print(f"Ratio of largest to smallest std: {ratio:,.0f}")
    print("Constant columns (std = 0):", zero_var if zero_var else "none")
    print(f"Columns where one value covers more than {DOMINATED_THRESHOLD:.0%} of rows:")
    print(dom.to_string() if len(dom) else "none")

    print(f"\n== 2. SCALERS COMPARED ON {ILLUSTRATION_COLUMN} ==")
    print(comp.to_string(float_format=lambda v: f"{v:.6g}"))
    print(f"After MinMaxScaler, {share_low:.1f}% of rows are below 0.1")

    print("\n== 3. COEFFICIENTS: RAW VS STANDARDIZED (OLS, log price, in-sample) ==")
    print(coef.to_string(float_format=lambda v: f"{v:.6g}"))
    print(f"\nMax difference in predictions, OLS raw vs standardized:   {d_ols:.3g}")
    print(f"Max difference in predictions, Ridge raw vs standardized: {d_ridge:.3g}")

    if len(dom):
        dom_text = (f"These numeric columns have one value in more than "
                    f"{DOMINATED_THRESHOLD:.0%} of rows:\n\n{block(dom.to_frame('share_of_most_common_value'))}\n\n"
                    "After standardizing, the rare rows that differ get very large values, so "
                    "the coefficients of these columns rest on few houses.")
    else:
        dom_text = (f"No numeric column has one value in more than "
                    f"{DOMINATED_THRESHOLD:.0%} of rows.")

    text = f"""# Step 5: Feature Scaling

Code: [`src/scaling.py`](../src/scaling.py) | Notebook: [`notebooks/05_scaling.ipynb`](../notebooks/05_scaling.ipynb)
Input: `data/processed/ames_step4.csv`. **No new data file is saved in this step.**

## Why scale, and what scaling does not change
- Plain linear regression (OLS) predicts the same values with or without scaling. In the demonstration below, OLS predictions on raw and on standardized features differ by at most {d_ols:.3g} (log-price units), which is rounding error.
- Scaling changes the size and units of the coefficients, which matters for comparing features, for regularization (Ridge/Lasso) and for gradient-based solvers.
- A scaler learns statistics (mean, standard deviation) from the data. To avoid leaking information from the test set, it is fitted on the training split only, inside the Step 6 pipeline. Fitting scalers on all rows here is for illustration only.

## How different the feature scales are
- {len(st)} numeric features. The largest standard deviation is about {ratio:,.0f} times the smallest.
- Constant columns (std = 0): {", ".join(f"`{c}`" for c in zero_var) if zero_var else "none"}.

Largest standard deviations:

{block(largest)}

Smallest standard deviations:

{block(smallest)}

{dom_text}

![Feature scale differences](figures/05_feature_scale_differences.png)

## Scalers compared on `{ILLUSTRATION_COLUMN}`
{block(comp)}

- `StandardScaler`: subtracts the mean and divides by the standard deviation (mean 0, std 1).
- `MinMaxScaler`: maps the minimum to 0 and the maximum to 1. Because of extreme values, {share_low:.1f}% of rows end up below 0.1, so one extreme value squeezes most of the data into a narrow band.
- `RobustScaler`: subtracts the median and divides by the interquartile range, so extreme values affect it less.
- All three are linear transformations. They change the units but not the shape of the distribution, so they do **not** fix skew. Handling skewed features (for example with a log transform) is a separate choice.

![Scaler comparison](figures/05_scaler_comparison.png)

## Coefficients: raw vs standardized
A linear model was fitted on 7 features with `log(1 + saleprice)` as the target, once on raw features and once on standardized features. This is in-sample and for illustration only. No performance is being reported.

{block(coef)}

- `coef_raw` is the change in log price per **one unit** of the feature (one sq ft, one quality level, one bathroom). With a log target, the coefficient times 100 is roughly the percent change in price per unit.
- `coef_standardized` is the change in log price per **one standard deviation** of the feature. Dividing it by `feature_std` gives back `coef_raw`, as the last column shows.
- Ranking by raw coefficient ranks features by their units, not by their effect: compare `rank_by_raw` with `rank_by_standardized`.
- Ridge (alpha = 10) on raw and on standardized features gives predictions that differ by up to {d_ridge:.3g} (log-price units), so for regularized models scaling changes the result, while for OLS it does not.

![Coefficients raw vs standardized](figures/05_coefficients_raw_vs_standardized.png)

## Decisions for the Step 6 pipeline
1. Scale all non-dummy numeric features (continuous, counts and ordinal codes such as `overall_qual`) with `StandardScaler`.
2. Do **not** scale one-hot dummy columns. They stay 0/1 so each coefficient reads as the difference from the reference category.
3. Do **not** scale the target. It will only be log-transformed (`log(1 + saleprice)`).
4. Fit the scaler on the training split only and apply it to the test split with `transform`.
5. Pipeline order: numeric columns are imputed then scaled; text columns are imputed then one-hot encoded.
6. Interpretation in Step 8: a standardized coefficient is the effect of +1 standard deviation of the feature (training-split standard deviation). Divide by that standard deviation to get the effect per raw unit.

## Limitations to revisit
- Many features are right-skewed, and standardizing does not change that. If the residual plots in Step 10 show curvature, try log-transforming the skewed features.
- Standardized coefficients of correlated features (for example garage columns) are still unstable, and scaling does not fix multicollinearity.

## Next step
Step 6: Train/test split and the modelling pipeline
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"\nWrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
