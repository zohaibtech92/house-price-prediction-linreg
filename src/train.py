"""Step 7: model training.

Everything here uses the TRAINING split only. The test split is not touched until
Step 9. Cross-validation (5 folds) is used for every decision, and the whole
pipeline is re-fitted inside each fold, so nothing leaks between folds.

Run from anywhere:  python src/train.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

try:  # imported from the notebook (repo root on the path)
    from src.pipeline import (OUTLIER_COL, OUTLIER_LIMIT, SEED,
                              build_preprocessor, get_split)
except ModuleNotFoundError:  # run as a script from src/
    from pipeline import OUTLIER_COL, OUTLIER_LIMIT, SEED, build_preprocessor, get_split

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_07_training.md"
MODEL_PATH = ROOT / "models" / "ames_ols.joblib"
FENCE = "`" * 3

N_SPLITS = 5
RIDGE_ALPHAS = [1, 10, 30, 100]


# ---------- exact collinearity ----------
def find_column(X, *keywords):
    """Return the one column whose name contains all the keywords."""
    hits = [c for c in X.columns if all(k in c.lower() for k in keywords)]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one column containing {keywords}, found {hits}")
    return hits[0]


def component_columns(X):
    above = [find_column(X, "1st", "flr"), find_column(X, "2nd", "flr"),
             find_column(X, "low", "qual", "fin")]
    bsmt = [find_column(X, "bsmtfin", "sf_1"), find_column(X, "bsmtfin", "sf_2"),
            find_column(X, "bsmt", "unf")]
    return above, bsmt


def redundant_columns(X):
    """The six component columns that are exact parts of two total columns."""
    above, bsmt = component_columns(X)
    return above + bsmt


def drop_redundant(X):
    """Apply the same column drop to any feature table (train, test, ...)."""
    return X.drop(columns=redundant_columns(X))


def identity_table(X):
    above, bsmt = component_columns(X)
    rows = {
        f"gr_liv_area - ({' + '.join(above)})":
            float((X["gr_liv_area"] - X[above].sum(axis=1)).abs().max()),
        f"total_bsmt_sf - ({' + '.join(bsmt)})":
            float((X["total_bsmt_sf"] - X[bsmt].sum(axis=1)).abs().max()),
    }
    return pd.DataFrame({"max_abs_difference": rows})


def collinearity_report(X):
    """Rank of the design matrix (with intercept) and the columns involved in any dependency."""
    Xt = build_preprocessor(X).fit_transform(X)
    A = np.column_stack([np.ones(len(Xt)), Xt.to_numpy(dtype=float)])
    names = ["intercept"] + list(Xt.columns)
    _, s, Vt = np.linalg.svd(A, full_matrices=False)
    null_idx = np.where(s <= s.max() * 1e-9)[0]
    involved = set()
    for idx in null_idx:
        involved.update(names[i] for i in np.where(np.abs(Vt[idx]) > 0.05)[0])
    return {
        "columns": len(names),
        "rank": len(names) - len(null_idx),
        "deficiency": int(len(null_idx)),
        "involved": sorted(involved),
    }


# ---------- model and cross-validation ----------
def make_model(X, estimator):
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def rmse_log(y_true, y_pred):
    d = np.log1p(np.asarray(y_true)) - np.log1p(np.asarray(y_pred))
    return float(np.sqrt(np.mean(d ** 2)))


def rmse_usd(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def run_cv(X, y, estimator_factory, drop_large):
    """5-fold CV. If drop_large, large houses are removed from the TRAINING part of each
    fold only; validation rows are identical either way, so variants are comparable."""
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rows = []
    oof = pd.Series(index=X.index, dtype=float)
    for k, (tr, va) in enumerate(kf.split(X), start=1):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        if drop_large:
            keep = (Xtr[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()
            Xtr, ytr = Xtr[keep], ytr[keep]
        model = make_model(Xtr, estimator_factory()).fit(Xtr, ytr)
        Xva, yva = X.iloc[va], y.iloc[va].to_numpy()
        pred = np.asarray(model.predict(Xva)).ravel()
        oof.iloc[va] = pred
        small = (Xva[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()
        rows.append({
            "fold": k,
            "rmse_log_all": rmse_log(yva, pred),
            "rmse_log_small": rmse_log(yva[small], pred[small]),
            "rmse_usd_all": rmse_usd(yva, pred),
            "rmse_usd_small": rmse_usd(yva[small], pred[small]),
        })
    return pd.DataFrame(rows).set_index("fold"), oof


def summarize(results):
    rows = {}
    for name, (cv, _) in results.items():
        rows[name] = {
            "rmse_log_all": cv["rmse_log_all"].mean(),
            "rmse_log_small": cv["rmse_log_small"].mean(),
            "rmse_usd_all": cv["rmse_usd_all"].mean(),
            "rmse_usd_small": cv["rmse_usd_small"].mean(),
            "fold_std_log_small": cv["rmse_log_small"].std(),
        }
    return pd.DataFrame(rows).T


def run_experiments():
    X_train, X_test, y_train, y_test = get_split()

    ident = identity_table(X_train)
    before = collinearity_report(X_train)
    dropped = redundant_columns(X_train)
    Xd = X_train.drop(columns=dropped)
    after = collinearity_report(Xd)

    outlier_cmp = {
        "OLS, all training rows": run_cv(Xd, y_train, LinearRegression, False),
        "OLS, large houses removed from training": run_cv(Xd, y_train, LinearRegression, True),
    }
    outlier_summary = summarize(outlier_cmp)
    names = list(outlier_cmp)
    drop_large = bool(outlier_summary.loc[names[1], "rmse_log_small"]
                      < outlier_summary.loc[names[0], "rmse_log_small"])
    chosen_name = names[1] if drop_large else names[0]

    reg_cmp = {"OLS (chosen training rows)": outlier_cmp[chosen_name]}
    for a in RIDGE_ALPHAS:
        reg_cmp[f"Ridge alpha={a}"] = run_cv(
            Xd, y_train, lambda a=a: Ridge(alpha=a), drop_large)
    reg_summary = summarize(reg_cmp)

    if drop_large:
        keep = (Xd[OUTLIER_COL] <= OUTLIER_LIMIT).to_numpy()
        X_fit, y_fit = Xd[keep], y_train[keep]
    else:
        X_fit, y_fit = Xd, y_train
    final = make_model(X_fit, LinearRegression()).fit(X_fit, y_fit)
    fitted = np.asarray(final.predict(X_fit)).ravel()
    lin = final.regressor_.named_steps["model"]
    final_info = {
        "rows": len(X_fit),
        "features": int(lin.coef_.shape[0]),
        "rank": int(lin.rank_),
        "intercept": float(lin.intercept_),
        "train_rmse_log": rmse_log(y_fit, fitted),
        "train_r2_log": float(r2_score(np.log1p(y_fit), np.log1p(fitted))),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "dropped_columns": dropped,
                 "large_houses_removed": drop_large}, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)["model"]
    assert np.allclose(reloaded.predict(X_fit.head(20)), fitted[:20]), \
        "reloaded model gives different predictions"

    return {
        "y_train": y_train, "ident": ident, "before": before, "after": after,
        "dropped": dropped, "outlier_cmp": outlier_cmp,
        "outlier_summary": outlier_summary, "drop_large": drop_large,
        "chosen_name": chosen_name, "reg_cmp": reg_cmp, "reg_summary": reg_summary,
        "final_info": final_info, "oof_chosen": outlier_cmp[chosen_name][1],
        "n_train": len(X_train),
    }


# ---------- output ----------
def block(df):
    return f"{FENCE}\n{df.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def main():
    r = run_experiments()
    fmt = lambda v: f"{v:.6g}"
    names = list(r["outlier_cmp"])
    osum, rsum, fi = r["outlier_summary"], r["reg_summary"], r["final_info"]

    s_all = osum.loc[names[0], "rmse_log_small"]
    s_drop = osum.loc[names[1], "rmse_log_small"]
    if r["drop_large"]:
        outlier_text = (
            f"Removing the large houses from the training folds lowered the mean validation "
            f"RMSE (log scale) on houses up to {OUTLIER_LIMIT} sq ft from {s_all:.4f} to "
            f"{s_drop:.4f}. They are therefore removed from the training rows of the final "
            f"model, so the model is meant for houses up to {OUTLIER_LIMIT} sq ft.")
    else:
        outlier_text = (
            f"Removing the large houses from the training folds did not lower the mean "
            f"validation RMSE (log scale) on houses up to {OUTLIER_LIMIT} sq ft "
            f"({s_all:.4f} without removal vs {s_drop:.4f} with removal), so they stay in "
            f"the training rows.")

    ols_name = rsum.index[0]
    ols_score = rsum.loc[ols_name, "rmse_log_small"]
    se = rsum.loc[ols_name, "fold_std_log_small"] / np.sqrt(N_SPLITS)
    ridge_rows = rsum.iloc[1:]
    best = ridge_rows["rmse_log_small"].idxmin()
    best_score = ridge_rows.loc[best, "rmse_log_small"]
    if best_score < ols_score - se:
        pct = (ols_score - best_score) / ols_score * 100
        ridge_text = (
            f"The best Ridge variant ({best}) has a mean validation RMSE (log scale) of "
            f"{best_score:.4f} against {ols_score:.4f} for OLS, an improvement of {pct:.1f}%. "
            f"That is larger than one standard error of the OLS fold scores ({se:.4f}), so "
            f"regularization may help. Step 9 will revisit this.")
    else:
        ridge_text = (
            f"The best Ridge variant ({best}) scores {best_score:.4f} against {ols_score:.4f} "
            f"for OLS (log scale). It is not better by more than one standard error of the "
            f"OLS fold scores ({se:.4f}), so regularization gives no clear gain here.")

    before, after = r["before"], r["after"]
    print("== 1. EXACT COLLINEARITY CHECK (before dropping columns) ==")
    print(r["ident"].to_string(float_format=fmt))
    print(f"Design matrix columns (with intercept): {before['columns']} | "
          f"rank: {before['rank']} | rank deficiency: {before['deficiency']}")
    print("Columns involved:", before["involved"])

    print("\n== 2. AFTER DROPPING THE SIX COMPONENT COLUMNS ==")
    print("Dropped:", r["dropped"])
    print(f"Design matrix columns (with intercept): {after['columns']} | "
          f"rank: {after['rank']} | rank deficiency: {after['deficiency']}")
    if after["deficiency"]:
        print("WARNING: still rank deficient. Involved:", after["involved"])

    print(f"\n== 3. CROSS-VALIDATION: LARGE HOUSES ({N_SPLITS} folds) ==")
    print(osum.to_string(float_format=fmt))
    print(outlier_text)

    print("\n== 4. CROSS-VALIDATION: OLS vs RIDGE ==")
    print(rsum.to_string(float_format=fmt))
    print(ridge_text)

    print("\n== 5. FINAL OLS MODEL ==")
    print(f"Trained on {fi['rows']} rows with {fi['features']} features "
          f"(rank {fi['rank']}), intercept {fi['intercept']:.4f}")
    print(f"Training fit, in-sample: RMSE (log) {fi['train_rmse_log']:.4f}, "
          f"R2 (log) {fi['train_r2_log']:.4f}")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} and checked it reloads correctly.")

    text = f"""# Step 7: Model Training

Code: [`src/train.py`](../src/train.py) | Notebook: [`notebooks/07_training.ipynb`](../notebooks/07_training.ipynb)
Model: `models/ames_ols.joblib` (not committed; regenerate with `python src/train.py`)

Everything in this step uses the **training split only** ({r["n_train"]} rows). The test split is not touched until Step 9. All comparisons use {N_SPLITS}-fold cross-validation (CV), and the whole pipeline (imputation, scaling, encoding, model) is re-fitted inside every fold. The error metric is RMSE on the log scale, which is what the model optimizes, plus RMSE in dollars for context.

## Exact collinearity found and fixed
Two columns are exact sums of other columns. The table shows the largest absolute difference between each total and the sum of its parts across all training rows (0 means the identity holds exactly):

{block(r["ident"])}

- Before any change, the design matrix (with intercept) had {before["columns"]} columns and rank {before["rank"]}, a rank deficiency of {before["deficiency"]}.
- Columns involved in the dependencies: {", ".join(f"`{c}`" for c in before["involved"])}.
- When columns are exact sums of each other, a linear regression cannot separate their coefficients. Predictions are unaffected but the coefficients are arbitrary, which defeats the purpose of interpreting them in Step 8.
- **Decision:** keep the totals (`gr_liv_area`, `total_bsmt_sf`) and drop their six components: {", ".join(f"`{c}`" for c in r["dropped"])}.
- After the drop: {after["columns"]} columns, rank {after["rank"]}, rank deficiency {after["deficiency"]}.
- Limitation: the model no longer sees the split between floors or between finished and unfinished basement area. That could be tested later as an alternative (keep the components, drop the totals).
- This column drop must be applied to the test split too (`drop_redundant` in `src/train.py`).
- This was missed in Step 4, where only the year and bathroom columns were handled.

## Large houses: remove from training or not?
Rule, fixed before looking at results: remove houses above {OUTLIER_LIMIT} sq ft from the **training** rows only if that lowers the mean CV error on validation houses up to {OUTLIER_LIMIT} sq ft. Validation rows are identical in both variants. Metrics ending in `_all` use every validation row, `_small` only houses up to {OUTLIER_LIMIT} sq ft:

{block(osum)}

{outlier_text}

## OLS vs Ridge (for context)
Ridge (regularized linear regression) was compared with plain OLS using the same folds and the training rows chosen above:

{block(rsum)}

{ridge_text}

**Final model: plain OLS.** The goal of this project is to interpret coefficients, and OLS coefficients have a direct meaning. Ridge was evaluated for context only.

![CV fold scores](figures/07_cv_fold_scores.png)

## Final model
- Trained on {fi["rows"]} rows with {fi["features"]} features after preprocessing (rank {fi["rank"]}, so no exact collinearity remains in the model matrix), intercept {fi["intercept"]:.4f} (log scale).
- In-sample training fit: RMSE (log) {fi["train_rmse_log"]:.4f}, R² (log) {fi["train_r2_log"]:.4f}. This is **not** a performance estimate. It only shows how well the model fits the rows it was trained on. Compare it with the CV RMSE above, which is measured on rows the model did not see.
- The saved model reloads and reproduces its predictions.

![Out-of-fold predictions](figures/07_out_of_fold_predictions.png)

## Not done yet
- Coefficients have not been interpreted (Step 8).
- The test split has not been used (Step 9).

## Next step
Step 8: Interpreting coefficients
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"\nWrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
