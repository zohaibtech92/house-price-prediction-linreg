"""Step 6: train/test split and the modelling pipeline.

The split is deterministic (fixed seed). The pipeline contains everything that learns
from the data (imputation, scaling, one-hot encoding), so it is fitted on the
training rows only. The model itself is trained in Step 7.

Run from anywhere:  python src/pipeline.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # imported from the notebook (repo root on the path)
    from src.features import STEP4, TARGET, load_processed, require
except ModuleNotFoundError:  # run as a script from src/
    from features import STEP4, TARGET, load_processed, require

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "step_06_pipeline.md"
FENCE = "`" * 3

SEED = 42
TEST_SIZE = 0.2
OUTLIER_COL = "gr_liv_area"
OUTLIER_LIMIT = 4000


def get_split():
    """Deterministic 80/20 split. Returns X_train, X_test, y_train, y_test."""
    df = load_processed(STEP4)
    require(df, [TARGET])
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def build_preprocessor(X):
    """Impute + scale numeric columns, impute + one-hot encode text columns."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    nominal = X.select_dtypes(exclude="number").columns.tolist()
    assert set(numeric + nominal) == set(X.columns), "some columns are in neither group"

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", nominal_pipe, nominal),
    ])
    prep.set_output(transform="pandas")
    return prep


def build_model(X):
    """Full model: preprocessing + linear regression on log(1 + price)."""
    pipe = Pipeline([
        ("prep", build_preprocessor(X)),
        ("model", LinearRegression()),
    ])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def split_summary(y_train, y_test):
    rows = {}
    for name, y in [("train", y_train), ("test", y_test)]:
        rows[name] = {
            "rows": len(y), "mean": y.mean(), "median": y.median(),
            "std": y.std(), "skew": y.skew(), "min": y.min(), "max": y.max(),
        }
    return pd.DataFrame(rows).T


def unseen_levels(X_train, X_test):
    """Category levels that appear in the test split but not in the training split."""
    rows = []
    for c in X_train.select_dtypes(exclude="number").columns:
        new = sorted(set(X_test[c].dropna()) - set(X_train[c].dropna()))
        for level in new:
            rows.append({"column": c, "level": level,
                         "test_rows": int((X_test[c] == level).sum())})
    return pd.DataFrame(rows, columns=["column", "level", "test_rows"])


def outlier_counts(X_train, X_test):
    return (int((X_train[OUTLIER_COL] > OUTLIER_LIMIT).sum()),
            int((X_test[OUTLIER_COL] > OUTLIER_LIMIT).sum()))


def fit_check(X_train, X_test):
    """Fit ONLY the preprocessing on the training rows and verify there is no leakage."""
    X_all = pd.concat([X_train, X_test])
    prep = build_preprocessor(X_train)
    Xt_train = prep.fit_transform(X_train)
    Xt_test = prep.transform(X_test)

    assert not Xt_train.isna().any().any(), "NaN left in transformed training data"
    assert not Xt_test.isna().any().any(), "NaN left in transformed test data"
    assert list(Xt_train.columns) == list(Xt_test.columns), "train/test columns differ"

    num_cols = list(prep.transformers_[0][2])
    nominal_cols = list(prep.transformers_[1][2])
    num_pipe = prep.named_transformers_["num"]
    scaler, imputer = num_pipe.named_steps["scale"], num_pipe.named_steps["impute"]
    i, j = num_cols.index("lot_area"), num_cols.index("lot_frontage")

    leak = pd.DataFrame([
        {"statistic": "lot_area mean (used by scaler)",
         "pipeline_used": scaler.mean_[i],
         "train_rows": X_train["lot_area"].mean(),
         "all_rows": X_all["lot_area"].mean()},
        {"statistic": "lot_frontage median (used by imputer)",
         "pipeline_used": imputer.statistics_[j],
         "train_rows": X_train["lot_frontage"].median(),
         "all_rows": X_all["lot_frontage"].median()},
    ]).set_index("statistic")
    assert np.allclose(leak["pipeline_used"], leak["train_rows"]), \
        "the pipeline used statistics from outside the training split"

    num_names = [c for c in Xt_train.columns if c.startswith("num__")]
    return {
        "prep": prep,
        "Xt_train": Xt_train,
        "Xt_test": Xt_test,
        "leak": leak,
        "train_means": Xt_train[num_names].mean(),
        "test_means": Xt_test[num_names].mean(),
        "n_numeric": len(num_cols),
        "n_nominal": len(nominal_cols),
        "n_dummies": Xt_train.shape[1] - len(num_cols),
        "max_dummies": int(sum(X_all[c].nunique() - 1 for c in nominal_cols)),
    }


def block(df):
    return f"{FENCE}\n{df.to_string(float_format=lambda v: f'{v:.6g}')}\n{FENCE}"


def main():
    X_train, X_test, y_train, y_test = get_split()
    summary = split_summary(y_train, y_test)
    res = fit_check(X_train, X_test)
    unseen = unseen_levels(X_train, X_test)
    out_train, out_test = outlier_counts(X_train, X_test)
    model = build_model(X_train)
    steps = list(model.regressor.named_steps)

    fmt = lambda v: f"{v:.6g}"
    print("== 1. SPLIT ==")
    print(f"Test size {TEST_SIZE}, random_state {SEED}")
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(summary.to_string(float_format=fmt))

    print("\n== 2. PIPELINE ==")
    print("Model object built (not fitted). Steps:", steps)
    print(f"Numeric columns: {res['n_numeric']} | Text columns: {res['n_nominal']}")

    print("\n== 3. LEAKAGE CHECK (preprocessing fitted on training rows only) ==")
    print(res["leak"].to_string(float_format=fmt))
    print("The pipeline's statistics match the training rows: check passed.")

    print("\n== 4. AFTER TRANSFORMATION ==")
    print(f"Training matrix: {res['Xt_train'].shape} | Test matrix: {res['Xt_test'].shape}")
    print(f"Numeric features: {res['n_numeric']} | One-hot columns: {res['n_dummies']} "
          f"(at most {res['max_dummies']} possible)")
    print(f"Largest |mean| of a scaled feature, train: {res['train_means'].abs().max():.3g}")
    print(f"Largest |mean| of a scaled feature, test:  {res['test_means'].abs().max():.3g}")
    print("No missing values left in either matrix.")

    print("\n== 5. CATEGORY LEVELS SEEN ONLY IN THE TEST SPLIT ==")
    print(unseen.to_string(index=False) if len(unseen) else "none")

    print(f"\n== 6. HOUSES WITH {OUTLIER_COL} > {OUTLIER_LIMIT} ==")
    print(f"In train: {out_train} | In test: {out_test}")

    if len(unseen):
        unseen_text = (f"These levels appear in the test split but never in the training "
                       f"split:\n\n{block(unseen)}\n\nThe encoder gives them all zeros in "
                       "their dummy columns, which is the same as the reference category.")
    else:
        unseen_text = "Every category level in the test split also appears in the training split."

    text = f"""# Step 6: Train/Test Split and the Modelling Pipeline

Code: [`src/pipeline.py`](../src/pipeline.py) | Notebook: [`notebooks/06_pipeline.ipynb`](../notebooks/06_pipeline.ipynb)
Input: `data/processed/ames_step4.csv`. **No new data file is saved**: the split is recreated with `get_split()`.

## Split design
- {int((1 - TEST_SIZE) * 100)}% train / {int(TEST_SIZE * 100)}% test, `random_state={SEED}`: {len(X_train)} training rows and {len(X_test)} test rows.
- The split happens **before** anything is fitted. The test rows must not influence imputation, scaling, encoding or the model, otherwise the test score would be too optimistic (data leakage).
- The test split is not touched again until the final evaluation in Step 9.
- The split is random, not by date. The data covers sales from 2006 to 2010, so a random split mixes years. A model meant to predict future sales would be tested on later years instead. For this learning project a random split is fine.
- Price distribution in each split (the two should look similar):

{block(summary)}

![Train vs test price distribution](figures/06_train_test_price_distribution.png)

## The pipeline
| Part | What it does | Fitted on |
|---|---|---|
| Numeric columns ({res["n_numeric"]}) | median imputation, then `StandardScaler` | training rows |
| Text columns ({res["n_nominal"]}) | most-frequent imputation, then `OneHotEncoder(drop="first", handle_unknown="ignore")` | training rows |
| Target | `log(1 + saleprice)`; predictions are converted back with `expm1` | not learned |
| Model | `LinearRegression` | training rows (Step 7) |

- `drop="first"` removes one level per text column as the reference category, so dummy coefficients read as differences from that level and the dummies are not collinear with the intercept.
- `handle_unknown="ignore"` keeps the pipeline from crashing if the test data has a category level the training data never saw.
- The target is transformed inside `TransformedTargetRegressor`, so the log transform and its inverse can't be forgotten or applied twice.

## Leakage check
The preprocessing was fitted on the training rows only, then the statistics it learned were compared with those of the training rows and of all rows:

{block(res["leak"])}

The `pipeline_used` column equals `train_rows` (the code stops with an error otherwise). It differs from `all_rows` wherever the test rows would have changed the statistic.

## After transformation
- Training matrix: {res["Xt_train"].shape[0]} rows × {res["Xt_train"].shape[1]} columns ({res["n_numeric"]} numeric + {res["n_dummies"]} one-hot columns; at most {res["max_dummies"]} one-hot columns are possible, fewer when a rare level is missing from the training split).
- Test matrix: {res["Xt_test"].shape[0]} rows × {res["Xt_test"].shape[1]} columns, with the same columns in the same order.
- No missing values remain in either matrix.
- Scaled numeric features have mean 0 on the training split by construction (largest absolute mean: {res["train_means"].abs().max():.3g}). On the test split the means are close to but not exactly 0 (largest absolute mean: {res["test_means"].abs().max():.3g}). That small difference is expected and correct, because the test rows were scaled with the training statistics.

![Scaled feature means, test split](figures/06_test_feature_means.png)

## Category levels seen only in the test split
{unseen_text}

## Large houses
{OUTLIER_COL} above {OUTLIER_LIMIT}: {out_train} in the training split and {out_test} in the test split. Step 7 will compare the model with and without these houses by removing them from the **training rows only**. The test split is never edited.

## Not done yet
- The model has not been fitted (Step 7) and nothing has been evaluated (Step 9).

## Next step
Step 7: Model training
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"\nWrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
