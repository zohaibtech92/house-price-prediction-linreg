"""Step 11: generate the project README from the real results.

Every number in the README is computed here from the model and the data. Nothing is
typed by hand, so the README cannot drift out of sync with the results.

Run from anywhere:  python src/make_readme.py
"""
import sys
from pathlib import Path

import pandas as pd

try:  # imported from the notebook (repo root on the path)
    from src.cleaning import RAW
    from src.evaluate import compare, evaluate
    from src.interpret import analyze
    from src.pipeline import OUTLIER_LIMIT, SEED, TEST_SIZE
    from src.residuals import (CURV_LIMIT, KURT_LIMIT, SKEW_LIMIT, SPREAD_HIGH,
                               SPREAD_LOW, diagnose)
except ModuleNotFoundError:  # run as a script from src/
    from cleaning import RAW
    from evaluate import compare, evaluate
    from interpret import analyze
    from pipeline import OUTLIER_LIMIT, SEED, TEST_SIZE
    from residuals import (CURV_LIMIT, KURT_LIMIT, SKEW_LIMIT, SPREAD_HIGH,
                           SPREAD_LOW, diagnose)

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
FENCE = "`" * 3
REPO_URL = "https://github.com/zohaibtech92/house-price-prediction-linreg.git"


def main():
    ev, rs, an = evaluate(), diagnose(), analyze()
    n_rows = len(pd.read_csv(RAW))
    py = sys.version.split()[0]

    ms = ev["metrics_small"]
    fin = ms.loc["Final OLS"]
    med = ms.loc["Training median"]
    lo, hi = ev["ci"].loc["rmse_log", "ci_low"], ev["ci"].loc["rmse_log", "ci_high"]
    vs_median = compare(fin["rmse_log"], med["rmse_log"])
    scope_text = (f"{ev['n_scope']} of {ev['n_test']} test houses (those up to "
                  f"{OUTLIER_LIMIT:,} sq ft)" if ev["n_large_test"] else
                  f"all {ev['n_test']} test houses")

    headline = (
        f"On {ev['n_scope']} held-out houses, the model's typical miss is "
        f"{fin['median_pct_error']:.1f}% (median absolute percentage error). "
        f"{fin['within_10pct']:.0f}% of houses are predicted within 10% of their actual sale "
        f"price and {fin['within_20pct']:.0f}% within 20%. RMSE on the log scale is "
        f"{fin['rmse_log']:.3f} (95% bootstrap interval {lo:.3f} to {hi:.3f}), "
        f"{vs_median} than always predicting the median price.")

    metric_rows = "\n".join(
        f"| {name} | {r['rmse_log']:.3f} | {r['median_pct_error']:.1f}% | "
        f"{r['within_10pct']:.0f}% | {r['within_20pct']:.0f}% | {r['mae_usd']:,.0f} |"
        for name, r in ms.iterrows())

    robust, num = rs["robust"], an["num"]
    effect_bullets = "\n".join(
        f"- `{f}`: {row['pct_per_sd']:+.1f}% price for +1 standard deviation "
        f"(std {num.loc[f, 'std']:.4g}); 95% interval {row['robust_low']:+.1f}% to "
        f"{row['robust_high']:+.1f}% (robust errors)"
        for f, row in robust.head(5).iterrows())
    example_rows = "\n".join(
        f"| {chg} | {row['pct_change_in_price']:+.1f}% |"
        for chg, row in an["examples"].iterrows())

    flag_curv = rs["curv"] > CURV_LIMIT
    flag_spread = not (SPREAD_LOW <= rs["spread"] <= SPREAD_HIGH)
    flag_norm = abs(rs["skew"]) > SKEW_LIMIT or abs(rs["kurt"]) > KURT_LIMIT
    n_changed = len(rs["changed"])
    diag_rows = "\n".join([
        f"| Pattern vs fitted values | largest decile-mean residual {rs['curv']:.2f} SDs "
        f"(limit {CURV_LIMIT}) | {'systematic pattern' if flag_curv else 'none found'} |",
        f"| Spread of errors | top/bottom quintile SD ratio {rs['spread']:.2f} "
        f"(limit {SPREAD_LOW} to {SPREAD_HIGH}) | "
        f"{'differs across price levels' if flag_spread else 'roughly constant'} |",
        f"| Normality | skewness {rs['skew']:.2f}, excess kurtosis {rs['kurt']:.2f} | "
        f"{'departs from normal' if flag_norm else 'close to normal'} |",
        f"| Influential houses | {rs['n_cook']} of {rs['n']} above Cook's D 4/n | "
        f"listed in the Step 10 report |",
        f"| Robust vs classical errors | median SE ratio {rs['se_ratio_median']:.2f}; "
        f"{n_changed} numeric feature(s) change significance | "
        f"{'classical intervals hold up' if n_changed == 0 else 'see Step 10 report'} |",
    ])

    large_text = (
        f"Houses above {OUTLIER_LIMIT:,} sq ft were removed from the training rows (a "
        f"cross-validated decision), so the model is meant for houses up to "
        f"{OUTLIER_LIMIT:,} sq ft." if rs["large_removed"] else
        f"Houses above {OUTLIER_LIMIT:,} sq ft were kept in the training rows.")

    limitations = [
        "**One city, one period.** The data covers sales in Ames, Iowa from 2006 to 2010. "
        "Nothing here says how the model would behave elsewhere or in later years.",
        "**Random split, not by date.** Predicting future sales from past sales would be "
        "tested on later years, which is usually harder.",
        f"**Small test set.** {ev['n_scope']} houses give noisy estimates: the RMSE (log) "
        f"interval is {lo:.3f} to {hi:.3f}.",
        f"**Scope.** {large_text}",
        "**Linear model.** It cannot represent interactions (for example quality "
        "mattering more in some neighborhoods) unless they are added as features.",
        f"**Totals instead of parts.** {len(an['dropped'])} component columns were "
        "dropped because two totals are exact sums of them, so the model cannot separate "
        "floors or finished from unfinished basement area.",
        "**Correlated features split credit.** Individual coefficients of overlapping "
        "features (see the VIF table in the Step 8 report) should not be read on their own.",
        "**Association, not causation.** A coefficient describes how prices differ between "
        "otherwise similar houses, not what a renovation would add to a given house.",
    ]
    limitation_text = "\n".join(f"- {x}" for x in limitations)

    text = f"""# House Price Prediction with Linear Regression

Predicting sale prices of houses in Ames, Iowa ({n_rows:,} sales, 2006 to 2010) with an interpretable linear regression, built step by step: handling missing values, feature scaling, interpreting coefficients, honest evaluation on a held-out test set, and residual diagnostics. Every step has a written report in [`reports/`](reports/), and every number in this README is computed from the results by [`src/make_readme.py`](src/make_readme.py).

## Headline result
{headline}

| Model | RMSE (log) | Median % error | Within 10% | Within 20% | MAE ($) |
|---|---|---|---|---|---|
{metric_rows}

Scope: {scope_text}. The two baselines are always predicting the training median price, and a linear model with only `overall_qual` and `gr_liv_area`. The test set was scored once, and the model was not changed afterwards. Details: [Step 9 report](reports/step_09_evaluation.md).

![Predicted vs actual](reports/figures/09_predicted_vs_actual.png)

## What the model says
The target is `log(1 + price)`, so effects are percentages. Numeric features were standardized, so the strongest five are shown per +1 standard deviation:

{effect_bullets}

In real units (two otherwise similar houses that differ only in the stated way):

| Difference | Expected price difference |
|---|---|
{example_rows}

![Numeric coefficients](reports/figures/08_numeric_coefficients.png)

Full tables: [Step 8 report](reports/step_08_interpretation.md).

## Are the assumptions met?
| Check | Result | Reading |
|---|---|---|
{diag_rows}

Thresholds were fixed before looking at the results. The diagnostics were used to document the model, not to tune it. Details: [Step 10 report](reports/step_10_residuals.md).

![Residuals vs fitted](reports/figures/10_residuals_vs_fitted.png)

## Method
| Step | What was done | Report |
|---|---|---|
| 1 | Problem framing, dataset choice (Ames, not Boston) | [report](reports/step_01_dataset_selection.md) |
| 2 | Exploratory data analysis | [report](reports/step_02_eda.md) |
| 3 | Missing values: blanks that mean "no feature" vs real gaps | [report](reports/step_03_missing_values.md) |
| 4 | Feature engineering and encoding | [report](reports/step_04_feature_engineering.md) |
| 5 | Feature scaling | [report](reports/step_05_scaling.md) |
| 6 | Train/test split and leakage-safe pipeline | [report](reports/step_06_pipeline.md) |
| 7 | Model training, cross-validated decisions | [report](reports/step_07_training.md) |
| 8 | Interpreting coefficients | [report](reports/step_08_interpretation.md) |
| 9 | Evaluation on the test split | [report](reports/step_09_evaluation.md) |
| 10 | Residual analysis | [report](reports/step_10_residuals.md) |

Key decisions:
- **Leakage control:** the data is split first ({int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}, seed {SEED}). Imputation, scaling and one-hot encoding are fitted inside one scikit-learn pipeline, on the training rows only. Only fixed transformations (lookup tables, arithmetic) happen before the split.
- **Target:** `log(1 + price)`, because raw prices are strongly right-skewed.
- **Exact collinearity:** two total-area columns are exact sums of other columns, which makes coefficients unidentifiable. {len(an["dropped"])} component columns were dropped (checked by matrix rank before and after).
- **Model choice:** plain OLS, because the goal is interpretable coefficients. Ridge was compared by cross-validation for context only.
- **Evaluation discipline:** every decision used cross-validation on the training rows, and the test split was scored once.

## Limitations
{limitation_text}

## Lessons from building it
- A pandas default almost undid an earlier step: the text `None` is read as a missing value unless you turn that off, which matters in a dataset where "None" is a real category.
- The two exact collinearities were only noticed in Step 7, when the design matrix rank was checked. Checking rank early would have saved a correction.
- A column name guessed from memory (`SalePrice`) was wrong for this data source (`saleprice`). The data decides, so verify names against the file.
- Putting every learned step in a pipeline made the leakage check a one-line assertion instead of a matter of trust.

## Reproduce
Developed with Python {py} on WSL Ubuntu.

{FENCE}bash
git clone {REPO_URL}
cd house-price-prediction-linreg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
{FENCE}

`run_all.sh` downloads the data, runs every step (processed data, model, reports, tables), re-executes the notebooks to regenerate the figures, and rebuilds this README. It takes a few minutes. `requirements-lock.txt` lists the exact versions of everything installed.

## Project structure
{FENCE}
src/        one script per step (cleaning, features, scaling, pipeline, train, interpret, evaluate, residuals) + make_readme.py
notebooks/  one executed notebook per step (outputs included)
reports/    one written report per step, figures/ and tables/
data/       raw and processed data (not committed; downloaded and regenerated)
models/     the trained model (not committed; regenerated by src/train.py)
run_all.sh  rebuilds everything from the raw data
{FENCE}

## Data and license
- Data: the Ames Housing dataset by Dean De Cock, *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education 19(3), 2011. It is downloaded by `src/download_data.py` from a public Hugging Face mirror (`cloderic/ames_iowa_housing`) and is not redistributed in this repository. Check the original source for its terms of use.
- Code: [MIT License](LICENSE).
"""
    README.write_text(text)
    print(f"Wrote {README.relative_to(ROOT)}\n")
    print("Headline:", headline)

    print("\nSuggested CV / LinkedIn wording (every number comes from your results):")
    print(f"- Built an end-to-end linear regression on the Ames Housing dataset "
          f"({n_rows:,} sales) with leakage-safe preprocessing (imputation, scaling, "
          f"one-hot encoding fitted inside a scikit-learn Pipeline); held-out median error "
          f"{fin['median_pct_error']:.1f}%, {fin['within_10pct']:.0f}% of houses within 10% "
          f"of the actual price.")
    print("- Interpreted a log-price model's coefficients as percentage effects with 95% "
          "intervals; checked assumptions with residual diagnostics, VIF, Cook's distance "
          "and robust (HC3) standard errors.")


if __name__ == "__main__":
    main()
