# House Price Prediction with Linear Regression

Predicting sale prices of houses in Ames, Iowa (2,930 sales, 2006 to 2010) with an interpretable linear regression, built step by step: handling missing values, feature scaling, interpreting coefficients, honest evaluation on a held-out test set, and residual diagnostics. Every step has a written report in [`reports/`](reports/), and every number in this README is computed from the results by [`src/make_readme.py`](src/make_readme.py).

## Headline result
On 585 held-out houses, the model's typical miss is 5.6% (median absolute percentage error). 75% of houses are predicted within 10% of their actual sale price and 95% within 20%. RMSE on the log scale is 0.120 (95% bootstrap interval 0.098 to 0.149), 73% lower than always predicting the median price.

| Model | RMSE (log) | Median % error | Within 10% | Within 20% | MAE ($) |
|---|---|---|---|---|---|
| Final OLS | 0.120 | 5.6% | 75% | 95% | 13,653 |
| Two-feature OLS | 0.181 | 10.8% | 45% | 78% | 25,175 |
| Training median | 0.437 | 26.0% | 19% | 39% | 63,905 |

Scope: 585 of 586 test houses (those up to 4,000 sq ft). The two baselines are always predicting the training median price, and a linear model with only `overall_qual` and `gr_liv_area`. The test set was scored once, and the model was not changed afterwards. Details: [Step 9 report](reports/step_09_evaluation.md).

![Predicted vs actual](reports/figures/09_predicted_vs_actual.png)

## What the model says
The target is `log(1 + price)`, so effects are percentages. Numeric features were standardized, so the strongest five are shown per +1 standard deviation:

- `gr_liv_area`: +13.4% price for +1 standard deviation (std 484.6); 95% interval +11.6% to +15.1% (robust errors)
- `overall_qual`: +6.9% price for +1 standard deviation (std 1.38); 95% interval +5.5% to +8.4% (robust errors)
- `house_age`: -6.4% price for +1 standard deviation (std 30.38); 95% interval -8.5% to -4.3% (robust errors)
- `overall_cond`: +4.6% price for +1 standard deviation (std 1.106); 95% interval +3.5% to +5.6% (robust errors)
- `total_bsmt_sf`: +4.3% price for +1 standard deviation (std 414.3); 95% interval +3.0% to +5.6% (robust errors)

In real units (two otherwise similar houses that differ only in the stated way):

| Difference | Expected price difference |
|---|---|
| gr_liv_area: +100 sq ft | +2.6% |
| total_bsmt_sf: +100 sq ft | +1.0% |
| lot_area: +1,000 sq ft | +0.2% |
| overall_qual: +1 quality level | +5.0% |
| kitchen_qual: +1 kitchen quality level | +2.7% |
| house_age: +10 years older | -2.2% |
| total_bath: +1 bathroom | +2.9% |
| garage_cars: +1 garage space | +3.2% |

![Numeric coefficients](reports/figures/08_numeric_coefficients.png)

Full tables: [Step 8 report](reports/step_08_interpretation.md).

## Are the assumptions met?
| Check | Result | Reading |
|---|---|---|
| Pattern vs fitted values | largest decile-mean residual 0.12 SDs (limit 0.25) | none found |
| Spread of errors | top/bottom quintile SD ratio 0.66 (limit 0.67 to 1.5) | differs across price levels |
| Normality | skewness nan, excess kurtosis nan | close to normal |
| Influential houses | 192 of 2340 above Cook's D 4/n | listed in the Step 10 report |
| Robust vs classical errors | median SE ratio 1.24; 1 numeric feature(s) change significance | see Step 10 report |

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
- **Leakage control:** the data is split first (80/20, seed 42). Imputation, scaling and one-hot encoding are fitted inside one scikit-learn pipeline, on the training rows only. Only fixed transformations (lookup tables, arithmetic) happen before the split.
- **Target:** `log(1 + price)`, because raw prices are strongly right-skewed.
- **Exact collinearity:** two total-area columns are exact sums of other columns, which makes coefficients unidentifiable. 6 component columns were dropped (checked by matrix rank before and after).
- **Model choice:** plain OLS, because the goal is interpretable coefficients. Ridge was compared by cross-validation for context only.
- **Evaluation discipline:** every decision used cross-validation on the training rows, and the test split was scored once.

## Limitations
- **One city, one period.** The data covers sales in Ames, Iowa from 2006 to 2010. Nothing here says how the model would behave elsewhere or in later years.
- **Random split, not by date.** Predicting future sales from past sales would be tested on later years, which is usually harder.
- **Small test set.** 585 houses give noisy estimates: the RMSE (log) interval is 0.098 to 0.149.
- **Scope.** Houses above 4,000 sq ft were removed from the training rows (a cross-validated decision), so the model is meant for houses up to 4,000 sq ft.
- **Linear model.** It cannot represent interactions (for example quality mattering more in some neighborhoods) unless they are added as features.
- **Totals instead of parts.** 6 component columns were dropped because two totals are exact sums of them, so the model cannot separate floors or finished from unfinished basement area.
- **Correlated features split credit.** Individual coefficients of overlapping features (see the VIF table in the Step 8 report) should not be read on their own.
- **Association, not causation.** A coefficient describes how prices differ between otherwise similar houses, not what a renovation would add to a given house.

## Lessons from building it
- A pandas default almost undid an earlier step: the text `None` is read as a missing value unless you turn that off, which matters in a dataset where "None" is a real category.
- The two exact collinearities were only noticed in Step 7, when the design matrix rank was checked. Checking rank early would have saved a correction.
- A column name guessed from memory (`SalePrice`) was wrong for this data source (`saleprice`). The data decides, so verify names against the file.
- Putting every learned step in a pipeline made the leakage check a one-line assertion instead of a matter of trust.

## Reproduce
Developed with Python 3.14.4 on WSL Ubuntu.

```bash
git clone https://github.com/zohaibtech92/house-price-prediction-linreg.git
cd house-price-prediction-linreg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` downloads the data, runs every step (processed data, model, reports, tables), re-executes the notebooks to regenerate the figures, and rebuilds this README. It takes a few minutes. `requirements-lock.txt` lists the exact versions of everything installed.

## Project structure
```
src/        one script per step (cleaning, features, scaling, pipeline, train, interpret, evaluate, residuals) + make_readme.py
notebooks/  one executed notebook per step (outputs included)
reports/    one written report per step, figures/ and tables/
data/       raw and processed data (not committed; downloaded and regenerated)
models/     the trained model (not committed; regenerated by src/train.py)
run_all.sh  rebuilds everything from the raw data
```

## Data and license
- Data: the Ames Housing dataset by Dean De Cock, *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education 19(3), 2011. It is downloaded by `src/download_data.py` from a public Hugging Face mirror (`cloderic/ames_iowa_housing`) and is not redistributed in this repository. Check the original source for its terms of use.
- Code: [MIT License](LICENSE).
