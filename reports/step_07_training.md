# Step 7: Model Training

Code: [`src/train.py`](../src/train.py) | Notebook: [`notebooks/07_training.ipynb`](../notebooks/07_training.ipynb)
Model: `models/ames_ols.joblib` (not committed; regenerate with `python src/train.py`)

Everything in this step uses the **training split only** (2344 rows). The test split is not touched until Step 9. All comparisons use 5-fold cross-validation (CV), and the whole pipeline (imputation, scaling, encoding, model) is re-fitted inside every fold. The error metric is RMSE on the log scale, which is what the model optimizes, plus RMSE in dollars for context.

## Exact collinearity found and fixed
Two columns are exact sums of other columns. The table shows the largest absolute difference between each total and the sum of its parts across all training rows (0 means the identity holds exactly):

```
                                                             max_abs_difference
gr_liv_area - (1st_flr_sf + 2nd_flr_sf + low_qual_fin_sf)                     0
total_bsmt_sf - (bsmtfin_sf_1 + bsmtfin_sf_2 + bsmt_unf_sf)                   0
```

- Before any change, the design matrix (with intercept) had 245 columns and rank 241, a rank deficiency of 4.
- Columns involved in the dependencies: `cat__bldg_type_Duplex`, `cat__exterior_1st_PreCast`, `cat__exterior_2nd_PreCast`, `cat__ms_subclass_MS90`, `num__1st_flr_sf`, `num__2nd_flr_sf`, `num__bsmt_unf_sf`, `num__bsmtfin_sf_1`, `num__bsmtfin_sf_2`, `num__gr_liv_area`, `num__low_qual_fin_sf`, `num__total_bsmt_sf`.
- When columns are exact sums of each other, a linear regression cannot separate their coefficients. Predictions are unaffected but the coefficients are arbitrary, which defeats the purpose of interpreting them in Step 8.
- **Decision:** keep the totals (`gr_liv_area`, `total_bsmt_sf`) and drop their six components: `1st_flr_sf`, `2nd_flr_sf`, `low_qual_fin_sf`, `bsmtfin_sf_1`, `bsmtfin_sf_2`, `bsmt_unf_sf`.
- After the drop: 239 columns, rank 237, rank deficiency 2.
- Limitation: the model no longer sees the split between floors or between finished and unfinished basement area. That could be tested later as an alternative (keep the components, drop the totals).
- This column drop must be applied to the test split too (`drop_redundant` in `src/train.py`).
- This was missed in Step 4, where only the year and bathroom columns were handled.

## Large houses: remove from training or not?
Rule, fixed before looking at results: remove houses above 4000 sq ft from the **training** rows only if that lowers the mean CV error on validation houses up to 4000 sq ft. Validation rows are identical in both variants. Metrics ending in `_all` use every validation row, `_small` only houses up to 4000 sq ft:

```
                                         rmse_log_all  rmse_log_small  rmse_usd_all  rmse_usd_small  fold_std_log_small
OLS, all training rows                       0.160776        0.148246       38833.6         21767.5            0.027919
OLS, large houses removed from training      0.140155         0.12764       38110.2         21191.6           0.0137613
```

Removing the large houses from the training folds lowered the mean validation RMSE (log scale) on houses up to 4000 sq ft from 0.1482 to 0.1276. They are therefore removed from the training rows of the final model, so the model is meant for houses up to 4000 sq ft.

## OLS vs Ridge (for context)
Ridge (regularized linear regression) was compared with plain OLS using the same folds and the training rows chosen above:

```
                            rmse_log_all  rmse_log_small  rmse_usd_all  rmse_usd_small  fold_std_log_small
OLS (chosen training rows)      0.140155         0.12764       38110.2         21191.6           0.0137613
Ridge alpha=1                   0.136339        0.123484       37804.4           20484           0.0135149
Ridge alpha=10                  0.134275        0.121039       38508.3         20155.3           0.0151433
Ridge alpha=30                  0.134485        0.121179       39076.4         20223.8           0.0163103
Ridge alpha=100                 0.136173         0.12338         38907         20624.6           0.0180455
```

The best Ridge variant (Ridge alpha=10) has a mean validation RMSE (log scale) of 0.1210 against 0.1276 for OLS, an improvement of 5.2%. That is larger than one standard error of the OLS fold scores (0.0062), so regularization may help. Step 9 will revisit this.

**Final model: plain OLS.** The goal of this project is to interpret coefficients, and OLS coefficients have a direct meaning. Ridge was evaluated for context only.

![CV fold scores](figures/07_cv_fold_scores.png)

## Final model
- Trained on 2340 rows with 236 features after preprocessing (rank 234, so no exact collinearity remains in the model matrix), intercept 11.2730 (log scale).
- In-sample training fit: RMSE (log) 0.1009, R² (log) 0.9360. This is **not** a performance estimate. It only shows how well the model fits the rows it was trained on. Compare it with the CV RMSE above, which is measured on rows the model did not see.
- The saved model reloads and reproduces its predictions.

![Out-of-fold predictions](figures/07_out_of_fold_predictions.png)

## Not done yet
- Coefficients have not been interpreted (Step 8).
- The test split has not been used (Step 9).

## Next step
Step 8: Interpreting coefficients
