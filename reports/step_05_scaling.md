# Step 5: Feature Scaling

Code: [`src/scaling.py`](../src/scaling.py) | Notebook: [`notebooks/05_scaling.ipynb`](../notebooks/05_scaling.ipynb)
Input: `data/processed/ames_step4.csv`. **No new data file is saved in this step.**

## Why scale, and what scaling does not change
- Plain linear regression (OLS) predicts the same values with or without scaling. In the demonstration below, OLS predictions on raw and on standardized features differ by at most 4.09e-14 (log-price units), which is rounding error.
- Scaling changes the size and units of the coefficients, which matters for comparing features, for regularization (Ridge/Lasso) and for gradient-based solvers.
- A scaler learns statistics (mean, standard deviation) from the data. To avoid leaking information from the test set, it is fitted on the training split only, inside the Step 6 pipeline. Fitting scalers on all rows here is for illustration only.

## How different the feature scales are
- 44 numeric features. The largest standard deviation is about 36,809 times the smallest.
- Constant columns (std = 0): none.

Largest standard deviations:

```
               min    max     std
lot_area      1300 215245 7880.02
misc_val         0  17000 566.344
gr_liv_area    334   5642 505.509
bsmtfin_sf_1     0   5644 455.586
total_bsmt_sf    0   6110 440.968
```

Smallest standard deviations:

```
               min  max      std
exter_qual       2    5 0.580317
bsmt_cond        0    5  0.57267
exter_cond       1    5 0.371698
pool_qc          0    5 0.260118
kitchen_abvgr    0    3 0.214076
```

These numeric columns have one value in more than 95% of rows:

```
                 share_of_most_common_value
pool_qc                               0.996
pool_area                             0.996
3ssn_porch                            0.987
low_qual_fin_sf                       0.986
misc_val                              0.965
kitchen_abvgr                         0.954
```

After standardizing, the rare rows that differ get very large values, so the coefficients of these columns rest on few houses.

![Feature scale differences](figures/05_feature_scale_differences.png)

## Scalers compared on `lot_area`
```
                    min     max        mean       std     median       iqr
version                                                                   
original           1300  215245     10147.9   7878.67     9436.5      4115
StandardScaler -1.12302 26.0319 5.82015e-17         1 -0.0902972  0.522296
MinMaxScaler          0       1   0.0413561 0.0368257  0.0380308 0.0192339
RobustScaler   -1.97728 50.0142    0.172885   1.91462          0         1
```

- `StandardScaler`: subtracts the mean and divides by the standard deviation (mean 0, std 1).
- `MinMaxScaler`: maps the minimum to 0 and the maximum to 1. Because of extreme values, 98.0% of rows end up below 0.1, so one extreme value squeezes most of the data into a narrow band.
- `RobustScaler`: subtracts the median and divides by the interquartile range, so extreme values affect it less.
- All three are linear transformations. They change the units but not the shape of the distribution, so they do **not** fix skew. Handling skewed features (for example with a log transform) is a separate choice.

![Scaler comparison](figures/05_scaler_comparison.png)

## Coefficients: raw vs standardized
A linear model was fitted on 7 features with `log(1 + saleprice)` as the target, once on raw features and once on standardized features. This is in-sample and for illustration only. No performance is being reported.

```
               feature_std    coef_raw  coef_standardized  standardized_converted_back  rank_by_raw  rank_by_standardized
lot_area           7878.67 3.67333e-06           0.028941                  3.67333e-06            7                     7
gr_liv_area        505.423 0.000189418           0.095736                  0.000189418            5                     2
total_bsmt_sf      440.893 0.000108499          0.0478365                  0.000108499            6                     4
garage_area         215.15 0.000214573          0.0461656                  0.000214573            4                     5
house_age          30.2862 -0.00208428          -0.063125                  -0.00208428            3                     3
total_bath        0.807307   0.0549733          0.0443803                    0.0549733            2                     6
overall_qual       1.41079    0.116925           0.164956                     0.116925            1                     1
```

- `coef_raw` is the change in log price per **one unit** of the feature (one sq ft, one quality level, one bathroom). With a log target, the coefficient times 100 is roughly the percent change in price per unit.
- `coef_standardized` is the change in log price per **one standard deviation** of the feature. Dividing it by `feature_std` gives back `coef_raw`, as the last column shows.
- Ranking by raw coefficient ranks features by their units, not by their effect: compare `rank_by_raw` with `rank_by_standardized`.
- Ridge (alpha = 10) on raw and on standardized features gives predictions that differ by up to 0.0036 (log-price units), so for regularized models scaling changes the result, while for OLS it does not.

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
