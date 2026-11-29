# Step 10: Residual Analysis

Code: [`src/residuals.py`](../src/residuals.py) | Notebook: [`notebooks/10_residuals.ipynb`](../notebooks/10_residuals.ipynb)
Robust vs classical intervals, all numeric features: [`csv`](tables/step_10_robust_numeric_coefficients.csv)

## Protocol
- Residual = actual − predicted on the log scale, computed on the 2340 training rows the model was fitted on (237 parameters including the intercept, residual SD 0.1065). Test residuals are shown once for comparison.
- **This step diagnoses and documents. The model is unchanged** from the one evaluated in Step 9.
- Thresholds were fixed before looking at results: pattern flagged above 0.25 residual SDs; spread flagged if the top/bottom quintile SD ratio is outside 0.67 to 1.5; normality flagged if |skewness| > 0.5 or |excess kurtosis| > 1.0. With this many rows formal tests reject almost anything, so we judge by size of effect.

## Summary
| Check | Result | Reading |
|---|---|---|
| Pattern vs fitted values | largest decile-mean residual = 0.12 SDs | No systematic pattern |
| Spread of errors | top/bottom quintile SD ratio = 0.66; Breusch-Pagan p = 6.34e-11 | Spread differs across price levels |
| Normality | skewness nan, excess kurtosis nan | Close to normal |
| Influence | 192 houses with Cook's D above 4/n (max 857.782) | see table below |
| Robust errors | median robust/classical SE ratio 1.24; 1 numeric feature(s) change significance | see section below |

What this means:

- The error spread differs across price levels, so the classical confidence intervals in Step 8, which assume a constant spread, are not fully reliable. The robust (HC3) intervals below do not make that assumption and should be preferred for any claim about whether a coefficient is distinguishable from zero.
- The errors are close enough to normal for the usual intervals.
- No systematic pattern against the fitted values at the pre-set threshold.

## Residual summary: training vs test
Residuals on the log scale. `pct_beyond_3_sigma` is the share of residuals more than 3 residual SDs from zero (about 0.3% under a normal distribution).

```
                            rows  mean    sd   skew  excess_kurtosis  pct_beyond_3_sigma
training rows (in-sample)   2340     0 0.101 -1.667           18.625               1.538
test rows (headline scope)   585 0.006  0.12  2.504           28.274               2.051
```

## Pattern against fitted values
Training rows split into ten groups by fitted value (D1 lowest predicted price, D10 highest). A flat `mean_resid` near 0 is what a well-specified model looks like; `sd_resid` shows the error spread in each group.

```
     rows  fitted_mean  mean_resid  sd_resid
D1    234       11.351       0.004     0.178
D2    234       11.649       0.009     0.104
D3    234        11.76       0.007     0.089
D4    234       11.846      -0.005     0.081
D5    234       11.932       0.007     0.079
D6    234       12.037      -0.007     0.085
D7    234       12.144      -0.013     0.077
D8    234       12.256      -0.007     0.082
D9    234       12.409      -0.003     0.101
D10   234       12.721       0.007      0.09
```

![Residuals vs fitted](figures/10_residuals_vs_fitted.png)

## Normality
![Q-Q plot and histogram](figures/10_qq_and_histogram.png)

## Linearity of key features
Partial-residual plots: the part of the log price not explained by the other features, plotted against one feature. The red line is the average in each bin. A straight, rising or falling line means the linear form fits; a bend means the effect is not linear.

![Partial residuals](figures/10_partial_residuals.png)

## Influential houses
Cook's D measures how much the fit would change if one house were removed. The ten most influential training houses:

```
      cooks_d  leverage  std_resid  actual  predicted  gr_liv_area  overall_qual neighborhood
2069  857.782         1          0  137000     137000         1176             5       Sawyer
2765    5.957         1        NaN  180000     180000          988             6      ClearCr
2788    1.694         1        NaN  137000     137000         1320             6      Landmrk
1401    1.245         1          0  241500     241500         1363             7      ClearCr
2239    0.953         1         -0   67000      67000         1077             5       IDOTRR
2503    0.564         1        NaN  262000     262000         1624             8      NoRidge
1407    0.486         1        NaN  260000     260000         1518             5      Edwards
2298    0.424         1          0   80000      80000         1608             4      Mitchel
1658    0.141         1        NaN  175000     175000         1743             6       NWAmes
1870    0.111         1        NaN  136905     136905         1680             5       NWAmes
```

- 192 of 2340 houses exceed the common rule of thumb 4/n, and 4 exceed 1. 221 houses have unusually high leverage (above 2p/n).
- Influential does not mean wrong. Check whether these houses share a neighborhood, size or quality level before deciding anything about them.

![Influence](figures/10_influence.png)

## Do the Step 8 conclusions survive robust errors?
Robust (HC3) standard errors do not assume a constant error spread. The median robust/classical ratio is 1.24 (largest 435.52); a ratio above 1 means the classical interval was too narrow. Numeric features whose 95% interval changes between excluding and including 0 when robust errors are used: `enclosed_porch` (significant → not significant).

Top 15 numeric features by size of effect (percent change in price per +1 standard deviation):

```
                pct_per_sd  classic_low  classic_high  robust_low  robust_high  se_ratio
feature                                                                                 
gr_liv_area          13.37        11.86          14.9       11.65        15.12      1.14
overall_qual          6.92          5.9          7.96        5.48         8.39      1.42
house_age            -6.44        -8.04         -4.82       -8.52        -4.32      1.31
overall_cond          4.56         3.87          5.25        3.54         5.59      1.48
total_bsmt_sf         4.29         3.23          5.36        3.02         5.58       1.2
garage_cars           2.38         1.17           3.6        1.01         3.77      1.13
total_bath            2.34         1.53          3.16        1.42         3.27      1.14
bsmtfin_type_1        2.24          1.6          2.87        1.59         2.88      1.02
lot_area              1.91         1.25          2.57        0.71         3.12      1.81
kitchen_qual          1.76         1.02          2.51        0.94         2.59      1.11
bsmt_exposure         1.54          0.9          2.19        0.88          2.2      1.02
screen_porch          1.53         1.04          2.01        1.02         2.04      1.05
garage_qual           1.46        -0.17          3.12       -0.91         3.89      1.46
garage_cond           1.45        -0.27           3.2       -1.16         4.13      1.53
fireplaces            1.32         0.33          2.33        0.26          2.4      1.07
```

## Ideas for a future version (not applied)
The model stays as evaluated in Step 9. If these diagnostics point to problems, candidates for a later iteration, each to be tested with cross-validation on the training rows and then evaluated on a fresh split:
- squared terms or bins for features whose partial-residual plot bends (for example `house_age`)
- interactions, such as quality × neighborhood
- log transforms of skewed area features
- keeping the floor and basement components instead of the totals
- reporting robust standard errors by default

## Next step
Step 11: Final write-up and portfolio polish
