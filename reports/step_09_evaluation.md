# Step 9: Model Evaluation

Code: [`src/evaluate.py`](../src/evaluate.py) | Notebook: [`notebooks/09_evaluation.ipynb`](../notebooks/09_evaluation.ipynb)
All test predictions: [`step_09_test_predictions.csv`](tables/step_09_test_predictions.csv)

## Protocol
- The test split (586 houses) was scored **once**. The model was not changed after seeing these results. Any further tuning would need cross-validation on the training rows and a fresh evaluation set, otherwise the reported score is optimistic.
- The final model is the plain OLS fitted in Step 7 on 2340 training rows (large houses removed from training: yes). The same redundant-column drop was applied to the test rows.
- **Headline scope:** houses up to 4000 sq ft (585 test houses), the population Step 7 used for its decisions. 1 test house(s) are above 4000 sq ft. The two metric tables differ only by those houses.

## What the metrics mean
| Metric | Tells you | Hides |
|---|---|---|
| RMSE (log) | typical error in log-price units; for small values roughly a typical percentage error | treats over- and under-prediction alike |
| RMSE ($) | typical error in dollars, large misses count extra | dominated by expensive houses |
| MAE ($) | average absolute miss in dollars | how bad the worst misses are |
| Median % error | the miss that half of the houses beat | the tail |
| Within 10% / 20% | share of houses predicted inside that margin | how far off the rest are |
| R² (log), R² ($) | share of price variation explained | large errors on individual houses |

## Results: houses up to 4000 sq ft
Two baselines give the numbers a reference point: always predicting the training median price, and a linear model with only `overall_qual` and `gr_liv_area`.

```
                 rows  rmse_log  rmse_usd  mae_usd  median_pct_error  within_10pct  within_20pct  r2_log  r2_usd
Final OLS         585      0.12   19968.4    13653              5.63         75.21          94.7    0.92    0.95
Two-feature OLS   585      0.18   36111.1  25175.3             10.81         45.47         77.95    0.82    0.84
Training median   585      0.44   94397.7  63904.9             25.98         18.63         38.97   -0.03   -0.11
```

On RMSE (log), the final model is 73% lower than always predicting the training median and 34% lower than a model that uses only `overall_qual` and `gr_liv_area`.

![Metrics vs baselines](figures/09_metrics_vs_baselines.png)

## Results: all test houses
```
                 rows  rmse_log  rmse_usd  mae_usd  median_pct_error  within_10pct  within_20pct  r2_log  r2_usd
Final OLS         586      0.14   38001.9  14965.7              5.64         75.09         94.54     0.9    0.82
Two-feature OLS   586      0.19   45175.8  26255.4             10.81         45.39         77.82     0.8    0.75
Training median   586      0.44   94322.6  63838.1             25.98          18.6         39.08   -0.03   -0.11
```

## How certain are these numbers?
The test set is small, so each metric carries sampling noise. 95% bootstrap intervals (1,000 resamples of the test houses, final model, headline scope):

```
                  ci_low  ci_high
rmse_log          0.0981   0.1487
mae_usd            12524  14794.5
median_pct_error  5.1359   6.2387
```

## Test vs cross-validation
The cross-validation estimate from Step 7 (0.1276) lies inside the 95% bootstrap interval of the test RMSE (0.0981 to 0.1487), so test and cross-validation agree within sampling noise.

## What the average hides: error by price band
Houses up to 4000 sq ft, split into five price bands. `mean_pct_bias` is the average signed error (positive means the model over-predicts); `median_pct_error` is the typical absolute miss.

```
             rows  min_price  max_price  mean_pct_bias  median_pct_error
price_band                                                              
Q1 cheapest   117      44000     125900           0.24              7.87
Q2            119     126000     148000          -1.12               5.6
Q3            116     148500     185900          -0.61              5.09
Q4            116     187000     246990           0.63              4.69
Q5 priciest   117     247900     625000          -2.07              5.79
```

On average the model over-predicts the cheapest band (+0.2%) and under-predicts the priciest band (-2.1%). That pattern is common when a model pulls its predictions toward the average. Step 10 examines it properly.

![Error by price band](figures/09_error_by_price_band.png)

## The ten largest misses
```
      actual  predicted  pct_error  gr_liv_area  overall_qual neighborhood
2181  184750     967698      423.8         4676            10      Edwards
790    60000     109460       82.4         1276             5      Edwards
2043   50000    13135.2      -73.7         1484             4       IDOTRR
759    70000     105218       50.3          892             4       IDOTRR
1221  118000     170718       44.7         1077             5      BrkSide
2620  135000    75348.5      -44.2         1192             4        NAmes
2028  113000    63989.1      -43.4         1173             5      OldTown
695    66500      93597       40.7         1131             5      OldTown
108   130500     181925       39.4         1479             6       Sawyer
942    85000    52884.7      -37.8         1526             3       IDOTRR
```

![Predicted vs actual](figures/09_predicted_vs_actual.png)

## Limitations
- This data covers sales in one city (Ames, Iowa) from 2006 to 2010. The model says nothing about other places or later years.
- The split is random, not by date. A model predicting future sales would be tested on later years, which is usually harder.
- A few hundred test houses give noisy estimates, as the intervals show.
- The model is a plain linear model: it cannot represent interactions (for example, quality mattering more in some neighborhoods) unless they are added as features.

## Not done yet
- Residual diagnostics (Step 10) and the final write-up (Step 11).

## Next step
Step 10: Residual analysis
