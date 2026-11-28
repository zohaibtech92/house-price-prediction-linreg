# Step 8: Interpreting Coefficients

Code: [`src/interpret.py`](../src/interpret.py) | Notebook: [`notebooks/08_interpretation.ipynb`](../notebooks/08_interpretation.ipynb)
Full tables: [`numeric`](tables/step_08_numeric_coefficients.csv), [`text columns`](tables/step_08_categorical_coefficients.csv)

This step describes the model as fitted on the training rows (2340 rows, 236 features after preprocessing). It uses no test data and reports no performance. The large houses (above 4000 sq ft) were removed from training, so these statements apply to houses up to 4000 sq ft.

## How to read the numbers
- The target is `log(1 + saleprice)`, so a coefficient `b` is a **multiplicative** effect: price changes by `(exp(b) − 1) × 100` percent, holding the other features in the model fixed.
- Numeric features were standardized. `pct_per_sd` is the effect of **+1 standard deviation** of the feature. Dividing the coefficient by the standard deviation gives the effect **per real unit** (`pct_per_unit`): per sq ft, per quality level, per year.
- Text columns were one-hot encoded with one level dropped. A dummy coefficient is the percent difference between that level and the **reference level** of its column.
- Intervals are 95% confidence intervals from the classical OLS formula (residual standard deviation 0.1065 on the log scale).

## Strongest numeric effects
- `gr_liv_area`: +13.4% for +1 standard deviation (std 484.6), 95% interval +11.9% to +14.9%
- `overall_qual`: +6.9% for +1 standard deviation (std 1.38), 95% interval +5.9% to +8.0%
- `house_age`: -6.4% for +1 standard deviation (std 30.38), 95% interval -8.0% to -4.8%
- `overall_cond`: +4.6% for +1 standard deviation (std 1.106), 95% interval +3.9% to +5.3%
- `total_bsmt_sf`: +4.3% for +1 standard deviation (std 414.3), 95% interval +3.2% to +5.4%

Top 15 by size of effect (`std` is the feature's standard deviation, the unit for `pct_per_sd`):

```
                   std  pct_per_sd  ci_low_pct  ci_high_pct  pct_per_unit   vif
feature                                                                        
gr_liv_area     484.59       13.37       11.86         14.9          0.03  9.74
overall_qual      1.38        6.92         5.9         7.96          4.97  4.92
house_age        30.38       -6.44       -8.04        -4.82         -0.22 13.86
overall_cond      1.11        4.56        3.87         5.25          4.11  2.18
total_bsmt_sf   414.27        4.29        3.23         5.36          0.01  5.52
garage_cars       0.75        2.38        1.17          3.6           3.2  7.02
total_bath        0.81        2.34        1.53         3.16          2.91  3.37
bsmtfin_type_1     2.1        2.24         1.6         2.87          1.06  2.06
lot_area       7951.82        1.91        1.25         2.57             0  2.26
kitchen_qual      0.65        1.76        1.02         2.51          2.72  2.64
bsmt_exposure     1.06        1.54         0.9         2.19          1.45  2.22
screen_porch     55.85        1.53        1.04         2.01          0.03  1.23
garage_qual        0.7        1.46       -0.17         3.12          2.08 15.79
garage_cond        0.7        1.45       -0.27          3.2          2.08  11.1
fireplaces        0.65        1.32        0.33         2.33          2.05  5.27
```

![Numeric coefficients](figures/08_numeric_coefficients.png)

## In real units
```
                                        pct_change_in_price  ci_low_pct  ci_high_pct
change                                                                              
gr_liv_area: +100 sq ft                                2.62        2.34         2.91
total_bsmt_sf: +100 sq ft                              1.02        0.77         1.27
lot_area: +1,000 sq ft                                 0.24        0.16         0.32
overall_qual: +1 quality level                         4.97        4.24         5.71
kitchen_qual: +1 kitchen quality level                 2.72        1.57         3.88
house_age: +10 years older                            -2.17       -2.72        -1.61
total_bath: +1 bathroom                                2.91         1.9         3.93
garage_cars: +1 garage space                            3.2        1.57         4.86
```

Read each row as: two otherwise similar houses, one with the stated difference, differ in expected price by this percentage.

## Which coefficients can be trusted?
- **Distinguishable from zero:** 18 of 38 numeric features have a 95% interval that excludes 0. The rest: `garage_qual`, `garage_cond`, `bsmt_qual`, `remod_age`, `garage_area`, `open_porch_sf`, `kitchen_abvgr`, `totrms_abvgrd`, `mas_vnr_area`, `bsmt_cond`, `yr_sold`, `exter_qual`, `3ssn_porch`, `pool_qc`, `garage_finish`, `fireplace_qu`, `misc_val`, `bsmtfin_type_2`, `exter_cond`, `pool_area`. For these the data does not show a clear effect once the other features are included.
- **Overlap between features (VIF):**

- VIF above 10 (strong overlap with other features): `garage_qual` (15.8), `house_age` (13.9), `garage_cond` (11.1)
- VIF between 5 and 10: `gr_liv_area` (9.7), `total_bsmt_sf` (5.5), `garage_cars` (7.0), `fireplaces` (5.3), `garage_area` (6.5), `totrms_abvgrd` (5.5), `fireplace_qu` (5.5), `misc_val` (5.2)

  A VIF above 5 to 10 means the feature is largely predictable from the others, so its coefficient is unstable and credit is split between overlapping features.

![VIF](figures/08_vif.png)

- **Sign check:** Features whose coefficient has the opposite sign to their simple correlation with price: `bsmt_cond`. When this happens the feature overlaps with others, so its coefficient should not be read on its own.

## Text columns
- The table shows the 15 largest effects among levels with at least 30 training rows. Each is a difference from the reference level in `reference`.
- 81 of 198 dummy columns are built from fewer than 30 training rows. Their coefficients rest on very few houses and should not be interpreted.

```
                     reference  n_rows  pct_vs_reference  ci_low_pct  ci_high_pct
feature                                                                          
ms_zoning=RM           A (agr)     371            -18.11      -43.18        18.03
ms_zoning=RL           A (agr)    1814            -14.53      -40.54        22.87
exterior_2nd=CmentBd   AsbShng      88              16.2         0.8        33.96
garage_type=None        2Types     120             15.05        5.23         25.8
neighborhood=Crawfor   Blmngtn      89             14.74        7.92        21.99
exterior_1st=BrkFace   AsbShng      73             13.96        4.85        23.85
neighborhood=StoneBr   Blmngtn      36             13.83        6.83        21.29
ms_zoning=FV           A (agr)     106            -12.03      -38.96        26.78
street=Pave               Grvl    2329             13.06        4.53        22.29
house_style=SLvl        1.5Fin     104             11.79        1.31        23.34
functional=Typ            Maj1    2179             11.56        4.88        18.67
ms_subclass=MS70         MS120     112             11.16       -0.93        24.73
neighborhood=NridgHt   Blmngtn     121             11.13        5.23        17.37
ms_subclass=MS50         MS120     225             10.21       -2.07        24.02
functional=Min1           Maj1      51             10.05        2.77        17.84
```

Neighborhood is the clearest example. The reference level is `Blmngtn`; every row is the percent difference in price between that neighborhood and `Blmngtn`, for otherwise similar houses:

```
         n_rows  pct_vs_reference  ci_low_pct  ci_high_pct
level                                                     
MeadowV      28             -7.18      -14.77         1.09
SawyerW      98              0.63       -4.89         6.47
NWAmes      109              0.67       -5.03         6.71
CollgCr     211              1.74       -3.51         7.27
Edwards     148              1.77       -3.94         7.82
Mitchel      97              2.06       -3.68         8.16
Gilbert     138              2.32       -3.22         8.19
Veenker      22              2.49       -4.62        10.14
NAmes       367              2.82       -2.83          8.8
OldTown     199              2.93       -3.73        10.05
Landmrk       1               3.5      -17.55        29.92
Timber       59              4.16        -1.8        10.48
Sawyer      119               5.1       -0.89        11.45
Blueste       7              5.38       -5.23        17.17
NPkVill      15              5.61       -6.32        19.06
Somerst     136              5.99       -0.67         13.1
SWISU        37              6.58       -0.68        14.38
IDOTRR       73               6.7       -0.78        14.74
BrDale       24              6.86        -1.7        16.15
NoRidge      55              7.66        1.22        14.51
ClearCr      35              8.59        1.36        16.34
BrkSide      84              9.51        2.44        17.06
NridgHt     121             11.13        5.23        17.37
Greens        7             12.99        2.16        24.97
StoneBr      36             13.83        6.83        21.29
Crawfor      89             14.74        7.92        21.99
GrnHill       2             76.77       50.29       107.91
```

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
