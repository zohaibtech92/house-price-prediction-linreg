# Step 2: Exploratory Data Analysis

Notebook: [`notebooks/02_eda.ipynb`](../notebooks/02_eda.ipynb)

## Dataset overview
- Shape: 2930 rows × 82 columns
- Numeric columns: 37 (excluding `order` and `pid`, which are identifiers)
- Categorical columns: 43
- Duplicate rows: 0

## Target: `saleprice`
- Mean: 180,796, median: 160,000, min: 12,789, max: 755,000 (USD)
- Skewness: 1.74 on the raw price, -0.01 after `log(1 + price)`
- Observation: the mean is well above the median and the distribution has a long right tail, so a small number of expensive houses pull the average up. After the log transform the distribution is almost symmetric.
- Decision (tentative): model `log(1 + saleprice)` so the errors are closer to symmetric. Predictions will be converted back with `expm1` when reporting errors in dollars. With a log target, coefficients read as approximate percentage changes in price, which affects how they are interpreted in Step 8. This will be revisited in Steps 7 and 9.

![Target distribution](figures/02_target_distribution.png)

## Missing values
- 27 columns have missing values.
- Highest: `pool_qc` 99.6%, `misc_feature` 96.4%, `alley` 93.2%, `fence` 80.5%, `mas_vnr_type` 60.6%.
- Structural check: for `pool_qc`, all 2917 missing values are houses with `pool_area == 0`, and all 13 houses with a pool have a quality value. For `garage_type`, all 157 missing values are houses with `garage_area == 0`, and all 2773 others have a type. The match is exact in both cases, so these blanks mean "the house does not have this feature" and not "unknown".
- Caveat: pandas reads the text values "NA" and "None" as missing by default. In this dataset "NA" means "no feature" and "None" can be a real category (likely behind the 60.6% in `mas_vnr_type`), so the true number of unknown values may be lower than these counts. This needs checking in Step 3.
- Plan for Step 3: fill the confirmed "no feature" columns (`pool_qc`, `garage_type`) with a "None" category (or 0 for numeric area columns). For the remaining 25 columns, check each one against its related columns before deciding between a "None" category and real imputation.

![Missing values](figures/02_missing_values.png)

## Relationships with price
- Top 5 correlated numeric features: `overall_qual` 0.799, `gr_liv_area` 0.707, `garage_cars` 0.648, `garage_area` 0.640, `total_bsmt_sf` 0.632.
- Overlap between features: `garage_cars` and `garage_area` have almost the same correlation with price (0.648 vs 0.640), which suggests they carry overlapping information. This is a hypothesis to check against the heatmap.
- Why this matters: strongly correlated features make individual coefficients harder to interpret (revisited in Step 8).

![Correlation heatmap](figures/02_correlation_heatmap.png)
![Price vs living area](figures/02_price_vs_living_area.png)

## Outliers
- 5 houses have living area above 4,000 sq ft:

| gr_liv_area | saleprice |
|---|---|
| 5642 | 160,000 |
| 5095 | 183,850 |
| 4676 | 184,750 |
| 4476 | 745,000 |
| 4316 | 755,000 |

- Observation: the three largest houses sold for roughly 160,000 to 185,000, which is low for their size and breaks the general trend (larger house, higher price). The other two sold for about 745,000 to 755,000, which fits a large, expensive house.
- Decision (tentative): the dataset author's documentation recommends removing houses above 4,000 sq ft. I plan to compare the model with and without them and keep whichever choice I can justify with the results.

## Categorical features
- Price by overall quality: the median price rises at every level, from 50,150 at quality 1 to 451,950 at quality 10.
- Median price by neighborhood: lowest are MeadowV (88,250), BrDale (106,000) and IDOTRR (106,500); highest are NoRidge (302,000), NridgHt (317,750) and StoneBr (319,000).
- Most unique values: `neighborhood` 28, `exterior_2nd` 17, `exterior_1st` 16, `sale_type` 10, `condition_1` 9. This matters for encoding in Step 4, because one-hot encoding `neighborhood` alone adds many columns.

![Price by quality](figures/02_price_by_quality.png)
![Price by neighborhood](figures/02_price_by_neighborhood.png)

## Feature scales
- Largest ranges: `lot_area` 213,945, `misc_val` 17,000, `total_bsmt_sf` 6,110, `bsmtfin_sf_1` 5,644, `gr_liv_area` 5,308.
- Smallest ranges: `half_bath` 2, `bsmt_half_bath` 2, `kitchen_abvgr` 3, `bsmt_full_bath` 3, `fireplaces` 4.
- Why this matters: the features differ in scale by several orders of magnitude (area in the tens of thousands versus counts of 2 to 4), so raw coefficients can't be compared directly. This is addressed in Step 5.

## Issues to fix in later steps
1. Missing values (Step 3): 27 columns; confirm which blanks mean "no feature" and which are real gaps.
2. Skewed target (Steps 5 to 7): use `log(1 + saleprice)`.
3. Outliers: 5 houses above 4,000 sq ft; compare the model with and without them.
4. Categorical encoding (Step 4): 43 categorical columns; `neighborhood` has 28 levels.
5. Feature scaling (Step 5): ranges differ from 2 to over 200,000.

## Next step
Step 3: Handling missing values