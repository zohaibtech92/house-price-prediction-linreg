# Step 3: Handling Missing Values

Code: [`src/cleaning.py`](../src/cleaning.py) | Notebook: [`notebooks/03_missing_values.ipynb`](../notebooks/03_missing_values.ipynb)
Output: `data/processed/ames_step3.csv` (not committed; regenerate with `python src/cleaning.py`)

## Starting point
- 27 of 82 columns have missing values when the file is read with pandas defaults.
- Pandas treats the literal text `NA` and `None` as missing. The table below compares pandas' count with what is actually in the file:

```
                default_missing  empty_cell  text_NA  text_None
pool_qc                    2917        2917        0          0
misc_feature               2824        2824        0          0
alley                      2732        2732        0          0
fence                      2358        2358        0          0
mas_vnr_type               1775        1775        0          0
fireplace_qu               1422        1422        0          0
lot_frontage                490         490        0          0
garage_qual                 159         159        0          0
garage_cond                 159         159        0          0
garage_yr_blt               159         159        0          0
garage_finish               159         159        0          0
garage_type                 157         157        0          0
bsmt_exposure                83          83        0          0
bsmtfin_type_2               81          81        0          0
bsmt_cond                    80          80        0          0
bsmt_qual                    80          80        0          0
bsmtfin_type_1               80          80        0          0
mas_vnr_area                 23          23        0          0
bsmt_full_bath                2           2        0          0
bsmt_half_bath                2           2        0          0
bsmtfin_sf_1                  1           1        0          0
bsmtfin_sf_2                  1           1        0          0
electrical                    1           1        0          0
total_bsmt_sf                 1           1        0          0
bsmt_unf_sf                   1           1        0          0
garage_area                   1           1        0          0
garage_cars                   1           1        0          0
```

## Two kinds of missing values
1. **Structural:** the house does not have the feature (no pool, no garage, no basement). The blank means "none", not "unknown".
2. **True gap:** the value exists but was not recorded (for example `lot_frontage`).

## Decisions
- **Filled with the category "None"** (15 text columns): `alley`, `mas_vnr_type`, `bsmt_qual`, `bsmt_cond`, `bsmt_exposure`, `bsmtfin_type_1`, `bsmtfin_type_2`, `fireplace_qu`, `garage_type`, `garage_finish`, `garage_qual`, `garage_cond`, `pool_qc`, `fence`, `misc_feature`. In the data dictionary "None" is a real value for `mas_vnr_type`; for the rest it means the house lacks the feature.
- **Filled with 0** (9 numeric columns): `mas_vnr_area`, `bsmtfin_sf_1`, `bsmtfin_sf_2`, `bsmt_unf_sf`, `total_bsmt_sf`, `bsmt_full_bath`, `bsmt_half_bath`, `garage_cars`, `garage_area`. A house with no basement has 0 sq ft of basement.
- **Dropped** `garage_yr_blt`: its blanks are houses with no garage, a year cannot be filled with 0, and it correlates 0.83 with `year_built`, so most of its information is already in `year_built`. `garage_type` already records whether there is a garage.
- **Left as NaN on purpose** (true gaps): `lot_frontage`, `electrical`. These will be imputed inside the modelling pipeline in Step 6, using statistics from the training split only. Filling them now with a median computed on all rows would leak test-set information into training.

## Checking the "no feature" assumption
For each column filled with "None", this compares blanks with the matching size column. `missing_but_size_positive` counts houses that look like they DO have the feature (for example a basement area above 0) but have a blank. `present_but_size_zero` counts the opposite.

```
           column    size_column  missing  missing_but_size_positive  present_but_size_zero
0       bsmt_qual  total_bsmt_sf       80                          0                      0
1       bsmt_cond  total_bsmt_sf       80                          0                      0
2   bsmt_exposure  total_bsmt_sf       83                          3                      0
3  bsmtfin_type_1  total_bsmt_sf       80                          0                      0
4  bsmtfin_type_2  total_bsmt_sf       81                          1                      0
5    fireplace_qu     fireplaces     1422                          0                      0
6   garage_finish    garage_area      159                          1                      0
7     garage_qual    garage_area      159                          1                      0
8     garage_cond    garage_area      159                          1                      0
9   garage_yr_blt    garage_area      159                          1                      0
```

Rows counted in `missing_but_size_positive` were still filled with "None" by this step. They are listed here so the limitation is visible.

## Remaining missing values after cleaning
```
              missing  percent
lot_frontage      490     16.7
electrical          1      0.0
```

Cleaned data shape: 2930 rows × 81 columns.

## `lot_frontage`: comparing fill strategies
This comparison is for illustration only. No fill was applied to the saved data.

```
                           count  mean   std   min   50%    max
observed values only      2440.0  69.2  23.4  21.0  68.0  313.0
mean fill                 2930.0  69.2  21.3  21.0  69.2  313.0
median fill               2930.0  69.0  21.3  21.0  68.0  313.0
neighborhood median fill  2930.0  69.5  21.7  21.0  70.0  313.0
```

- Mean and median fill pull every filled value to one number, which narrows the spread (compare the `std` column).
- Median fill is less affected by extreme values than mean fill.
- Neighborhood median uses the fact that lot sizes differ between neighborhoods.

**Plan for Step 6:** fill `lot_frontage` with the median and `electrical` with its most frequent category, both fitted on the training split only (scikit-learn `SimpleImputer` inside a pipeline). If time allows, try neighborhood median as an extension.

![Missing before and after](figures/03_missing_before_after.png)
![lot_frontage strategies](figures/03_lot_frontage_strategies.png)

## Next step
Step 4: Feature engineering and encoding
