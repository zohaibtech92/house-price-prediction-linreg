# Step 6: Train/Test Split and the Modelling Pipeline

Code: [`src/pipeline.py`](../src/pipeline.py) | Notebook: [`notebooks/06_pipeline.ipynb`](../notebooks/06_pipeline.ipynb)
Input: `data/processed/ames_step4.csv`. **No new data file is saved**: the split is recreated with `get_split()`.

## Split design
- 80% train / 20% test, `random_state=42`: 2344 training rows and 586 test rows.
- The split happens **before** anything is fitted. The test rows must not influence imputation, scaling, encoding or the model, otherwise the test score would be too optimistic (data leakage).
- The test split is not touched again until the final evaluation in Step 9.
- The split is random, not by date. The data covers sales from 2006 to 2010, so a random split mixes years. A model meant to predict future sales would be tested on later years instead. For this learning project a random split is fine.
- Price distribution in each split (the two should look similar):

```
       rows   mean  median     std    skew   min    max
train  2344 178582  160000 77125.1  1.7506 12789 755000
test    586 189651  165000 89617.3 1.64214 44000 625000
```

![Train vs test price distribution](figures/06_train_test_price_distribution.png)

## The pipeline
| Part | What it does | Fitted on |
|---|---|---|
| Numeric columns (44) | median imputation, then `StandardScaler` | training rows |
| Text columns (31) | most-frequent imputation, then `OneHotEncoder(drop="first", handle_unknown="ignore")` | training rows |
| Target | `log(1 + saleprice)`; predictions are converted back with `expm1` | not learned |
| Model | `LinearRegression` | training rows (Step 7) |

- `drop="first"` removes one level per text column as the reference category, so dummy coefficients read as differences from that level and the dummies are not collinear with the intercept.
- `handle_unknown="ignore"` keeps the pipeline from crashing if the test data has a category level the training data never saw.
- The target is transformed inside `TransformedTargetRegressor`, so the log transform and its inverse can't be forgotten or applied twice.

## Leakage check
The preprocessing was fitted on the training rows only, then the statistics it learned were compared with those of the training rows and of all rows:

```
                                       pipeline_used  train_rows  all_rows
statistic                                                                 
lot_area mean (used by scaler)               10127.9     10127.9   10147.9
lot_frontage median (used by imputer)             68          68        68
```

The `pipeline_used` column equals `train_rows` (the code stops with an error otherwise). It differs from `all_rows` wherever the test rows would have changed the statistic.

## After transformation
- Training matrix: 2344 rows × 244 columns (44 numeric + 200 one-hot columns; at most 202 one-hot columns are possible, fewer when a rare level is missing from the training split).
- Test matrix: 586 rows × 244 columns, with the same columns in the same order.
- No missing values remain in either matrix.
- Scaled numeric features have mean 0 on the training split by construction (largest absolute mean: 4.31e-14). On the test split the means are close to but not exactly 0 (largest absolute mean: 0.151). That small difference is expected and correct, because the test rows were scaled with the training statistics.

![Scaled feature means, test split](figures/06_test_feature_means.png)

## Category levels seen only in the test split
These levels appear in the test split but never in the training split:

```
         column  level  test_rows
0  exterior_2nd  Other          1
1  misc_feature   TenC          1
```

The encoder gives them all zeros in their dummy columns, which is the same as the reference category.

## Large houses
gr_liv_area above 4000: 4 in the training split and 1 in the test split. Step 7 will compare the model with and without these houses by removing them from the **training rows only**. The test split is never edited.

## Not done yet
- The model has not been fitted (Step 7) and nothing has been evaluated (Step 9).

## Next step
Step 7: Model training
