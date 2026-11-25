# Step 4: Feature Engineering and Encoding

Code: [`src/features.py`](../src/features.py) | Notebook: [`notebooks/04_feature_engineering.ipynb`](../notebooks/04_feature_engineering.ipynb)
Input: `data/processed/ames_step3.csv` | Output: `data/processed/ames_step4.csv` (not committed; regenerate with `python src/features.py`)

## Rule used in this step
Only transformations that learn nothing from the data are applied here (arithmetic on columns and fixed lookup tables). Anything that learns from the data, such as the categories a one-hot encoder finds or the mean used for scaling, is done later inside a pipeline fitted on the training split only.

## Starting point
- Input shape: 2930 rows × 81 columns.
- Dropped the identifiers `order`, `pid`, which are row labels and not features.
- Reading note: pandas turns the text `None` into NaN by default, so processed files are read with `load_processed()` in `src/features.py`.

## Engineered features
- `house_age` = `yr_sold` − `year_built`
- `remod_age` = `yr_sold` − `year_remod_add`
- `total_bath` = `full_bath` + 0.5 × `half_bath` + `bsmt_full_bath` + 0.5 × `bsmt_half_bath`

```
          feature      role  corr_with_price     min     max
0      year_built  original            0.558  1872.0  2010.0
1       house_age       new           -0.559    -1.0   136.0
2  year_remod_add  original            0.533  1950.0  2010.0
3       remod_age       new           -0.535    -2.0    60.0
4       full_bath  original            0.546     0.0     4.0
5      total_bath       new            0.636     1.0     7.0
```

The new features **replace** the columns they were built from (`year_built`, `year_remod_add`, `full_bath`, `half_bath`, `bsmt_full_bath`, `bsmt_half_bath`). Keeping both would create exact linear dependence (for example `year_built`, `yr_sold` and `house_age` would be perfectly collinear), and a linear model cannot separate the coefficients of columns that are exact combinations of each other. Interpreting coefficients is a goal of this project, so this matters.

## Ordinal encoding
These text columns have a natural order, so they were mapped to numbers with fixed tables:
- Quality scale (None=0, Po=1, Fa=2, TA=3, Gd=4, Ex=5): `exter_qual`, `exter_cond`, `bsmt_qual`, `bsmt_cond`, `heating_qc`, `kitchen_qual`, `fireplace_qu`, `garage_qual`, `garage_cond`, `pool_qc`
- `bsmt_exposure`: None=0, No=1, Mn=2, Av=3, Gd=4
- `bsmtfin_type_1`, `bsmtfin_type_2`: None=0, Unf=1, LwQ=2, Rec=3, BLQ=4, ALQ=5, GLQ=6
- `garage_finish`: None=0, Unf=1, RFn=2, Fin=3

Assumption: the steps between levels are treated as equal (the jump from Fa to TA counts the same as from Gd to Ex). This is a simplification, and it makes each coefficient read as "effect per level up".

## Codes treated as categories
`ms_subclass`, `mo_sold` are stored as numbers but are labels, not quantities (building class 60 is not three times class 20, and month 12 is not twice month 6). They were converted to text with a prefix so they are one-hot encoded with the other categories.

## Nominal columns left for one-hot encoding (Step 6)
- 31 text columns remain. Number of distinct levels per column:

```
                unique_levels
neighborhood               28
exterior_2nd               17
ms_subclass                16
exterior_1st               16
mo_sold                    12
sale_type                  10
condition_1                 9
condition_2                 8
house_style                 8
functional                  8
roof_matl                   8
ms_zoning                   7
garage_type                 7
foundation                  6
roof_style                  6
misc_feature                6
sale_condition              6
heating                     6
mas_vnr_type                5
fence                       5
electrical                  5
lot_config                  5
bldg_type                   5
land_contour                4
lot_shape                   4
utilities                   3
alley                       3
paved_drive                 3
land_slope                  3
street                      2
central_air                 2
```

- One-hot encoding with one level dropped per column gives about 202 dummy columns. One level is dropped as the reference category, because otherwise the dummy columns of a variable add up to a constant and are perfectly collinear with the intercept. Each dummy coefficient is then read as the difference from that reference level.
- Rare levels (fewer than 10 rows): 56. A dummy built from only a few houses has an unstable coefficient. The rarest ones:

```
          column    level  rows
1    ms_subclass    MS150     1
5      utilities   NoSeWa     1
15   condition_2     RRAe     1
8   neighborhood  Landmrk     1
21     roof_matl  Membran     1
22     roof_matl  ClyTile     1
23     roof_matl     Roll     1
16   condition_2     RRAn     1
30  exterior_1st  ImStucc     1
24     roof_matl    Metal     1
29  exterior_1st  PreCast     1
43    electrical      Mix     1
41       heating    Floor     1
36  mas_vnr_type   CBlock     1
34  exterior_2nd  PreCast     1
```

## Result
- Output shape: 2930 rows × 76 columns (45 numeric including the target `saleprice`, 31 text).
- Columns still containing missing values (to be imputed in the Step 6 pipeline):

```
              missing
lot_frontage      490
electrical          1
```

- Nothing has been scaled yet (Step 5) and the target is still the raw price.

## Next step
Step 5: Feature scaling
