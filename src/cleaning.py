"""Step 3: handle missing values in the Ames Housing data.

Structural missing values (the house does not have the feature) are filled with
"None" or 0. These fixes learn nothing from the data, so they are safe to apply
before the train/test split.

True gaps (lot_frontage, electrical) are left as NaN here. They are imputed inside
a pipeline after the split (Step 6), so no statistics leak from the test set.

Run from anywhere:  python src/cleaning.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "AmesHousing.csv"
PROCESSED = ROOT / "data" / "processed" / "ames_step3.csv"
REPORT = ROOT / "reports" / "step_03_missing_values.md"
FENCE = "`" * 3

# Text columns where a blank means "the house does not have this feature"
NONE_CATEGORICAL = [
    "alley", "mas_vnr_type", "bsmt_qual", "bsmt_cond", "bsmt_exposure",
    "bsmtfin_type_1", "bsmtfin_type_2", "fireplace_qu", "garage_type",
    "garage_finish", "garage_qual", "garage_cond", "pool_qc", "fence",
    "misc_feature",
]
# Numeric columns where a blank means 0 (no basement, no garage, no veneer)
ZERO_NUMERIC = [
    "mas_vnr_area", "bsmtfin_sf_1", "bsmtfin_sf_2", "bsmt_unf_sf",
    "total_bsmt_sf", "bsmt_full_bath", "bsmt_half_bath", "garage_cars",
    "garage_area",
]
# A year cannot be "0", and garage_yr_blt mostly repeats year_built, so drop it
DROP = ["garage_yr_blt"]

# (column filled with "None"/0, size column that should be 0 when the feature is absent)
CHECK_PAIRS = [
    ("bsmt_qual", "total_bsmt_sf"),
    ("bsmt_cond", "total_bsmt_sf"),
    ("bsmt_exposure", "total_bsmt_sf"),
    ("bsmtfin_type_1", "total_bsmt_sf"),
    ("bsmtfin_type_2", "total_bsmt_sf"),
    ("fireplace_qu", "fireplaces"),
    ("garage_finish", "garage_area"),
    ("garage_qual", "garage_area"),
    ("garage_cond", "garage_area"),
    ("garage_yr_blt", "garage_area"),
]


def raw_text_check():
    """Compare pandas' default reading with the literal text in the file."""
    default = pd.read_csv(RAW)
    text = pd.read_csv(RAW, keep_default_na=False, dtype=str)
    cols = default.columns[default.isna().any()]
    table = pd.DataFrame({
        "default_missing": default[cols].isna().sum(),
        "empty_cell": (text[cols] == "").sum(),
        "text_NA": (text[cols] == "NA").sum(),
        "text_None": (text[cols] == "None").sum(),
    })
    return table.sort_values("default_missing", ascending=False)


def check_assumptions(df):
    """For each 'no feature' column, look for rows that break the assumption."""
    rows = []
    for feat, size in CHECK_PAIRS:
        miss = df[feat].isna()
        rows.append({
            "column": feat,
            "size_column": size,
            "missing": int(miss.sum()),
            "missing_but_size_positive": int((miss & (df[size] > 0)).sum()),
            "present_but_size_zero": int((~miss & (df[size] == 0)).sum()),
        })
    return pd.DataFrame(rows)


def fix_structural_missing(df):
    """Apply the structural fixes. Learns nothing from the data."""
    df = df.copy()
    wanted = NONE_CATEGORICAL + ZERO_NUMERIC + DROP
    absent = [c for c in wanted if c not in df.columns]
    if absent:
        raise ValueError(f"Columns not found in the data: {absent}")
    df[NONE_CATEGORICAL] = df[NONE_CATEGORICAL].fillna("None")
    df[ZERO_NUMERIC] = df[ZERO_NUMERIC].fillna(0)
    return df.drop(columns=DROP)


def compare_lot_frontage(df):
    """Show how different fill strategies change lot_frontage (illustration only)."""
    col = "lot_frontage"
    s = df[col]
    nbhd_median = df.groupby("neighborhood")[col].transform("median")
    variants = {
        "observed values only": s.dropna(),
        "mean fill": s.fillna(s.mean()),
        "median fill": s.fillna(s.median()),
        "neighborhood median fill": s.fillna(nbhd_median).fillna(s.median()),
    }
    table = pd.DataFrame({
        name: v.describe()[["count", "mean", "std", "min", "50%", "max"]]
        for name, v in variants.items()
    }).T.round(1)
    return table, variants


def block(df):
    return f"{FENCE}\n{df.to_string()}\n{FENCE}"


def write_report(raw, before, text_table, checks, corr_gy, clean, remaining, comparison):
    def names(cols):
        return ", ".join(f"`{c}`" for c in cols)

    text = f"""# Step 3: Handling Missing Values

Code: [`src/cleaning.py`](../src/cleaning.py) | Notebook: [`notebooks/03_missing_values.ipynb`](../notebooks/03_missing_values.ipynb)
Output: `data/processed/ames_step3.csv` (not committed; regenerate with `python src/cleaning.py`)

## Starting point
- {len(before)} of {raw.shape[1]} columns have missing values when the file is read with pandas defaults.
- Pandas treats the literal text `NA` and `None` as missing. The table below compares pandas' count with what is actually in the file:

{block(text_table)}

## Two kinds of missing values
1. **Structural:** the house does not have the feature (no pool, no garage, no basement). The blank means "none", not "unknown".
2. **True gap:** the value exists but was not recorded (for example `lot_frontage`).

## Decisions
- **Filled with the category "None"** ({len(NONE_CATEGORICAL)} text columns): {names(NONE_CATEGORICAL)}. In the data dictionary "None" is a real value for `mas_vnr_type`; for the rest it means the house lacks the feature.
- **Filled with 0** ({len(ZERO_NUMERIC)} numeric columns): {names(ZERO_NUMERIC)}. A house with no basement has 0 sq ft of basement.
- **Dropped** `garage_yr_blt`: its blanks are houses with no garage, a year cannot be filled with 0, and it correlates {corr_gy:.2f} with `year_built`, so most of its information is already in `year_built`. `garage_type` already records whether there is a garage.
- **Left as NaN on purpose** (true gaps): {names(remaining.index)}. These will be imputed inside the modelling pipeline in Step 6, using statistics from the training split only. Filling them now with a median computed on all rows would leak test-set information into training.

## Checking the "no feature" assumption
For each column filled with "None", this compares blanks with the matching size column. `missing_but_size_positive` counts houses that look like they DO have the feature (for example a basement area above 0) but have a blank. `present_but_size_zero` counts the opposite.

{block(checks)}

Rows counted in `missing_but_size_positive` were still filled with "None" by this step. They are listed here so the limitation is visible.

## Remaining missing values after cleaning
{block(remaining)}

Cleaned data shape: {clean.shape[0]} rows × {clean.shape[1]} columns.

## `lot_frontage`: comparing fill strategies
This comparison is for illustration only. No fill was applied to the saved data.

{block(comparison)}

- Mean and median fill pull every filled value to one number, which narrows the spread (compare the `std` column).
- Median fill is less affected by extreme values than mean fill.
- Neighborhood median uses the fact that lot sizes differ between neighborhoods.

**Plan for Step 6:** fill `lot_frontage` with the median and `electrical` with its most frequent category, both fitted on the training split only (scikit-learn `SimpleImputer` inside a pipeline). If time allows, try neighborhood median as an extension.

![Missing before and after](figures/03_missing_before_after.png)
![lot_frontage strategies](figures/03_lot_frontage_strategies.png)

## Next step
Step 4: Feature engineering and encoding
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)


def main():
    raw = pd.read_csv(RAW)
    before = raw.isna().sum()
    before = before[before > 0].sort_values(ascending=False)

    text_table = raw_text_check()
    checks = check_assumptions(raw)
    corr_gy = raw["garage_yr_blt"].corr(raw["year_built"])

    clean = fix_structural_missing(raw)
    after = clean.isna().sum()
    after = after[after > 0].sort_values(ascending=False)
    remaining = pd.DataFrame({
        "missing": after,
        "percent": (after / len(raw) * 100).round(1),
    })
    comparison, _ = compare_lot_frontage(clean)

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED, index=False)

    print("== 1. RAW TEXT CHECK (pandas default vs what is in the file) ==")
    print(text_table.to_string())
    print("\n== 2. ASSUMPTION CHECKS ==")
    print(checks.to_string(index=False))
    print(f"\n== 3. garage_yr_blt vs year_built correlation: {corr_gy:.2f} ==")
    print("\n== 4. MISSING VALUES AFTER STRUCTURAL FIXES ==")
    print(remaining.to_string())
    print("\n== 5. lot_frontage FILL STRATEGIES ==")
    print(comparison.to_string())
    print(f"\nColumns with missing before: {len(before)} | after: {len(after)}")
    print(f"Saved {PROCESSED.relative_to(ROOT)} with shape {clean.shape}")

    write_report(raw, before, text_table, checks, corr_gy, clean, remaining, comparison)
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
