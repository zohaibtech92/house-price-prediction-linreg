"""Step 4: feature engineering and encoding.

Only transformations that learn nothing from the data are applied here. One-hot
encoding and scaling are fitted later, inside a pipeline, on the training split only.

Run from anywhere:  python src/features.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STEP3 = ROOT / "data" / "processed" / "ames_step3.csv"
STEP4 = ROOT / "data" / "processed" / "ames_step4.csv"
REPORT = ROOT / "reports" / "step_04_feature_engineering.md"
FENCE = "`" * 3

TARGET = "saleprice"
IDENTIFIERS = ["order", "pid"]
RARE_THRESHOLD = 10  # a category level with fewer rows than this is "rare"

QUALITY = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
BSMT_FIN = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
ORDINAL_MAPS = {
    "exter_qual": QUALITY,
    "exter_cond": QUALITY,
    "bsmt_qual": QUALITY,
    "bsmt_cond": QUALITY,
    "heating_qc": QUALITY,
    "kitchen_qual": QUALITY,
    "fireplace_qu": QUALITY,
    "garage_qual": QUALITY,
    "garage_cond": QUALITY,
    "pool_qc": QUALITY,
    "bsmt_exposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "bsmtfin_type_1": BSMT_FIN,
    "bsmtfin_type_2": BSMT_FIN,
    "garage_finish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
}

# Numeric codes that are really categories (20 is not "twice" 10). A text prefix
# stops pandas from reading them back as numbers when the CSV is reloaded.
CATEGORY_CODES = {"ms_subclass": "MS", "mo_sold": "M"}

# Columns replaced by an engineered feature. Replacing (not adding) avoids exact
# collinearity, e.g. year_built + yr_sold + house_age would be perfectly dependent.
REPLACED = [
    "year_built", "year_remod_add",
    "full_bath", "half_bath", "bsmt_full_bath", "bsmt_half_bath",
]


def load_processed(path):
    """Read a processed CSV without turning the text "None" back into NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def require(df, cols):
    """Stop with a helpful message if expected columns are missing."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        hints = {m: [c for c in df.columns if c.startswith(m.split("_")[0])][:8]
                 for m in missing}
        raise ValueError(f"Columns not found: {missing}. Similar names: {hints}")


def add_engineered(df):
    """Add the new features (originals are dropped later, after we compare them)."""
    require(df, ["yr_sold"] + REPLACED)
    df = df.copy()
    df["house_age"] = df["yr_sold"] - df["year_built"]
    df["remod_age"] = df["yr_sold"] - df["year_remod_add"]
    df["total_bath"] = (df["full_bath"] + 0.5 * df["half_bath"]
                        + df["bsmt_full_bath"] + 0.5 * df["bsmt_half_bath"])
    return df


def corr_table(with_new):
    """Compare each new feature with the original column(s) it replaces."""
    pairs = [("year_built", "original"), ("house_age", "new"),
             ("year_remod_add", "original"), ("remod_age", "new"),
             ("full_bath", "original"), ("total_bath", "new")]
    rows = []
    for feat, role in pairs:
        s = with_new[feat]
        rows.append({
            "feature": feat,
            "role": role,
            "corr_with_price": round(s.corr(with_new[TARGET]), 3),
            "min": s.min(),
            "max": s.max(),
        })
    return pd.DataFrame(rows)


def encode_ordinal(df):
    """Map ordered text levels (Ex, Gd, TA...) to numbers using fixed tables."""
    require(df, list(ORDINAL_MAPS))
    df = df.copy()
    for col, mapping in ORDINAL_MAPS.items():
        encoded = df[col].map(mapping)
        bad = df.loc[encoded.isna(), col].unique().tolist()
        if bad:
            raise ValueError(f"{col}: values not in the mapping: {bad}")
        df[col] = encoded.astype(int)
    return df


def codes_to_categories(df):
    """Turn numeric codes (ms_subclass, mo_sold) into text categories."""
    require(df, list(CATEGORY_CODES))
    df = df.copy()
    for col, prefix in CATEGORY_CODES.items():
        df[col] = prefix + df[col].astype(str)
    return df


def nominal_summary(df):
    """Describe the text columns that will be one-hot encoded in Step 6."""
    nominal = df.select_dtypes(exclude="number").columns.tolist()
    levels = df[nominal].nunique().sort_values(ascending=False)
    dummy_total = int((levels - 1).sum())  # one level per column is dropped
    rare = []
    for col in nominal:
        counts = df[col].value_counts()
        for level, n in counts[counts < RARE_THRESHOLD].items():
            rare.append({"column": col, "level": level, "rows": int(n)})
    rare = pd.DataFrame(rare, columns=["column", "level", "rows"]).sort_values("rows")
    return nominal, levels, dummy_total, rare


def block(df):
    return f"{FENCE}\n{df.to_string()}\n{FENCE}"


def main():
    df = load_processed(STEP3)
    require(df, [TARGET] + IDENTIFIERS)
    shape_in = df.shape
    nan_in = df.isna().sum()
    nan_in = nan_in[nan_in > 0]
    input_ok = set(nan_in.index) == {"lot_frontage", "electrical"}

    df = df.drop(columns=IDENTIFIERS)
    with_new = add_engineered(df)
    corr = corr_table(with_new)
    df = with_new.drop(columns=REPLACED)
    df = encode_ordinal(df)
    df = codes_to_categories(df)

    nominal, levels, dummy_total, rare = nominal_summary(df)
    numeric = df.select_dtypes(include="number").columns.tolist()
    nan_out = df.isna().sum()
    nan_out = nan_out[nan_out > 0].to_frame("missing")

    df.to_csv(STEP4, index=False)
    check = load_processed(STEP4)
    assert check.shape == df.shape, "round trip changed the shape"
    assert (check.isna().sum() == df.isna().sum()).all(), "round trip changed missing values"
    assert (check.select_dtypes(include="number").columns.tolist() == numeric), \
        "round trip changed which columns are numeric"

    print("== 1. INPUT CHECK ==")
    print("Step 3 file shape:", shape_in)
    print("Columns with missing values:", nan_in.to_dict())
    if not input_ok:
        print("WARNING: expected only lot_frontage and electrical to have missing "
              "values. Paste this output before continuing.")
    print("\n== 2. ENGINEERED FEATURES ==")
    print(corr.to_string(index=False))
    print("\n== 3. ORDINAL ENCODING ==")
    print(f"{len(ORDINAL_MAPS)} columns encoded:", ", ".join(ORDINAL_MAPS))
    print("\n== 4. NOMINAL COLUMNS (one-hot in Step 6) ==")
    print(levels.to_string())
    print(f"\nDummy columns after one-hot with one level dropped per column: {dummy_total}")
    print(f"Rare levels (fewer than {RARE_THRESHOLD} rows): {len(rare)}")
    print(rare.head(10).to_string(index=False))
    print("\n== 5. RESULT ==")
    print("Final shape:", df.shape)
    print(f"Numeric columns (incl. target): {len(numeric)} | Nominal text columns: {len(nominal)}")
    print("Still missing (imputed in Step 6):", nan_out["missing"].to_dict())
    print(f"Saved {STEP4.relative_to(ROOT)}. Round-trip check passed.")

    quality_cols = [c for c, m in ORDINAL_MAPS.items() if m is QUALITY]
    text = f"""# Step 4: Feature Engineering and Encoding

Code: [`src/features.py`](../src/features.py) | Notebook: [`notebooks/04_feature_engineering.ipynb`](../notebooks/04_feature_engineering.ipynb)
Input: `data/processed/ames_step3.csv` | Output: `data/processed/ames_step4.csv` (not committed; regenerate with `python src/features.py`)

## Rule used in this step
Only transformations that learn nothing from the data are applied here (arithmetic on columns and fixed lookup tables). Anything that learns from the data, such as the categories a one-hot encoder finds or the mean used for scaling, is done later inside a pipeline fitted on the training split only.

## Starting point
- Input shape: {shape_in[0]} rows × {shape_in[1]} columns.
- Dropped the identifiers {", ".join(f"`{c}`" for c in IDENTIFIERS)}, which are row labels and not features.
- Reading note: pandas turns the text `None` into NaN by default, so processed files are read with `load_processed()` in `src/features.py`.

## Engineered features
- `house_age` = `yr_sold` − `year_built`
- `remod_age` = `yr_sold` − `year_remod_add`
- `total_bath` = `full_bath` + 0.5 × `half_bath` + `bsmt_full_bath` + 0.5 × `bsmt_half_bath`

{block(corr)}

The new features **replace** the columns they were built from ({", ".join(f"`{c}`" for c in REPLACED)}). Keeping both would create exact linear dependence (for example `year_built`, `yr_sold` and `house_age` would be perfectly collinear), and a linear model cannot separate the coefficients of columns that are exact combinations of each other. Interpreting coefficients is a goal of this project, so this matters.

## Ordinal encoding
These text columns have a natural order, so they were mapped to numbers with fixed tables:
- Quality scale (None=0, Po=1, Fa=2, TA=3, Gd=4, Ex=5): {", ".join(f"`{c}`" for c in quality_cols)}
- `bsmt_exposure`: None=0, No=1, Mn=2, Av=3, Gd=4
- `bsmtfin_type_1`, `bsmtfin_type_2`: None=0, Unf=1, LwQ=2, Rec=3, BLQ=4, ALQ=5, GLQ=6
- `garage_finish`: None=0, Unf=1, RFn=2, Fin=3

Assumption: the steps between levels are treated as equal (the jump from Fa to TA counts the same as from Gd to Ex). This is a simplification, and it makes each coefficient read as "effect per level up".

## Codes treated as categories
{", ".join(f"`{c}`" for c in CATEGORY_CODES)} are stored as numbers but are labels, not quantities (building class 60 is not three times class 20, and month 12 is not twice month 6). They were converted to text with a prefix so they are one-hot encoded with the other categories.

## Nominal columns left for one-hot encoding (Step 6)
- {len(nominal)} text columns remain. Number of distinct levels per column:

{block(levels.to_frame("unique_levels"))}

- One-hot encoding with one level dropped per column gives about {dummy_total} dummy columns. One level is dropped as the reference category, because otherwise the dummy columns of a variable add up to a constant and are perfectly collinear with the intercept. Each dummy coefficient is then read as the difference from that reference level.
- Rare levels (fewer than {RARE_THRESHOLD} rows): {len(rare)}. A dummy built from only a few houses has an unstable coefficient. The rarest ones:

{block(rare.head(15))}

## Result
- Output shape: {df.shape[0]} rows × {df.shape[1]} columns ({len(numeric)} numeric including the target `{TARGET}`, {len(nominal)} text).
- Columns still containing missing values (to be imputed in the Step 6 pipeline):

{block(nan_out)}

- Nothing has been scaled yet (Step 5) and the target is still the raw price.

## Next step
Step 5: Feature scaling
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
