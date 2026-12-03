"""
STEP 12 - WATER QUALITY INDEX (WQI) ENGINEERING
Method: Weighted Arithmetic Water Quality Index (WAWQI)
Reference standard: BIS IS 10500:2012 (with amendments), acceptable limits.

IMPORTANT:
- This is an exploratory drinking-water screening index, not a potability certificate.
- WQI is calculated only from measured values; this script does NOT impute missing values.
- Rows with low parameter coverage receive "INSUFFICIENT_DATA" rather than a misleading class.
- Nitrate is stored in this project as Nitrate-N (mg N/L); it is converted to
  nitrate (mg/L as NO3) using factor 4.43 before comparison with BIS 45 mg/L.
- DO and electrical conductivity are not included because this WQI uses
  drinking-water limits and the selected method requires defensible standard limits.
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------- CONFIGURATION ---------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "target_engineering_results"
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_NAME = "integrated_water_quality.csv"

# WAWQI categories used in many published weighted-arithmetic WQI studies.
# They are indicative categories; thresholds are not a substitute for BIS compliance.
def classify_wqi(value):
    if pd.isna(value):
        return "INSUFFICIENT_DATA"
    if value <= 25:
        return "EXCELLENT"
    if value <= 50:
        return "GOOD"
    if value <= 75:
        return "POOR"
    if value <= 100:
        return "VERY_POOR"
    return "UNSUITABLE"

# BIS acceptable limits. All concentrations are mg/L unless specified.
# pH is handled separately as a two-sided range.
PARAMETERS = {
    "TDS": {
        "aliases": ["total dissolved solids", "tds"],
        "standard": 500.0,
        "ideal": 0.0,
        "unit": "mg/L",
    },
    "Turbidity": {
        "aliases": ["turbidity"],
        "standard": 1.0,
        "ideal": 0.0,
        "unit": "NTU",
    },
    "Chloride": {
        "aliases": ["chloride"],
        "standard": 250.0,
        "ideal": 0.0,
        "unit": "mg/L",
    },
    "Total_Alkalinity": {
        "aliases": ["total alkalinity", "alkalinity"],
        "standard": 200.0,
        "ideal": 0.0,
        "unit": "mg/L as CaCO3",
    },
    "Total_Hardness": {
        "aliases": ["total hardness"],
        "standard": 200.0,
        "ideal": 0.0,
        "unit": "mg/L as CaCO3",
    },
    "Ammonia_N": {
    "aliases": ["amonia n", "ammonia n", "amonia", "ammonia"],
    "standard": 0.5,
    "ideal": 0.0,
    "unit": "mg N/L",
    },
    "Nitrate_N": {
        "aliases": ["nitrate n", "nitrate"],
        "standard": 45.0,
        "ideal": 0.0,
        "unit": "mg/L as NO3 (converted from N)",
    },
}

PH_ALIASES = ["potential of hydrogen", "ph value", "ph"]

MIN_PARAMETERS_FOR_SCORE = 3
MIN_PARAMETERS_FOR_CLASS = 4
MIN_WEIGHT_COVERAGE_FOR_CLASS = 60.0

# --------------------------- HELPER FUNCTIONS ---------------------------

def normalize_name(name):
    """Normalize a CSV header for flexible matching."""
    text = str(name).lower().strip()
    text = re.sub(r"\([^)]*\)", " ", text)  # remove units in parentheses
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text

def find_column(columns, aliases):
    """Find the best matching column, including chemical/physical suffixes."""
    normalized = {col: normalize_name(col) for col in columns}
    alias_norms = [normalize_name(a) for a in aliases]

    # Prefer exact match after removing units/suffix punctuation.
    for alias in alias_norms:
        for col, norm in normalized.items():
            if norm == alias or norm.startswith(alias):
                return col

    # Then allow an alias to occur within a longer header.
    for alias in alias_norms:
        for col, norm in normalized.items():
            if alias and alias in norm:
                return col
    return None

def numeric_series(series):
    """Convert common missing-value markers and numeric strings safely."""
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.replace({
        "": np.nan, "-": np.nan, "--": np.nan, "NA": np.nan,
        "N/A": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan
    })
    cleaned = cleaned.str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")

def get_numeric_column(df, aliases):
    col = find_column(df.columns, aliases)
    if col is None:
        return None, None
    return col, numeric_series(df[col])

def calculate_parameter_rating(values, standard, ideal=0.0):
    """Weighted-arithmetic quality rating Qi (0 is ideal, 100 is standard)."""
    denominator = standard - ideal
    if denominator == 0:
        return pd.Series(np.nan, index=values.index)
    return ((values - ideal) / denominator) * 100.0

# --------------------------- FIND INPUT DATA ---------------------------

matches = list(BASE_DIR.rglob(INPUT_NAME))
if not matches:
    raise FileNotFoundError(
        f"Could not find '{INPUT_NAME}'. Place it in the project folder "
        f"or inside a subfolder such as 'data'."
    )

INPUT_FILE = matches[0]
print("=" * 65)
print("STEP 12: WEIGHTED ARITHMETIC WATER QUALITY INDEX")
print("=" * 65)
print("Input file:", INPUT_FILE)

df = pd.read_csv(INPUT_FILE, low_memory=False, encoding="utf-8-sig")
print("Original dataset shape:", df.shape)

# --------------------------- EXTRACT WQI PARAMETERS ---------------------------

wqi_data = pd.DataFrame(index=df.index)
source_columns = {}
missing_parameters = []

for parameter, config in PARAMETERS.items():
    source_col, values = get_numeric_column(df, config["aliases"])
    if source_col is None:
        missing_parameters.append(parameter)
        continue

    source_columns[parameter] = source_col

    # Convert Nitrate-N (mg N/L) to nitrate (mg/L as NO3).
    if parameter == "Nitrate_N":
        values = values * 4.43

    wqi_data[parameter] = values

# pH is a two-sided BIS range: 6.5 to 8.5, with ideal value 7.0.
ph_col, ph_values = get_numeric_column(df, PH_ALIASES)
if ph_col is not None:
    source_columns["pH"] = ph_col
    wqi_data["pH"] = ph_values
else:
    missing_parameters.append("pH")

if wqi_data.empty or len(wqi_data.columns) == 0:
    raise ValueError(
        "No WQI parameters were matched. Check the column names in "
        "integrated_water_quality.csv."
    )

# --------------------------- CALCULATE UNIT WEIGHTS ---------------------------

# Fixed parameter weights are derived from the selected BIS acceptable limits.
# For pH, the standard deviation from ideal is represented by the upper-side
# interval (8.5 - 7.0); the pH quality rating itself is handled two-sided.
weight_standards = {
    key: config["standard"] for key, config in PARAMETERS.items()
}
weight_standards["pH"] = 1.5

K = 1.0 / sum(1.0 / value for value in weight_standards.values())
unit_weights = {
    key: K / value for key, value in weight_standards.items()
}
total_possible_weight = sum(unit_weights.values())

# --------------------------- CALCULATE QUALITY RATINGS ---------------------------

ratings = pd.DataFrame(index=df.index)

for parameter, config in PARAMETERS.items():
    if parameter not in wqi_data.columns:
        continue

    values = wqi_data[parameter]
    rating = calculate_parameter_rating(
        values, config["standard"], config["ideal"]
    )

    # Negative measured values are invalid for concentration parameters.
    rating = rating.where(values >= 0)
    ratings[parameter] = rating

if "pH" in wqi_data.columns:
    ph = wqi_data["pH"]
    ph_rating = pd.Series(np.nan, index=df.index, dtype=float)

    # Two-sided pH rating: 6.5 and 8.5 each map to 100; ideal pH 7 maps to 0.
    below = ph < 7.0
    above = ph > 7.0
    equal = ph == 7.0

    ph_rating.loc[below] = ((7.0 - ph.loc[below]) / (7.0 - 6.5)) * 100.0
    ph_rating.loc[above] = ((ph.loc[above] - 7.0) / (8.5 - 7.0)) * 100.0
    ph_rating.loc[equal] = 0.0

    # Values outside BIS range are retained and score above 100.
    ratings["pH"] = ph_rating.where(ph.between(0, 14))

# --------------------------- ROW-WISE WQI ---------------------------

wqi_values = []
parameter_counts = []
weight_coverages = []
classifications = []

for idx in df.index:
    available = [
        parameter for parameter in ratings.columns
        if pd.notna(ratings.at[idx, parameter])
    ]

    count = len(available)
    parameter_counts.append(count)

    observed_weight = sum(unit_weights[p] for p in available)
    coverage = (
        (observed_weight / total_possible_weight) * 100.0
        if total_possible_weight else 0.0
    )
    weight_coverages.append(coverage)

    if count < MIN_PARAMETERS_FOR_SCORE or observed_weight == 0:
        score = np.nan
        category = "INSUFFICIENT_DATA"
    else:
        numerator = sum(
            unit_weights[p] * ratings.at[idx, p] for p in available
        )
        score = numerator / observed_weight

        if (
            count < MIN_PARAMETERS_FOR_CLASS
            or coverage < MIN_WEIGHT_COVERAGE_FOR_CLASS
        ):
            category = "LOW_COVERAGE_REVIEW"
        else:
            category = classify_wqi(score)

    wqi_values.append(score)
    classifications.append(category)

# --------------------------- BUILD OUTPUT DATASETS ---------------------------

result = df.copy()
result["WQI"] = wqi_values
result["WQI_Parameters_Available"] = parameter_counts
result["WQI_Weight_Coverage_Percent"] = np.round(weight_coverages, 2)
result["WQI_Category"] = classifications

ratings_output = ratings.copy()
ratings_output.insert(0, "Source_Row_Index", ratings_output.index)

result.to_csv(
    OUTPUT_DIR / "water_quality_index.csv",
    index=False,
    encoding="utf-8-sig"
)
ratings_output.to_csv(
    OUTPUT_DIR / "parameter_quality_ratings.csv",
    index=False,
    encoding="utf-8-sig"
)

# Parameter mapping report
mapping_rows = []
for parameter, config in PARAMETERS.items():
    mapping_rows.append({
        "WQI_Parameter": parameter,
        "Matched_Source_Column": source_columns.get(parameter, "NOT FOUND"),
        "BIS_Acceptable_Limit": config["standard"],
        "Unit": config["unit"],
        "Unit_Weight": unit_weights[parameter],
        "Conversion": (
            "Nitrate-N x 4.43 to nitrate as NO3"
            if parameter == "Nitrate_N" else "None"
        )
    })

mapping_rows.append({
    "WQI_Parameter": "pH",
    "Matched_Source_Column": source_columns.get("pH", "NOT FOUND"),
    "BIS_Acceptable_Limit": "6.5 to 8.5",
    "Unit": "pH units",
    "Unit_Weight": unit_weights["pH"],
    "Conversion": "Two-sided rating around ideal pH 7.0"
})

pd.DataFrame(mapping_rows).to_csv(
    OUTPUT_DIR / "wqi_parameter_mapping.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------- SUMMARY AND CHARTS ---------------------------

valid_scores = result["WQI"].dropna()
class_counts = result["WQI_Category"].value_counts()

summary_lines = [
    "STEP 12 - WQI ENGINEERING REPORT",
    "=" * 55,
    f"Input file: {INPUT_FILE.name}",
    f"Dataset records: {len(df)}",
    f"Dataset columns: {len(df.columns)}",
    f"WQI parameters matched: {len(ratings.columns)}",
    f"Matched parameters: {', '.join(ratings.columns)}",
    f"Missing parameter mappings: {', '.join(missing_parameters) if missing_parameters else 'None'}",
    f"Rows with a calculated WQI: {len(valid_scores)}",
    f"Rows with insufficient data: {(result['WQI_Category'] == 'INSUFFICIENT_DATA').sum()}",
    f"Rows requiring low-coverage review: {(result['WQI_Category'] == 'LOW_COVERAGE_REVIEW').sum()}",
    "",
    "WQI descriptive statistics:",
]

if len(valid_scores):
    summary_lines.extend([
        f"Mean WQI: {valid_scores.mean():.3f}",
        f"Median WQI: {valid_scores.median():.3f}",
        f"Minimum WQI: {valid_scores.min():.3f}",
        f"Maximum WQI: {valid_scores.max():.3f}",
    ])
else:
    summary_lines.append("No rows met the minimum parameter count for WQI calculation.")

summary_lines.extend(["", "WQI category counts:"])
for category, count in class_counts.items():
    summary_lines.append(f"{category}: {count}")

summary_lines.extend([
    "",
    "Method notes:",
    "- Weighted Arithmetic WQI: WQI = sum(Wi * Qi) / sum(Wi).",
    "- Unit weight: Wi = K / Si; K = 1 / sum(1 / Si).",
    "- Concentration quality rating: Qi = ((Vi - Vi_ideal) / (Si - Vi_ideal)) * 100.",
    "- pH uses a two-sided rating around ideal pH 7.0 and BIS range 6.5-8.5.",
    "- Nitrate-N values are converted to nitrate as NO3 using factor 4.43.",
    "- Missing values are not imputed; weights are renormalized over available parameters.",
    "- WQI comparisons are less reliable when parameter coverage differs between rows.",
    "- LOW_COVERAGE_REVIEW rows must not be treated as final drinking-water labels.",
    "- WQI is a screening index, not proof of potability; microbiological testing is absent.",
    "",
    "References:",
    "1. BIS IS 10500:2012, Drinking Water - Specification, with amendments.",
    "2. Weighted Arithmetic WQI method (Horton, 1965; Brown et al., 1972).",
])

(OUTPUT_DIR / "wqi_engineering_report.txt").write_text(
    "\n".join(summary_lines), encoding="utf-8"
)

# Category distribution chart, excluding insufficient/low-coverage rows.
plot_data = result[
    ~result["WQI_Category"].isin(
        ["INSUFFICIENT_DATA", "LOW_COVERAGE_REVIEW"]
    )
]["WQI_Category"].value_counts()

if len(plot_data):
    plt.figure(figsize=(9, 5))
    plot_data.plot(kind="bar")
    plt.title("Water Quality Index Category Distribution")
    plt.xlabel("WQI Category")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi_category_distribution.png", dpi=300)
    plt.close()

if len(valid_scores):
    plt.figure(figsize=(9, 5))
    plt.hist(valid_scores, bins=12, edgecolor="black")
    plt.title("Water Quality Index Score Distribution")
    plt.xlabel("WQI Score")
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi_score_distribution.png", dpi=300)
    plt.close()

# --------------------------- FINAL CONSOLE SUMMARY ---------------------------

print("\nWQI PARAMETER MAPPING:")
for parameter, source_col in source_columns.items():
    print(f"{parameter:20s} <- {source_col}")

print("\nWQI SUMMARY")
print("Records:", len(df))
print("Parameters used:", len(ratings.columns))
print("Calculated WQI rows:", len(valid_scores))
print("Insufficient-data rows:", (result["WQI_Category"] == "INSUFFICIENT_DATA").sum())
print("Low-coverage review rows:", (result["WQI_Category"] == "LOW_COVERAGE_REVIEW").sum())

if len(valid_scores):
    print("Mean WQI:", round(valid_scores.mean(), 3))
    print("Median WQI:", round(valid_scores.median(), 3))

print("\nCATEGORY COUNTS:")
print(class_counts.to_string())

print("\nAll Step 12 outputs saved in:", OUTPUT_DIR)
print("STEP 12 COMPLETED SUCCESSFULLY!")
