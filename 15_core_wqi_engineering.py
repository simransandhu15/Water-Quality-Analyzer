"""
STEP 15 - COHORT-SPECIFIC CORE WQI ENGINEERING

Uses only rows with all seven core parameters measured:
TDS, Turbidity, Chloride, Total Alkalinity, Total Hardness,
Nitrate-N and pH.

This is a separate core-parameter WQI. It is NOT directly comparable
with the earlier eight-parameter Step 12 WQI.

No imputation is performed. Original input data is not modified.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "core_wqi_results"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_NAME = "integrated_water_quality.csv"

# Standards used for this explicitly defined core cohort.
# Nitrate-N is converted to nitrate (NO3) before applying 45 mg/L.
PARAMETERS = {
    "TDS": {
        "aliases": ["total dissolved solids", "tds"],
        "standard": 500.0,
        "ideal": 0.0,
        "unit": "mg/L",
        "conversion": "None"
    },
    "Turbidity": {
        "aliases": ["turbidity"],
        "standard": 1.0,
        "ideal": 0.0,
        "unit": "NTU",
        "conversion": "None"
    },
    "Chloride": {
        "aliases": ["chloride"],
        "standard": 250.0,
        "ideal": 0.0,
        "unit": "mg/L",
        "conversion": "None"
    },
    "Total_Alkalinity": {
        "aliases": ["total alkalinity", "alkalinity"],
        "standard": 200.0,
        "ideal": 0.0,
        "unit": "mg/L as CaCO3",
        "conversion": "None"
    },
    "Total_Hardness": {
        "aliases": ["total hardness"],
        "standard": 200.0,
        "ideal": 0.0,
        "unit": "mg/L as CaCO3",
        "conversion": "None"
    },
    "Nitrate_N": {
        "aliases": ["nitrate n", "nitrate nitrogen"],
        "standard": 45.0,
        "ideal": 0.0,
        "unit": "mg/L as NO3",
        "conversion": "Nitrate-N x 4.43 to nitrate as NO3"
    },
    "pH": {
        "aliases": ["potential of hydrogen", "ph value", "ph"],
        # For inverse-standard weighting, use the upper-side distance
        # from ideal pH 7.0 to the selected upper limit 8.5 (= 1.5).
        "standard": 1.5,
        "ideal": 7.0,
        "unit": "pH units",
        "conversion": "Two-sided rating: lower limit 6.5, upper limit 8.5"
    }
}

NITRATE_FACTOR = 4.43
PH_LOWER = 6.5
PH_IDEAL = 7.0
PH_UPPER = 8.5

# Common indicative WQI bands used in the previous Step 12 work.
# These are not BIS categories or a regulatory potability decision.
WQI_BANDS = [
    (25.0, "EXCELLENT"),
    (50.0, "GOOD"),
    (75.0, "POOR"),
    (100.0, "VERY_POOR"),
    (float("inf"), "UNSUITABLE")
]


def normalize_name(value):
    value = str(value).replace("\ufeff", "").lower().strip()
    value = re.sub(r"[*_]+", " ", value)
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def find_column(columns, aliases):
    normalized = {col: normalize_name(col) for col in columns}
    for alias in aliases:
        target = normalize_name(alias)
        for col, name in normalized.items():
            if name == target or name.startswith(target + " "):
                return col
    for alias in aliases:
        target = normalize_name(alias)
        for col, name in normalized.items():
            if target and target in name:
                return col
    return None


def read_csv_safely(path):
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False)


def clean_numeric(series):
    text = series.astype("string").str.strip()
    text = text.replace({
        "": pd.NA, "-": pd.NA, "--": pd.NA, "NA": pd.NA,
        "N/A": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA
    })
    text = text.str.replace(",", "", regex=False)
    return pd.to_numeric(text, errors="coerce")


def quality_rating(parameter, values):
    """Return dimensionless quality rating Qi."""
    spec = PARAMETERS[parameter]
    if parameter == "pH":
        result = pd.Series(np.nan, index=values.index, dtype=float)
        below = values < PH_IDEAL
        above_or_equal = values >= PH_IDEAL
        result.loc[below] = (
            (PH_IDEAL - values.loc[below]) /
            (PH_IDEAL - PH_LOWER) * 100.0
        )
        result.loc[above_or_equal] = (
            (values.loc[above_or_equal] - PH_IDEAL) /
            (PH_UPPER - PH_IDEAL) * 100.0
        )
        return result

    return (
        (values - spec["ideal"]) /
        (spec["standard"] - spec["ideal"]) * 100.0
    )


def classify_wqi(value):
    for upper, label in WQI_BANDS:
        if value <= upper:
            return label
    return "UNCLASSIFIED"


def main():
    print("=" * 68)
    print("STEP 15: COHORT-SPECIFIC CORE WQI ENGINEERING")
    print("=" * 68)

    matches = list(BASE_DIR.rglob(INPUT_NAME))
    if not matches:
        raise FileNotFoundError(
            f"{INPUT_NAME} not found under {BASE_DIR}. "
            "Keep this script in the WATER PRED project folder."
        )

    input_path = matches[0]
    df = read_csv_safely(input_path)
    print("Input file:", input_path)
    print("Dataset shape:", df.shape)

    station_col = find_column(df.columns, ["station", "station name", "sampling station"])
    date_col = find_column(
        df.columns,
        ["data acquisition time", "sampling date", "sample date",
         "date of sampling", "collection date", "date"]
    )

    # Match source columns and create a numeric parameter frame.
    source_columns = {}
    measurements = pd.DataFrame(index=df.index)
    mapping_rows = []

    for parameter, spec in PARAMETERS.items():
        source_col = find_column(df.columns, spec["aliases"])
        source_columns[parameter] = source_col

        if source_col is None:
            measurements[parameter] = np.nan
            available = 0
        else:
            measurements[parameter] = clean_numeric(df[source_col])
            available = int(measurements[parameter].notna().sum())

        mapping_rows.append({
            "Parameter": parameter,
            "Source_Column": source_col if source_col is not None else "NOT FOUND",
            "Available_Values_in_Dataset": available,
            "Standard": spec["standard"],
            "Ideal_Value": spec["ideal"],
            "Unit": spec["unit"],
            "Conversion": spec["conversion"]
        })

    pd.DataFrame(mapping_rows).to_csv(
        OUTPUT_DIR / "core_wqi_parameter_mapping.csv",
        index=False, encoding="utf-8-sig"
    )

    # Apply nitrate conversion to measured nitrate-N values.
    measurements["Nitrate_N"] = measurements["Nitrate_N"] * NITRATE_FACTOR

    required = list(PARAMETERS.keys())
    complete_mask = measurements[required].notna().all(axis=1)
    cohort = measurements.loc[complete_mask, required].copy()

    # Retain original row identifiers and metadata for traceability.
    selected = pd.DataFrame({"Source_Row_Index": cohort.index})
    if station_col:
        selected["Station"] = df.loc[cohort.index, station_col].astype("string").values
    if date_col:
        selected["Data_Acquisition_Time"] = df.loc[cohort.index, date_col].astype("string").values

    for parameter in required:
        selected[f"{parameter}_Measured"] = cohort[parameter].values

    # Calculate fixed normalized weights for the seven-parameter cohort.
    inverse_standards = {
        p: 1.0 / PARAMETERS[p]["standard"] for p in required
    }
    k = 1.0 / sum(inverse_standards.values())
    weights = {p: k * inverse_standards[p] for p in required}

    # Calculate parameter-wise Qi and weighted contributions.
    ratings = pd.DataFrame(index=cohort.index)
    for parameter in required:
        ratings[parameter] = quality_rating(parameter, cohort[parameter])

    contributions = ratings.copy()
    for parameter in required:
        contributions[parameter] = ratings[parameter] * weights[parameter]

    if len(cohort):
        wqi_values = contributions.sum(axis=1) / sum(weights.values())
        selected["Core_WQI"] = wqi_values.values
        selected["WQI_Category_Indicative"] = wqi_values.map(classify_wqi).values
    else:
        selected["Core_WQI"] = pd.Series(dtype=float)
        selected["WQI_Category_Indicative"] = pd.Series(dtype=str)

    # Store Qi ratings and each weighted contribution for transparency.
    rating_output = pd.DataFrame({"Source_Row_Index": cohort.index})
    for parameter in required:
        rating_output[f"{parameter}_Qi"] = ratings[parameter].values
    rating_output.to_csv(
        OUTPUT_DIR / "core_wqi_quality_ratings.csv",
        index=False, encoding="utf-8-sig"
    )

    contribution_output = pd.DataFrame({"Source_Row_Index": cohort.index})
    for parameter in required:
        contribution_output[f"{parameter}_Weight"] = weights[parameter]
        contribution_output[f"{parameter}_Weighted_Contribution"] = contributions[parameter].values
    contribution_output["Core_WQI"] = selected["Core_WQI"].values
    contribution_output.to_csv(
        OUTPUT_DIR / "core_wqi_weight_contributions.csv",
        index=False, encoding="utf-8-sig"
    )

    selected.to_csv(
        OUTPUT_DIR / "core_water_quality_index.csv",
        index=False, encoding="utf-8-sig"
    )

    weight_table = pd.DataFrame([
        {
            "Parameter": p,
            "Standard_Used": PARAMETERS[p]["standard"],
            "Unit_Weight": weights[p],
            "Normalized_Weight_Percent": weights[p] * 100.0,
            "Unit": PARAMETERS[p]["unit"],
            "Conversion": PARAMETERS[p]["conversion"]
        }
        for p in required
    ])
    weight_table.to_csv(
        OUTPUT_DIR / "core_wqi_weights.csv",
        index=False, encoding="utf-8-sig"
    )

    # Category counts.
    if len(selected):
        category_counts = (
            selected["WQI_Category_Indicative"]
            .value_counts()
            .rename_axis("WQI_Category_Indicative")
            .reset_index(name="Sample_Count")
        )
    else:
        category_counts = pd.DataFrame(
            columns=["WQI_Category_Indicative", "Sample_Count"]
        )
    category_counts.to_csv(
        OUTPUT_DIR / "core_wqi_category_counts.csv",
        index=False, encoding="utf-8-sig"
    )

    # Simple plots, only when eligible records exist.
    if len(selected):
        plt.figure(figsize=(9, 5))
        plt.hist(selected["Core_WQI"], bins=min(10, max(3, len(selected))))
        plt.xlabel("Core WQI")
        plt.ylabel("Number of samples")
        plt.title("Seven-Parameter Core WQI Distribution")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "core_wqi_distribution.png", dpi=180)
        plt.close()

        plt.figure(figsize=(9, 5))
        order = [label for _, label in WQI_BANDS]
        counts = selected["WQI_Category_Indicative"].value_counts().reindex(order, fill_value=0)
        plt.bar(counts.index, counts.values)
        plt.xlabel("Indicative WQI category")
        plt.ylabel("Number of samples")
        plt.title("Seven-Parameter Core WQI Category Counts")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "core_wqi_category_distribution.png", dpi=180)
        plt.close()

    # Report exact cohort size; do not silently assume it is 11.
    valid_scores = selected["Core_WQI"].dropna()
    report = [
        "STEP 15 - COHORT-SPECIFIC CORE WQI ENGINEERING REPORT",
        "=" * 64,
        f"Input file: {input_path.name}",
        f"Dataset records: {len(df)}",
        f"Core parameters required: {len(required)}",
        f"Core parameters: {', '.join(required)}",
        f"Rows with all seven core parameters: {int(complete_mask.sum())}",
        f"Rows excluded from this core cohort: {int((~complete_mask).sum())}",
        f"Rows with a calculated core WQI: {len(valid_scores)}",
        "",
        "WEIGHTING METHOD:",
        "- Weighted Arithmetic WQI: WQI = sum(Wi * Qi) / sum(Wi).",
        "- Wi = K / Si; K = 1 / sum(1 / Si).",
        "- Concentration Qi = ((Vi - Vi_ideal) / (Si - Vi_ideal)) * 100.",
        "- Nitrate-N is converted to nitrate (NO3) using factor 4.43.",
        "- pH uses a two-sided rating around ideal pH 7.0, lower limit 6.5",
        "  and upper limit 8.5.",
        "- Weights are recalculated using only the seven selected core parameters.",
        "",
        "NORMALIZED PARAMETER WEIGHTS:"
    ]
    for _, row in weight_table.iterrows():
        report.append(
            f"- {row['Parameter']}: {row['Normalized_Weight_Percent']:.4f}% "
            f"(standard={row['Standard_Used']}, unit={row['Unit']})"
        )

    if len(valid_scores):
        report.extend([
            "",
            "CORE WQI DESCRIPTIVE STATISTICS:",
            f"Mean Core WQI: {valid_scores.mean():.3f}",
            f"Median Core WQI: {valid_scores.median():.3f}",
            f"Minimum Core WQI: {valid_scores.min():.3f}",
            f"Maximum Core WQI: {valid_scores.max():.3f}",
            "",
            "INDICATIVE CATEGORY COUNTS:"
        ])
        for _, row in category_counts.iterrows():
            report.append(f"- {row['WQI_Category_Indicative']}: {row['Sample_Count']}")
    else:
        report.extend([
            "",
            "No row contains all seven required core parameters.",
            "No core WQI scores were generated."
        ])

    report.extend([
        "",
        "IMPORTANT LIMITATIONS:",
        "- This seven-parameter Core WQI is a separate cohort-specific index.",
        "- It is not directly comparable with the previous eight-parameter Step 12 WQI.",
        "- The category bands are indicative literature-style bands, not BIS categories.",
        "- WQI is a screening index, not proof of potability.",
        "- Microbiological testing is absent from this dataset.",
        "- Only complete measured records are used; no values are imputed.",
        "- Small cohort size limits generalization and does not support robust ML training.",
        "- Check the source metadata and sample identity before interpreting comparisons.",
        "",
        "OUTPUT FILES:",
        "- core_water_quality_index.csv",
        "- core_wqi_quality_ratings.csv",
        "- core_wqi_weight_contributions.csv",
        "- core_wqi_weights.csv",
        "- core_wqi_category_counts.csv",
        "- core_wqi_distribution.png (if eligible records exist)",
        "- core_wqi_category_distribution.png (if eligible records exist)",
        "- core_wqi_parameter_mapping.csv"
    ])

    (OUTPUT_DIR / "core_wqi_engineering_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nCORE COHORT SUMMARY")
    print("Total dataset records:", len(df))
    print("Complete seven-parameter rows:", int(complete_mask.sum()))
    print("Excluded rows:", int((~complete_mask).sum()))
    print("Calculated Core WQI rows:", len(valid_scores))

    print("\nNORMALIZED WEIGHTS")
    print(weight_table[["Parameter", "Normalized_Weight_Percent"]].to_string(index=False))

    if len(valid_scores):
        print("\nCORE WQI SUMMARY")
        print("Mean:", round(valid_scores.mean(), 3))
        print("Median:", round(valid_scores.median(), 3))
        print("Minimum:", round(valid_scores.min(), 3))
        print("Maximum:", round(valid_scores.max(), 3))
        print("\nCATEGORY COUNTS")
        print(category_counts.to_string(index=False))

    print("\nOutputs saved in:", OUTPUT_DIR)
    print("STEP 15 CORE WQI ENGINEERING COMPLETED.")


if __name__ == "__main__":
    main()
