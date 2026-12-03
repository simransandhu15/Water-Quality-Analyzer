"""
STEP 16 - WQI MATHEMATICAL VALIDATION & CORRECTION

Corrects the pH weighting standard used in Step 15.

Key distinction:
- Weighting standard for pH: 8.5 (upper acceptable limit used for 1/Si).
- pH quality rating: two-sided around ideal pH 7.0, with limits 6.5 and 8.5.

Recalculates the same seven-parameter complete cohort from the original
integrated_water_quality.csv and compares it with Step 15 scores when
core_wqi_results/core_water_quality_index.csv is available.

No imputation. No modification of original input or Step 15 outputs.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "wqi_validation_results"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_NAME = "integrated_water_quality.csv"
OLD_STEP15_PATH = BASE_DIR / "core_wqi_results" / "core_water_quality_index.csv"

NITRATE_FACTOR = 4.43
PH_LOWER = 6.5
PH_IDEAL = 7.0
PH_UPPER = 8.5

# Standards and units used for this seven-parameter core cohort.
# For pH, 8.5 is used as the weighting standard (Si), while the
# two-sided rating uses the distances 7.0-6.5 and 8.5-7.0.
PARAMETERS = {
    "TDS": {
        "aliases": ["total dissolved solids", "tds"],
        "standard": 500.0, "ideal": 0.0, "unit": "mg/L"
    },
    "Turbidity": {
        "aliases": ["turbidity"],
        "standard": 1.0, "ideal": 0.0, "unit": "NTU"
    },
    "Chloride": {
        "aliases": ["chloride"],
        "standard": 250.0, "ideal": 0.0, "unit": "mg/L"
    },
    "Total_Alkalinity": {
        "aliases": ["total alkalinity", "alkalinity"],
        "standard": 200.0, "ideal": 0.0, "unit": "mg/L as CaCO3"
    },
    "Total_Hardness": {
        "aliases": ["total hardness"],
        "standard": 200.0, "ideal": 0.0, "unit": "mg/L as CaCO3"
    },
    "Nitrate_N": {
        "aliases": ["nitrate n", "nitrate nitrogen"],
        "standard": 45.0, "ideal": 0.0, "unit": "mg/L as NO3"
    },
    "pH": {
        "aliases": ["potential of hydrogen", "ph value", "ph"],
        "standard": 8.5, "ideal": 7.0, "unit": "pH units"
    }
}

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


def classify_wqi(value):
    for upper, label in WQI_BANDS:
        if value <= upper:
            return label
    return "UNCLASSIFIED"


def main():
    print("=" * 72)
    print("STEP 16: WQI MATHEMATICAL VALIDATION & CORRECTION")
    print("=" * 72)

    input_matches = list(BASE_DIR.rglob(INPUT_NAME))
    if not input_matches:
        raise FileNotFoundError(
            f"{INPUT_NAME} not found under {BASE_DIR}. "
            "Keep this script in the WATER PRED project folder."
        )

    input_path = input_matches[0]
    df = read_csv_safely(input_path)
    print("Input:", input_path)
    print("Dataset shape:", df.shape)

    station_col = find_column(df.columns, ["station", "station name", "sampling station"])
    date_col = find_column(
        df.columns,
        ["data acquisition time", "sampling date", "sample date",
         "date of sampling", "collection date", "date"]
    )

    measured = pd.DataFrame(index=df.index)
    mapping_rows = []

    for parameter, spec in PARAMETERS.items():
        source_col = find_column(df.columns, spec["aliases"])
        if source_col is None:
            measured[parameter] = np.nan
            available = 0
        else:
            measured[parameter] = clean_numeric(df[source_col])
            available = int(measured[parameter].notna().sum())

        mapping_rows.append({
            "Parameter": parameter,
            "Source_Column": source_col if source_col is not None else "NOT FOUND",
            "Available_Values": available,
            "Weighting_Standard_Si": spec["standard"],
            "Ideal_Value_V0": spec["ideal"],
            "Unit": spec["unit"]
        })

    pd.DataFrame(mapping_rows).to_csv(
        OUTPUT_DIR / "step16_parameter_mapping.csv",
        index=False, encoding="utf-8-sig"
    )

    required = list(PARAMETERS.keys())
    complete_mask = measured[required].notna().all(axis=1)
    cohort = measured.loc[complete_mask, required].copy()

    # Convert measured nitrate-N to nitrate ion concentration.
    cohort["Nitrate_N"] = cohort["Nitrate_N"] * NITRATE_FACTOR

    # Recalculate normalized inverse-standard weights.
    inverse_standards = {
        p: 1.0 / PARAMETERS[p]["standard"] for p in required
    }
    k = 1.0 / sum(inverse_standards.values())
    weights = {p: k * inverse_standards[p] for p in required}

    # Parameter quality ratings.
    ratings = pd.DataFrame(index=cohort.index)
    for parameter in required:
        values = cohort[parameter]
        if parameter == "pH":
            qi = pd.Series(np.nan, index=values.index, dtype=float)
            below = values < PH_IDEAL
            at_or_above = values >= PH_IDEAL
            qi.loc[below] = (
                (PH_IDEAL - values.loc[below]) /
                (PH_IDEAL - PH_LOWER) * 100.0
            )
            qi.loc[at_or_above] = (
                (values.loc[at_or_above] - PH_IDEAL) /
                (PH_UPPER - PH_IDEAL) * 100.0
            )
            ratings[parameter] = qi
        else:
            spec = PARAMETERS[parameter]
            ratings[parameter] = (
                (values - spec["ideal"]) /
                (spec["standard"] - spec["ideal"]) * 100.0
            )

    # WQI = sum(Wi * Qi) / sum(Wi); weights sum to 1.
    contributions = ratings.copy()
    for parameter in required:
        contributions[parameter] = ratings[parameter] * weights[parameter]

    corrected_wqi = contributions.sum(axis=1) / sum(weights.values())
    corrected_category = corrected_wqi.map(classify_wqi)

    # Row-level output with source metadata and measured values.
    result = pd.DataFrame({"Source_Row_Index": cohort.index})
    if station_col:
        result["Station"] = df.loc[cohort.index, station_col].astype("string").values
    if date_col:
        result["Data_Acquisition_Time"] = df.loc[cohort.index, date_col].astype("string").values

    for parameter in required:
        result[f"{parameter}_Measured"] = cohort[parameter].values

    result["Corrected_Core_WQI"] = corrected_wqi.values
    result["Corrected_WQI_Category"] = corrected_category.values

    # Load prior Step 15 scores, if available, and compare by original row index.
    if OLD_STEP15_PATH.exists():
        old = read_csv_safely(OLD_STEP15_PATH)
        if "Source_Row_Index" in old.columns and "Core_WQI" in old.columns:
            old_subset = old[["Source_Row_Index", "Core_WQI"]].copy()
            old_subset["Source_Row_Index"] = pd.to_numeric(
                old_subset["Source_Row_Index"], errors="coerce"
            )
            result["Source_Row_Index"] = pd.to_numeric(
                result["Source_Row_Index"], errors="coerce"
            )
            result = result.merge(
                old_subset,
                on="Source_Row_Index",
                how="left",
                validate="one_to_one"
            )
            result.rename(columns={"Core_WQI": "Step15_Original_Core_WQI"}, inplace=True)
            result["WQI_Change_Corrected_Minus_Step15"] = (
                result["Corrected_Core_WQI"] - result["Step15_Original_Core_WQI"]
            )
            result["Step15_Original_Category"] = result["Step15_Original_Core_WQI"].map(
                lambda x: classify_wqi(x) if pd.notna(x) else "NOT_AVAILABLE"
            )
            result["Category_Changed"] = (
                result["Step15_Original_Category"] != result["Corrected_WQI_Category"]
            )
        else:
            result["Step15_Original_Core_WQI"] = np.nan
            result["WQI_Change_Corrected_Minus_Step15"] = np.nan
            result["Step15_Original_Category"] = "NOT_AVAILABLE"
            result["Category_Changed"] = False
    else:
        result["Step15_Original_Core_WQI"] = np.nan
        result["WQI_Change_Corrected_Minus_Step15"] = np.nan
        result["Step15_Original_Category"] = "NOT_AVAILABLE"
        result["Category_Changed"] = False

    result.to_csv(
        OUTPUT_DIR / "corrected_core_wqi_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    # Save corrected Qi ratings.
    rating_output = pd.DataFrame({"Source_Row_Index": cohort.index})
    for parameter in required:
        rating_output[f"{parameter}_Qi"] = ratings[parameter].values
    rating_output.to_csv(
        OUTPUT_DIR / "corrected_core_wqi_quality_ratings.csv",
        index=False, encoding="utf-8-sig"
    )

    # Save weights and per-parameter weighted contributions.
    weight_rows = []
    for parameter in required:
        weight_rows.append({
            "Parameter": parameter,
            "Weighting_Standard_Si": PARAMETERS[parameter]["standard"],
            "Normalized_Weight": weights[parameter],
            "Normalized_Weight_Percent": weights[parameter] * 100.0,
            "Unit": PARAMETERS[parameter]["unit"]
        })
    weight_table = pd.DataFrame(weight_rows)
    weight_table.to_csv(
        OUTPUT_DIR / "corrected_core_wqi_weights.csv",
        index=False, encoding="utf-8-sig"
    )

    contribution_output = pd.DataFrame({"Source_Row_Index": cohort.index})
    for parameter in required:
        contribution_output[f"{parameter}_Weighted_Contribution"] = (
            contributions[parameter].values
        )
    contribution_output["Corrected_Core_WQI"] = corrected_wqi.values
    contribution_output.to_csv(
        OUTPUT_DIR / "corrected_core_wqi_contributions.csv",
        index=False, encoding="utf-8-sig"
    )

    # Parameter contribution summary across the selected cohort.
    contribution_summary = pd.DataFrame([
        {
            "Parameter": p,
            "Normalized_Weight_Percent": weights[p] * 100.0,
            "Mean_Qi": ratings[p].mean(),
            "Mean_Weighted_Contribution": contributions[p].mean()
        }
        for p in required
    ])
    contribution_summary.to_csv(
        OUTPUT_DIR / "parameter_contribution_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    category_counts = (
        result["Corrected_WQI_Category"]
        .value_counts()
        .rename_axis("WQI_Category")
        .reset_index(name="Sample_Count")
    )
    category_counts.to_csv(
        OUTPUT_DIR / "corrected_wqi_category_counts.csv",
        index=False, encoding="utf-8-sig"
    )

    # Old vs corrected WQI scatter plot.
    has_old = result["Step15_Original_Core_WQI"].notna().any()
    if has_old:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            result["Step15_Original_Core_WQI"],
            result["Corrected_Core_WQI"]
        )
        max_value = max(
            result["Step15_Original_Core_WQI"].max(),
            result["Corrected_Core_WQI"].max()
        )
        plt.plot([0, max_value], [0, max_value], linestyle="--")
        plt.xlabel("Step 15 original Core WQI")
        plt.ylabel("Step 16 corrected Core WQI")
        plt.title("Original vs Corrected Core WQI")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "old_vs_corrected_wqi.png", dpi=180)
        plt.close()

    # Corrected WQI distribution.
    if len(corrected_wqi):
        plt.figure(figsize=(9, 5))
        plt.hist(corrected_wqi, bins=min(10, max(3, len(corrected_wqi))))
        plt.xlabel("Corrected Core WQI")
        plt.ylabel("Number of samples")
        plt.title("Corrected Seven-Parameter Core WQI Distribution")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "corrected_core_wqi_distribution.png", dpi=180)
        plt.close()

    # Report.
    report = [
        "STEP 16 - WQI MATHEMATICAL VALIDATION & CORRECTION REPORT",
        "=" * 68,
        f"Input file: {input_path.name}",
        f"Dataset records: {len(df)}",
        f"Complete seven-parameter cohort records: {len(cohort)}",
        f"Rows excluded due to missing one or more core parameters: {int((~complete_mask).sum())}",
        "",
        "CORRECTION APPLIED:",
        "- Step 15 used pH standard Si = 1.5 in inverse-standard weighting.",
        "- Step 16 uses pH weighting standard Si = 8.5.",
        "- pH ideal value remains 7.0.",
        "- pH rating remains two-sided using lower limit 6.5 and upper limit 8.5.",
        "- The pH rating distance (1.5) is not used as the inverse-standard weight denominator.",
        "",
        "FORMULAS:",
        "- Wi = K / Si; K = 1 / sum(1 / Si).",
        "- Qi for concentration parameters = ((Vi - V0) / (Si - V0)) * 100.",
        "- pH Qi = (7 - observed pH) / (7 - 6.5) * 100 when pH < 7.",
        "- pH Qi = (observed pH - 7) / (8.5 - 7) * 100 when pH >= 7.",
        "- WQI = sum(Wi * Qi) / sum(Wi).",
        "- Nitrate-N converted to nitrate as NO3 using factor 4.43.",
        "",
        "CORRECTED NORMALIZED WEIGHTS:"
    ]
    for _, row in weight_table.iterrows():
        report.append(
            f"- {row['Parameter']}: {row['Normalized_Weight_Percent']:.4f}% "
            f"(Si={row['Weighting_Standard_Si']})"
        )

    report.extend([
        "",
        "CORRECTED WQI STATISTICS:",
        f"Mean: {corrected_wqi.mean():.3f}" if len(corrected_wqi) else "Mean: N/A",
        f"Median: {corrected_wqi.median():.3f}" if len(corrected_wqi) else "Median: N/A",
        f"Minimum: {corrected_wqi.min():.3f}" if len(corrected_wqi) else "Minimum: N/A",
        f"Maximum: {corrected_wqi.max():.3f}" if len(corrected_wqi) else "Maximum: N/A",
        "",
        "CORRECTED CATEGORY COUNTS:"
    ])
    for _, row in category_counts.iterrows():
        report.append(f"- {row['WQI_Category']}: {row['Sample_Count']}")

    if has_old:
        changed = int(result["Category_Changed"].sum())
        report.extend([
            "",
            "STEP 15 VS STEP 16 COMPARISON:",
            f"Rows matched to Step 15: {int(result['Step15_Original_Core_WQI'].notna().sum())}",
            f"Rows with changed indicative category: {changed}",
            f"Mean Step 15 WQI: {result['Step15_Original_Core_WQI'].mean():.3f}",
            f"Mean corrected WQI: {result['Corrected_Core_WQI'].mean():.3f}",
            f"Mean WQI change: {result['WQI_Change_Corrected_Minus_Step15'].mean():.3f}"
        ])
    else:
        report.extend([
            "",
            "STEP 15 comparison file not found or did not contain expected columns.",
            "Corrected WQI was still calculated from the original integrated dataset."
        ])

    report.extend([
        "",
        "INTERPRETATION AND LIMITATIONS:",
        "- This is a mathematical correction to the seven-parameter cohort method.",
        "- The corrected index is not directly comparable with the Step 12 eight-parameter WQI.",
        "- Indicative WQI bands are not BIS regulatory categories.",
        "- WQI is a screening index, not proof of potability.",
        "- Microbiological testing is absent.",
        "- Only complete measured records are used; no imputation is performed.",
        "- The cohort is small; results are descriptive and do not support robust ML training.",
        "- Weighting standard choices and the WQI method should be documented in the project.",
        "",
        "OUTPUT FILES:",
        "- corrected_core_wqi_comparison.csv",
        "- corrected_core_wqi_quality_ratings.csv",
        "- corrected_core_wqi_weights.csv",
        "- corrected_core_wqi_contributions.csv",
        "- parameter_contribution_summary.csv",
        "- corrected_wqi_category_counts.csv",
        "- old_vs_corrected_wqi.png (if Step 15 comparison available)",
        "- corrected_core_wqi_distribution.png",
        "- step16_wqi_validation_report.txt"
    ])

    (OUTPUT_DIR / "step16_wqi_validation_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nCORRECTED NORMALIZED WEIGHTS")
    print(weight_table[["Parameter", "Normalized_Weight_Percent"]].to_string(index=False))
    print("\nCORRECTED WQI SUMMARY")
    print("Complete cohort rows:", len(cohort))
    if len(corrected_wqi):
        print("Mean:", round(corrected_wqi.mean(), 3))
        print("Median:", round(corrected_wqi.median(), 3))
        print("Minimum:", round(corrected_wqi.min(), 3))
        print("Maximum:", round(corrected_wqi.max(), 3))
    print("\nCATEGORY COUNTS")
    print(category_counts.to_string(index=False))
    if has_old:
        print("\nCategories changed:", int(result["Category_Changed"].sum()))
    print("\nOutputs saved in:", OUTPUT_DIR)
    print("STEP 16 VALIDATION COMPLETED.")


if __name__ == "__main__":
    main()
