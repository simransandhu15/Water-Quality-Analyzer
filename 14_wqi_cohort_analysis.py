"""
STEP 14 - WQI COHORT ANALYSIS
Purpose:
- Find groups of samples measured with the same parameter combinations.
- Quantify parameter co-availability and missingness.
- Identify candidate cohorts without imputing values or changing WQI thresholds.
- Generate a missingness heatmap and audit reports.

Run from the WATER PRED project folder:
    python 14_wqi_cohort_analysis.py
"""

from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "wqi_cohort_results"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_NAME = "integrated_water_quality.csv"

# WQI parameters currently used in Step 12.
PARAMETER_ALIASES = {
    "TDS": ["total dissolved solids", "tds"],
    "Turbidity": ["turbidity"],
    "Chloride": ["chloride"],
    "Total_Alkalinity": ["total alkalinity", "alkalinity"],
    "Total_Hardness": ["total hardness"],
    "Ammonia_N": ["amonia n", "ammonia n", "amonia", "ammonia"],
    "Nitrate_N": ["nitrate n", "nitrate nitrogen"],
    "pH": ["potential of hydrogen", "ph value", "ph"],
    "Dissolved_Oxygen": ["dissolved oxygen", "do"],
    "Electrical_Conductivity": ["electric conductivity", "electrical conductivity"]
}


def normalize_name(value):
    value = str(value).replace("\ufeff", "").lower().strip()
    value = re.sub(r"[*_]+", " ", value)
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def find_column(columns, aliases):
    normalized = {col: normalize_name(col) for col in columns}
    # Prefer exact or starts-with matches.
    for alias in aliases:
        target = normalize_name(alias)
        for col, name in normalized.items():
            if name == target or name.startswith(target + " "):
                return col
    # Then allow contains matches.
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


def to_numeric_clean(series):
    text = series.astype("string").str.strip()
    text = text.replace({
        "": pd.NA, "-": pd.NA, "--": pd.NA, "NA": pd.NA,
        "N/A": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA
    })
    text = text.str.replace(",", "", regex=False)
    return pd.to_numeric(text, errors="coerce")


def main():
    print("=" * 68)
    print("STEP 14: WQI COHORT ANALYSIS")
    print("=" * 68)

    matches = list(BASE_DIR.rglob(INPUT_NAME))
    if not matches:
        raise FileNotFoundError(
            f"{INPUT_NAME} was not found under {BASE_DIR}. "
            "Keep this script in the WATER PRED project folder."
        )

    input_path = matches[0]
    df = read_csv_safely(input_path)
    print("Input:", input_path)
    print("Dataset shape:", df.shape)

    # Resolve station/date metadata for readable row-level output.
    station_col = find_column(df.columns, ["station", "station name", "sampling station"])
    date_col = find_column(
        df.columns,
        ["data acquisition time", "sampling date", "sample date",
         "date of sampling", "collection date", "date"]
    )

    # Map WQI parameters and build numeric measurement matrix.
    source_mapping = {}
    values = pd.DataFrame(index=df.index)
    mapping_rows = []

    for parameter, aliases in PARAMETER_ALIASES.items():
        source_col = find_column(df.columns, aliases)
        source_mapping[parameter] = source_col
        if source_col is not None:
            values[parameter] = to_numeric_clean(df[source_col])
            available = int(values[parameter].notna().sum())
            missing = int(values[parameter].isna().sum())
            pct = round(values[parameter].notna().mean() * 100, 2)
        else:
            values[parameter] = np.nan
            available, missing, pct = 0, len(df), 0.0

        mapping_rows.append({
            "WQI_Parameter": parameter,
            "Matched_Source_Column": source_col if source_col is not None else "NOT FOUND",
            "Available_Values": available,
            "Missing_Values": missing,
            "Availability_Percent": pct
        })

    mapping = pd.DataFrame(mapping_rows)
    mapping.to_csv(
        OUTPUT_DIR / "cohort_parameter_mapping.csv",
        index=False, encoding="utf-8-sig"
    )

    # Parameter availability summary.
    availability = mapping[[
        "WQI_Parameter", "Available_Values", "Missing_Values",
        "Availability_Percent"
    ]].copy()
    availability.to_csv(
        OUTPUT_DIR / "cohort_parameter_availability.csv",
        index=False, encoding="utf-8-sig"
    )

    # Co-availability: count of rows where both parameters have values.
    present = values.notna()
    params = list(values.columns)
    coavailability = pd.DataFrame(index=params, columns=params, dtype=int)
    for p1 in params:
        for p2 in params:
            coavailability.loc[p1, p2] = int((present[p1] & present[p2]).sum())
    coavailability = coavailability.astype(int)
    coavailability.to_csv(
        OUTPUT_DIR / "parameter_coavailability_counts.csv",
        encoding="utf-8-sig"
    )

    # Create an exact availability signature for every row.
    row_signatures = []
    for idx, row in present.iterrows():
        available_params = [p for p in params if bool(row[p])]
        row_signatures.append(" + ".join(available_params) if available_params else "NO_MAPPED_PARAMETERS")

    cohort_keys = pd.Series(row_signatures, index=df.index, name="Parameter_Cohort")
    cohort_counts = cohort_keys.value_counts(dropna=False)

    cohort_summary = pd.DataFrame({
        "Parameter_Cohort": cohort_counts.index,
        "Sample_Count": cohort_counts.values
    })
    cohort_summary["Percent_of_Dataset"] = (
        cohort_summary["Sample_Count"] / len(df) * 100
    ).round(2)
    cohort_summary.to_csv(
        OUTPUT_DIR / "parameter_cohort_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    # Row-level cohort assignments.
    row_output = pd.DataFrame({
        "Source_Row_Index": df.index,
        "Parameter_Cohort": cohort_keys,
        "Available_WQI_Parameter_Count": present.sum(axis=1).values
    })
    if station_col:
        row_output["Station"] = df[station_col].astype("string").values
    if date_col:
        row_output["Data_Acquisition_Time"] = df[date_col].astype("string").values
    for parameter in params:
        row_output[f"Has_{parameter}"] = present[parameter].values
    row_output.to_csv(
        OUTPUT_DIR / "row_cohort_assignments.csv",
        index=False, encoding="utf-8-sig"
    )

    # Candidate cohort audit for the Step 12 WQI parameter set.
    # This is a coverage audit only; it does not calculate new WQI scores.
    step12_params = [
        "TDS", "Turbidity", "Chloride", "Total_Alkalinity",
        "Total_Hardness", "Ammonia_N", "Nitrate_N", "pH"
    ]
    step12_present = present[step12_params]
    candidate_rows = []
    for minimum_count in (3, 4, 5, 6, 7, 8):
        mask = step12_present.sum(axis=1) >= minimum_count
        candidate_rows.append({
            "Minimum_Step12_Parameters_Required": minimum_count,
            "Eligible_Row_Count": int(mask.sum()),
            "Percent_of_Dataset": round(float(mask.mean() * 100), 2)
        })
    pd.DataFrame(candidate_rows).to_csv(
        OUTPUT_DIR / "step12_parameter_coverage_threshold_audit.csv",
        index=False, encoding="utf-8-sig"
    )

    # Explicitly evaluate the seven-parameter chemical/physical group that
    # appeared together in the earlier Step 12 output.
    core_group = [
        "TDS", "Turbidity", "Chloride", "Total_Alkalinity",
        "Total_Hardness", "Nitrate_N", "pH"
    ]
    core_complete = present[core_group].all(axis=1)
    core_at_least_4 = present[core_group].sum(axis=1) >= 4
    ammonia_ph = present[["Ammonia_N", "pH"]].all(axis=1)

    cohort_checks = pd.DataFrame([
        {
            "Candidate_Cohort": "Seven core chemical/physical parameters",
            "Parameters": " + ".join(core_group),
            "Rows_with_all_parameters": int(core_complete.sum()),
            "Rows_with_at_least_4_parameters": int(core_at_least_4.sum())
        },
        {
            "Candidate_Cohort": "Ammonia-N + pH",
            "Parameters": "Ammonia_N + pH",
            "Rows_with_all_parameters": int(ammonia_ph.sum()),
            "Rows_with_at_least_4_parameters": 0
        }
    ])
    cohort_checks.to_csv(
        OUTPUT_DIR / "candidate_cohort_checks.csv",
        index=False, encoding="utf-8-sig"
    )

    # Missingness heatmap. Plot parameters as rows and samples as columns.
    # Sort samples by exact cohort to make blocks visible.
    ordered_index = cohort_keys.sort_values(kind="stable").index
    heatmap_data = present.loc[ordered_index].T.astype(int)

    fig_width = max(10, min(18, 5 + len(df) * 0.22))
    fig_height = max(5, min(10, 3 + len(params) * 0.35))
    plt.figure(figsize=(fig_width, fig_height))
    plt.imshow(heatmap_data.values, aspect="auto", interpolation="nearest")
    plt.yticks(range(len(params)), params)
    plt.xticks(range(len(ordered_index)), ordered_index, rotation=90, fontsize=7)
    plt.xlabel("Source row index (sorted by parameter cohort)")
    plt.ylabel("Parameter")
    plt.title("WQI Parameter Availability (1 = available, 0 = missing)")
    plt.colorbar(label="Availability")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi_parameter_missingness_heatmap.png", dpi=180)
    plt.close()

    # Human-readable report.
    report = [
        "STEP 14 - WQI COHORT ANALYSIS REPORT",
        "=" * 60,
        f"Input file: {input_path.name}",
        f"Dataset records: {len(df)}",
        f"Dataset columns: {len(df.columns)}",
        f"Station column detected: {station_col or 'NOT FOUND'}",
        f"Date column detected: {date_col or 'NOT FOUND'}",
        "",
        "PARAMETER MAPPING AND AVAILABILITY:"
    ]
    for _, row in mapping.iterrows():
        report.append(
            f"- {row['WQI_Parameter']}: {row['Matched_Source_Column']} | "
            f"{row['Available_Values']}/{len(df)} available "
            f"({row['Availability_Percent']}%)"
        )

    report.extend([
        "",
        "MOST COMMON EXACT PARAMETER COHORTS:"
    ])
    for _, row in cohort_summary.head(10).iterrows():
        report.append(
            f"- {row['Sample_Count']} rows ({row['Percent_of_Dataset']}%): "
            f"{row['Parameter_Cohort']}"
        )

    report.extend([
        "",
        "CANDIDATE COHORT CHECKS:"
    ])
    for _, row in cohort_checks.iterrows():
        report.append(
            f"- {row['Candidate_Cohort']}: "
            f"{row['Rows_with_all_parameters']} rows with all listed parameters; "
            f"{row['Rows_with_at_least_4_parameters']} rows with at least 4 "
            "parameters (where applicable)."
        )

    report.extend([
        "",
        "IMPORTANT METHOD NOTES:",
        "- A cohort is a group of rows with the same observed parameter-availability pattern.",
        "- This script does not impute missing values or calculate/recalculate WQI.",
        "- Parameter co-availability counts show how many rows contain both measurements.",
        "- Different cohorts should not be compared as if they had identical measurement coverage.",
        "- A candidate cohort is not automatically a valid drinking-water classification group.",
        "- Verify station, sampling date, sample identity, units and source metadata before",
        "  combining or comparing measurements.",
        "",
        "OUTPUT FILES:",
        "- cohort_parameter_mapping.csv",
        "- cohort_parameter_availability.csv",
        "- parameter_coavailability_counts.csv",
        "- parameter_cohort_summary.csv",
        "- row_cohort_assignments.csv",
        "- step12_parameter_coverage_threshold_audit.csv",
        "- candidate_cohort_checks.csv",
        "- wqi_parameter_missingness_heatmap.png"
    ])

    (OUTPUT_DIR / "wqi_cohort_analysis_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nPARAMETER AVAILABILITY")
    print(availability.to_string(index=False))
    print("\nTOP PARAMETER COHORTS")
    print(cohort_summary.head(10).to_string(index=False))
    print("\nCANDIDATE COHORT CHECKS")
    print(cohort_checks.to_string(index=False))
    print("\nAll Step 14 outputs saved in:", OUTPUT_DIR)
    print("STEP 14 COHORT ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
