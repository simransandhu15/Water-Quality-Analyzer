# ==========================================================
# WATER QUALITY PREDICTION PROJECT
# STEP 8: ORIGINAL SURFACE WATER DATA AUDIT
# ==========================================================

import pandas as pd
import numpy as np
import os

# 1. Load Original Dataset (Before Imputation)

file_name = "cleaned_raw_water_quality.csv"

if not os.path.exists(file_name):
    file_name = "integrated_water_quality.csv"

df = pd.read_csv(file_name)

print("\n========== ORIGINAL DATA LOADED ==========")
print("Source File:", file_name)
print("Dataset Shape:", df.shape)


# 2. Identify Station Column

station_candidates = [
    "Station",
    "Station_physical",
    "Station_chemical"
]

station_col = next(
    (col for col in station_candidates if col in df.columns),
    None
)

if station_col is None:
    raise ValueError("Station column not found in dataset!")

# 3. Identify Surface Water Records

surface_mask = ~df[station_col].astype(str).str.contains(
    "GROUND WATER|GROUNDWATER",
    case=False,
    na=False
)

surface_df = df.loc[surface_mask].copy()

print("\n========== SURFACE WATER ==========")
print("Surface Water Records:", len(surface_df))
print("Total Stations:", surface_df[station_col].nunique())


# 4. Identify Metadata Columns

metadata_keywords = [
    "station",
    "state",
    "district",
    "block",
    "village",
    "basin",
    "river",
    "agency",
    "tehsil",
    "latitude",
    "longitude",
    "date",
    "time",
    "sino",
    "code",
    "id",
    "location"
]

# Biological parameters to exclude

biological_keywords = [
    "biological",
    "bacteria",
    "bacterial",
    "coliform",
    "e.coli",
    "ecoli",
    "faecal",
    "fecal",
    "microbial",
    "plankton"
]

audit_report = []

for col in surface_df.columns:

    col_lower = col.lower()

    # Exclude metadata
    if any(word in col_lower for word in metadata_keywords):
        continue

    # Exclude biological parameters
    if any(word in col_lower for word in biological_keywords):
        continue

    # Convert possible measurements to numeric
    values = pd.to_numeric(
        surface_df[col],
        errors="coerce"
    )

    # Skip completely empty columns
    if values.notna().sum() == 0:
        continue

    total_records = len(surface_df)

    original_values = values.notna().sum()

    missing_values = values.isna().sum()

    audit_report.append({

        "Parameter": col,

        "Original Measurements": original_values,

        "Missing Values": missing_values,

        "Original Data Percentage": round(
            original_values / total_records * 100, 2
        ),

        "Minimum": values.min(),

        "Maximum": values.max(),

        "Mean": values.mean()

    })


# 5. Create Audit Report

report_df = pd.DataFrame(audit_report)

if report_df.empty:
    raise ValueError("No usable physical/chemical measurements found!")

report_df = report_df.sort_values(
    by="Original Measurements",
    ascending=False
)

print("\n========== ORIGINAL DATA AVAILABILITY ==========")

print(report_df.to_string(index=False))


# 6. Station-wise Data Availability

station_report = surface_df.groupby(
    station_col
).size().reset_index(name="Total Records")

print("\n========== STATION REPORT ==========")

print(station_report.to_string(index=False))


# 7. Save Reports

os.makedirs("surface_audit_results", exist_ok=True)

report_df.to_csv(
    "surface_audit_results/original_parameter_audit.csv",
    index=False
)

station_report.to_csv(
    "surface_audit_results/station_report.csv",
    index=False
)

surface_df.to_csv(
    "surface_audit_results/original_surface_water.csv",
    index=False
)


# 8. Final Summary

print("\n========== STEP 8 SUMMARY ==========")

print("Original Dataset Records:", len(df))

print("Surface Water Records:", len(surface_df))

print("Physical/Chemical Parameters Found:", len(report_df))

print("Total Surface Stations:", surface_df[station_col].nunique())

print("\nAll Audit Reports Saved Successfully!")

print("\nSTEP 8 COMPLETED SUCCESSFULLY!")