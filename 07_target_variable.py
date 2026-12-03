# =====================================================
# WATER QUALITY PREDICTION PROJECT
# STEP 7: SURFACE WATER DATA PREPARATION
# =====================================================

import pandas as pd
import numpy as np

# 1. Load Imputed Dataset

df = pd.read_csv("04_imputed_water_quality.csv")

# Load Imputation Flags

flags = pd.read_csv("04_imputation_flags.csv")

print("\n========== DATASET LOADED ==========")

print("Original Records:", len(df))


# 2. Identify Surface Water Records

surface_mask = ~df["Station"].str.contains(
    "GROUND WATER",
    case=False,
    na=False
)

surface_df = df.loc[surface_mask].copy()

surface_flags = flags.loc[surface_mask].copy()


# 3. Display Surface Water Stations

print("\n========== SURFACE WATER STATIONS ==========")

print(surface_df["Station"].value_counts())


# 4. Identify Numerical Features

numeric_features = surface_df.select_dtypes(
    include=np.number
).columns.tolist()


# 5. Check Original and Imputed Values

report = []

for col in numeric_features:

    flag_col = col + "_was_imputed"

    if flag_col in surface_flags.columns:

        imputed_count = int(
            surface_flags[flag_col].astype(bool).sum()
        )

    else:

        imputed_count = 0

    original_count = len(surface_df) - imputed_count

    report.append({

        "Parameter": col,

        "Total Records": len(surface_df),

        "Original Values": original_count,

        "Imputed Values": imputed_count,

        "Original Data Percentage": round(
            original_count / len(surface_df) * 100, 2
        )

    })


availability_report = pd.DataFrame(report)


# 6. Display Data Availability

print("\n========== PARAMETER AVAILABILITY ==========")

print(availability_report.to_string(index=False))


# 7. Save Surface Water Dataset

surface_df.to_csv(
    "07_surface_water_dataset.csv",
    index=False
)


# 8. Save Availability Report

availability_report.to_csv(
    "07_surface_water_availability.csv",
    index=False
)


# 9. Final Summary

print("\n========== STEP 7 SUMMARY ==========")

print("Original Records:", len(df))

print("Surface Water Records:", len(surface_df))

print("Groundwater Records:", len(df) - len(surface_df))

print("Total Surface Water Stations:",
      surface_df["Station"].nunique())

print("\nSurface Water Dataset Saved!")

print("\nSTEP 7 COMPLETED SUCCESSFULLY!")