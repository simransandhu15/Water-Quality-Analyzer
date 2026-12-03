# ==================================================
# WATER QUALITY PREDICTION USING MACHINE LEARNING
# STEP 3: ADVANCED DATA CLEANING & FEATURE SELECTION
# ==================================================

import pandas as pd
import numpy as np

# 1. Load Integrated Dataset

df = pd.read_csv("integrated_water_quality.csv")

print("\n========== DATASET LOADED ==========")
print("Original Shape:", df.shape)


# 2. Replace Invalid Missing Value Symbols

df.replace(
    ["-", "--", "NA", "N/A", "null", ""],
    np.nan,
    inplace=True
)


# 3. Select Important Identification Columns

id_columns = [
    "Station",
    "Data Acquisition Time"
]


# 4. Select Physical Parameters

physical_features = [
    "Electric Conductivity (μS/cm)",
    "Colour",
    "Turbidity (NTU)"
]


# 5. Select Chemical Parameters

chemical_features = [
    "Potential of Hydrogen (pH)",
    "Dissolved oxygen (mg/L)",
    "Total Dissolved Solids (mg/L)",
    "Chloride (mg/L)",
    "Amonia N (mgN/L)",
    "Total Alkalinity (mg/L as CaCO3)",
    "Iron(mg/L)",
    "Zinc (mg/L)",
    "Nitrate N (mgN/L)",
    "Total Hardness (mgCaCO3/L)",
    "Hardness Calcium (mgCaCO3/L)",
    "Hardness_Magnesium (mg/L as CaCO3)"
]


# 6. Combine Selected Features

selected_features = (
    id_columns +
    physical_features +
    chemical_features
)

# Keep only columns actually present in dataset

selected_features = [
    col for col in selected_features
    if col in df.columns
]

clean_df = df[selected_features].copy()


# 7. Convert Numerical Features

numerical_features = [
    col for col in physical_features + chemical_features
    if col in clean_df.columns and col != "Colour"
]

for col in numerical_features:
    clean_df[col] = pd.to_numeric(
        clean_df[col],
        errors="coerce"
    )


# 8. Convert Date Column

clean_df["Data Acquisition Time"] = pd.to_datetime(
    clean_df["Data Acquisition Time"],
    dayfirst=True,
    errors="coerce"
)


# 9. Identify Completely Empty Features

empty_features = [
    col for col in numerical_features
    if clean_df[col].isnull().all()
]

print("\n========== EMPTY FEATURES ==========")
print(empty_features)

clean_df.drop(
    columns=empty_features,
    inplace=True
)


# 10. Generate Updated Missing Value Report

missing_report = pd.DataFrame({
    "Missing Count": clean_df.isnull().sum(),
    "Missing Percentage": (
        clean_df.isnull().mean() * 100
    ).round(2)
})

print("\n========== UPDATED MISSING REPORT ==========")
print(missing_report.to_string())


# 11. Display Selected Features

print("\n========== SELECTED FEATURES ==========")

print("Total Selected Columns:", clean_df.shape[1])

print("\nColumn Names:")

for col in clean_df.columns:
    print("-", col)


# 12. Save Selected Dataset

clean_df.to_csv(
    "03_selected_water_quality.csv",
    index=False
)


# 13. Save Updated Missing Report

missing_report.to_csv(
    "03_updated_missing_report.csv"
)


# 14. Final Summary

print("\n========== STEP 3 SUMMARY ==========")

print("Original Columns:", df.shape[1])

print("Selected Columns:", clean_df.shape[1])

print("Total Records:", clean_df.shape[0])

print("Removed Empty Features:", len(empty_features))

print("\nSelected Dataset Saved Successfully!")

print("\nSTEP 3 COMPLETED SUCCESSFULLY!")