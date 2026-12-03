# ==========================================
# WATER QUALITY PREDICTION PROJECT
# STEP 1: DATA LOADING & INTEGRATION
# ==========================================

import pandas as pd
import numpy as np

# 1. Load Chemical Dataset
chemical_df = pd.read_csv(
    "swq_chemical_parameter_manual_cpcb_ch_2021_2025.csv"
)

# 2. Load Physical Dataset
physical_df = pd.read_csv(
    "swq_physical_parameter_manual_cpcb_ch_2021_2025.csv"
)

print("\n========== DATASET LOADED SUCCESSFULLY ==========")

# 3. Display Dataset Shapes
print("\nChemical Dataset Shape:", chemical_df.shape)
print("Physical Dataset Shape:", physical_df.shape)

# 4. Display First Five Records
print("\n========== CHEMICAL DATASET ==========")
print(chemical_df.head())

print("\n========== PHYSICAL DATASET ==========")
print(physical_df.head())

# 5. Check Missing Values
print("\n========== CHEMICAL MISSING VALUES ==========")
print(chemical_df.isnull().sum())

print("\n========== PHYSICAL MISSING VALUES ==========")
print(physical_df.isnull().sum())

# 6. Check Duplicate Records
print("\nChemical Duplicates:", chemical_df.duplicated().sum())
print("Physical Duplicates:", physical_df.duplicated().sum())

# 7. Integrate Both Datasets
merged_df = pd.merge(
    chemical_df,
    physical_df,
    on=["Station", "Data Acquisition Time"],
    how="inner",
    suffixes=("_chemical", "_physical")
)

# 8. Display Integrated Dataset
print("\n========== INTEGRATED DATASET ==========")

print("Merged Dataset Shape:", merged_df.shape)

print("\nFirst Five Records:")
print(merged_df.head())

# 9. Save Integrated Dataset
merged_df.to_csv("integrated_water_quality.csv", index=False)

print("\nIntegrated Dataset Saved Successfully!")

# 10. Final Information
print("\n========== FINAL SUMMARY ==========")

print("Chemical Records:", len(chemical_df))
print("Physical Records:", len(physical_df))
print("Integrated Records:", len(merged_df))

print("\nSTEP 1 COMPLETED SUCCESSFULLY!")