# ==========================================
# WATER QUALITY PREDICTION PROJECT
# STEP 2: DATA CLEANING & MISSING VALUE ANALYSIS
# ==========================================

import pandas as pd
import numpy as np

# 1. Load Integrated Dataset

df = pd.read_csv("integrated_water_quality.csv")

print("\n========== DATASET LOADED ==========")

print("Dataset Shape:", df.shape)


# 2. Handle Common Missing Value Symbols

df.replace(
    ["-", "--", "NA", "N/A", "null", ""],
    np.nan,
    inplace=True
)


# 3. Dataset Information

print("\n========== DATASET INFORMATION ==========")

df.info()


# 4. Check Duplicate Records

print("\n========== DUPLICATE ANALYSIS ==========")

duplicates = df.duplicated().sum()

print("Duplicate Records:", duplicates)


# 5. Missing Values Count

print("\n========== MISSING VALUE COUNT ==========")

missing_values = df.isnull().sum()

print(missing_values)


# 6. Missing Value Percentage

print("\n========== MISSING VALUE PERCENTAGE ==========")

missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_report = pd.DataFrame({
    "Missing Values": missing_values,
    "Missing Percentage": missing_percentage.round(2)
})

missing_report = missing_report.sort_values(
    by="Missing Percentage",
    ascending=False
)

print(missing_report.to_string())


# 7. Completely Empty Columns

print("\n========== COMPLETELY EMPTY COLUMNS ==========")

empty_columns = df.columns[df.isnull().all()].tolist()

print("Total Empty Columns:", len(empty_columns))

print(empty_columns)


# 8. Save Missing Value Report

missing_report.to_csv(
    "missing_value_report.csv"
)

print("\nMissing Value Report Saved!")


# 9. Save Cleaned Raw Dataset

df.to_csv(
    "cleaned_raw_water_quality.csv",
    index=False
)

print("\nCleaned Raw Dataset Saved!")


# 10. Final Summary

print("\n========== STEP 2 SUMMARY ==========")

print("Total Records:", df.shape[0])

print("Total Columns:", df.shape[1])

print("Duplicate Records:", duplicates)

print("Completely Empty Columns:", len(empty_columns))

print("\nSTEP 2 COMPLETED SUCCESSFULLY!")