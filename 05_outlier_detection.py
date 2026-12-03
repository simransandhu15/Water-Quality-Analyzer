# =====================================================
# WATER QUALITY PREDICTION USING MACHINE LEARNING
# STEP 5: OUTLIER DETECTION USING IQR
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Load Imputed Dataset

df = pd.read_csv("04_imputed_water_quality.csv")

flags = pd.read_csv("04_imputation_flags.csv")

print("\n========== DATASET LOADED ==========")
print("Dataset Shape:", df.shape)


# 2. Identify Numerical Features

numeric_features = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\nNumerical Features:", len(numeric_features))


# 3. Create Output Folder

os.makedirs("outlier_results", exist_ok=True)


# 4. Detect Outliers Using IQR

outlier_report = []
outlier_records = []

for col in numeric_features:

    # Get original observation status
    flag_col = col + "_was_imputed"

    if flag_col in flags.columns:

        originally_observed = ~flags[flag_col].astype(bool)

    else:

        originally_observed = pd.Series(
            True, index=df.index
        )

    # Calculate IQR using original observed values only
    observed_values = df.loc[originally_observed, col].dropna()

    if len(observed_values) < 5:
        print(f"Skipping {col}: insufficient observed values")
        continue

    Q1 = observed_values.quantile(0.25)
    Q3 = observed_values.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify outliers among actual observations
    observed_outliers = (
        originally_observed &
        ((df[col] < lower_bound) | (df[col] > upper_bound))
    )

    # Identify imputed estimates outside observed range
    imputed_outliers = (
        (~originally_observed) &
        ((df[col] < lower_bound) | (df[col] > upper_bound))
    )

    outlier_count = int(observed_outliers.sum())

    imputed_outlier_count = int(imputed_outliers.sum())

    outlier_report.append({

        "Feature": col,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Observed Outliers": outlier_count,
        "Imputed Estimates Outside Bounds": imputed_outlier_count

    })

    # Save observed outlier records
    for idx in df.index[observed_outliers]:

        outlier_records.append({

            "Row Number": idx + 1,
            "Station": df.loc[idx, "Station"],
            "Feature": col,
            "Value": df.loc[idx, col],
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound

        })


# 5. Generate Outlier Report

report_df = pd.DataFrame(outlier_report)

print("\n========== OUTLIER ANALYSIS ==========")

print(report_df.to_string(index=False))


# 6. Save Outlier Records

outlier_details = pd.DataFrame(outlier_records)

outlier_details.to_csv(
    "outlier_results/outlier_records.csv",
    index=False
)


# 7. Save Statistical Report

report_df.to_csv(
    "outlier_results/outlier_summary.csv",
    index=False
)


# 8. Generate Boxplots

for col in numeric_features:

    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[col])

    plt.title(f"Outlier Detection - {col}")

    plt.xlabel(col)

    plt.tight_layout()

    safe_name = "".join(
        c if c.isalnum() else "_"
        for c in col
    )

    plt.savefig(
        f"outlier_results/{safe_name}_boxplot.png"
    )

    plt.close()


# 9. Final Summary

print("\n========== STEP 5 SUMMARY ==========")

print("Total Features Analysed:", len(report_df))

print("Observed Outlier Records:", len(outlier_details))

print(
    "Imputed Estimates Outside Bounds:",
    report_df["Imputed Estimates Outside Bounds"].sum()
)

print("\nOutlier Reports Saved Successfully!")

print("\nSTEP 5 COMPLETED SUCCESSFULLY!")