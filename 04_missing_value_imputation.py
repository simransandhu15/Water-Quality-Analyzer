# =====================================================
# WATER QUALITY PREDICTION USING MACHINE LEARNING
# STEP 4: MISSING VALUE IMPUTATION
# =====================================================

import pandas as pd
import numpy as np

from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# 1. Load Selected Dataset

df = pd.read_csv("03_selected_water_quality.csv")

print("\n========== DATASET LOADED ==========")
print("Dataset Shape:", df.shape)


# 2. Identify Numerical Features

numeric_features = [
    "Electric Conductivity (μS/cm)",
    "Turbidity (NTU)",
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

numeric_features = [
    col for col in numeric_features if col in df.columns
]

for col in numeric_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# 3. Remove Features with Excessive Missing Values

missing_percentage = df[numeric_features].isnull().mean() * 100

selected_features = [
    col for col in numeric_features
    if missing_percentage[col] <= 70
    and df[col].notna().sum() >= 12
]

excluded_features = [
    col for col in numeric_features
    if col not in selected_features
]

print("\n========== FEATURE SELECTION ==========")

print("Selected Features:", selected_features)
print("Excluded Features:", excluded_features)


# 4. Prepare Numerical Dataset

numeric_df = df[selected_features].copy()

original_missing = numeric_df.isnull()


# 5. Validate KNN vs Median Imputation

print("\n========== IMPUTATION VALIDATION ==========")

validation_results = []

for col in selected_features:

    observed = numeric_df[col].dropna()

    if len(observed) < 12:
        continue

    knn_errors = []
    median_errors = []

    for seed in range(5):

        rng = np.random.default_rng(seed)

        test_count = max(1, int(len(observed) * 0.20))

        test_indices = rng.choice(
            observed.index,
            size=test_count,
            replace=False
        )

        validation_df = numeric_df.copy()

        actual_values = validation_df.loc[test_indices, col].copy()

        validation_df.loc[test_indices, col] = np.nan

        # Scale features
        scaler = StandardScaler()

        scaled_data = scaler.fit_transform(validation_df)

        # KNN Imputation
        imputer = KNNImputer(n_neighbors=3)

        imputed_data = imputer.fit_transform(scaled_data)

        restored_data = scaler.inverse_transform(imputed_data)

        feature_index = selected_features.index(col)

        predictions = restored_data[
            [numeric_df.index.get_loc(i) for i in test_indices],
            feature_index
        ]

        if np.isnan(predictions).any():
            continue

        knn_mae = mean_absolute_error(
            actual_values,
            predictions
        )

        median_value = validation_df[col].median()

        median_mae = mean_absolute_error(
            actual_values,
            np.full(len(actual_values), median_value)
        )

        knn_errors.append(knn_mae)
        median_errors.append(median_mae)

    if len(knn_errors) == 0:
        continue

    avg_knn = np.mean(knn_errors)
    avg_median = np.mean(median_errors)

    method = (
        "KNN"
        if avg_knn < avg_median
        else "Median"
    )

    validation_results.append({
        "Feature": col,
        "KNN MAE": round(avg_knn, 4),
        "Median MAE": round(avg_median, 4),
        "Selected Method": method
    })


validation_report = pd.DataFrame(validation_results)

print(validation_report.to_string(index=False))


# 6. Actual KNN Imputation

scaler = StandardScaler()

scaled_data = scaler.fit_transform(numeric_df)

knn_imputer = KNNImputer(n_neighbors=3)

knn_result = knn_imputer.fit_transform(scaled_data)

knn_result = scaler.inverse_transform(knn_result)

knn_df = pd.DataFrame(
    knn_result,
    columns=selected_features,
    index=numeric_df.index
)


# 7. Select Best Validated Method

final_df = df[
    ["Station", "Data Acquisition Time"]
].copy()

for col in selected_features:

    method = validation_report.loc[
        validation_report["Feature"] == col,
        "Selected Method"
    ]

    if len(method) == 0:
        continue

    if method.iloc[0] == "KNN":

        final_df[col] = knn_df[col]

    else:

        median_value = numeric_df[col].median()

        final_df[col] = numeric_df[col].fillna(
            median_value
        )


# 8. Preserve Imputation Flags

flags = original_missing.copy()

flags.columns = [
    col + "_was_imputed"
    for col in flags.columns
]

flags.to_csv("04_imputation_flags.csv", index=False)


# 9. Save Final Dataset

final_df.to_csv(
    "04_imputed_water_quality.csv",
    index=False
)

validation_report.to_csv(
    "04_imputation_validation.csv",
    index=False
)


# 10. Final Summary

print("\n========== IMPUTATION SUMMARY ==========")

print("Original Records:", len(df))

print("Selected Features:", len(selected_features))

print("Remaining Missing Values:", final_df.isnull().sum().sum())

print("\nImputed Dataset Shape:", final_df.shape)

print("\nImputed Dataset Saved Successfully!")

print("\nSTEP 4 COMPLETED SUCCESSFULLY!")