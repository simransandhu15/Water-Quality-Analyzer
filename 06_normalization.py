# =====================================================
# WATER QUALITY PREDICTION USING MACHINE LEARNING
# STEP 6: DATA NORMALIZATION
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.preprocessing import StandardScaler, MinMaxScaler

# 1. Load Imputed Dataset

df = pd.read_csv("04_imputed_water_quality.csv")

print("\n========== DATASET LOADED ==========")
print("Dataset Shape:", df.shape)


# 2. Identify Numerical Features

numeric_features = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\nNumerical Features:")
print(numeric_features)


# 3. Create Output Folder

os.makedirs("normalization_results", exist_ok=True)


# 4. Prepare Numerical Data

numeric_df = df[numeric_features].copy()


# 5. Apply StandardScaler

standard_scaler = StandardScaler()

standard_scaled = standard_scaler.fit_transform(
    numeric_df
)

standard_df = pd.DataFrame(
    standard_scaled,
    columns=numeric_features
)

print("\n========== STANDARD SCALER ==========")

print(standard_df.describe().round(3))


# 6. Apply MinMaxScaler

minmax_scaler = MinMaxScaler()

minmax_scaled = minmax_scaler.fit_transform(
    numeric_df
)

minmax_df = pd.DataFrame(
    minmax_scaled,
    columns=numeric_features
)

print("\n========== MINMAX SCALER ==========")

print(minmax_df.describe().round(3))


# 7. Preserve Identification Columns

standard_final = df.drop(
    columns=numeric_features
).reset_index(drop=True)

minmax_final = standard_final.copy()

standard_final = pd.concat(
    [standard_final, standard_df],
    axis=1
)

minmax_final = pd.concat(
    [minmax_final, minmax_df],
    axis=1
)


# 8. Save Normalized Datasets

standard_final.to_csv(
    "normalization_results/standard_scaled_water_quality.csv",
    index=False
)

minmax_final.to_csv(
    "normalization_results/minmax_scaled_water_quality.csv",
    index=False
)


# 9. Save Scaler Models

joblib.dump(
    standard_scaler,
    "normalization_results/standard_scaler.pkl"
)

joblib.dump(
    minmax_scaler,
    "normalization_results/minmax_scaler.pkl"
)


# 10. Compare Original and Scaled Distributions

comparison = pd.DataFrame({

    "Feature": numeric_features,

    "Original Mean": numeric_df.mean().values,

    "Standard Scaler Mean": standard_df.mean().values,

    "MinMax Minimum": minmax_df.min().values,

    "MinMax Maximum": minmax_df.max().values

})

print("\n========== NORMALIZATION COMPARISON ==========")

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "normalization_results/normalization_comparison.csv",
    index=False
)


# 11. Generate Boxplots

plt.figure(figsize=(12, 6))

sns.boxplot(data=standard_df)

plt.xticks(rotation=45, ha="right")

plt.title("StandardScaler - Feature Distribution")

plt.tight_layout()

plt.savefig(
    "normalization_results/standard_scaler_boxplot.png"
)

plt.close()


plt.figure(figsize=(12, 6))

sns.boxplot(data=minmax_df)

plt.xticks(rotation=45, ha="right")

plt.title("MinMaxScaler - Feature Distribution")

plt.tight_layout()

plt.savefig(
    "normalization_results/minmax_scaler_boxplot.png"
)

plt.close()


# 12. Final Summary

print("\n========== STEP 6 SUMMARY ==========")

print("Original Records:", len(df))

print("Numerical Features:", len(numeric_features))

print("StandardScaler Applied Successfully!")

print("MinMaxScaler Applied Successfully!")

print("\nNormalized Datasets Saved Successfully!")

print("\nSTEP 6 COMPLETED SUCCESSFULLY!")