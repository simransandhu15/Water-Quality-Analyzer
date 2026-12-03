import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# STEP 10: FEATURE ANALYSIS
# ==========================================

print("\n========== FEATURE ANALYSIS ==========")

# Load Dataset
df = pd.read_csv("integrated_water_quality.csv")

# Create output directory
os.makedirs("feature_analysis_results", exist_ok=True)

# Selected Water Quality Features
candidate_features = [
    "Amonia N (mgN/L)",
    "Chloride (mg/L)",
    "Dissolved oxygen (mg/L)",
    "Total Dissolved Solids (mg/L)",
    "Potential of Hydrogen (pH)",
    "Total Alkalinity (mg/L as CaCO3)",
    "Hardness Calcium (mgCaCO3/L)",
    "Hardness_Magnesium (mg/L as CaCO3)",
    "Total Hardness (mgCaCO3/L)",
    "Nitrate N (mgN/L)",
    "Electric Conductivity (μS/cm)",
    "Turbidity (NTU)"
]

# Check Available Features
available_features = [
    col for col in candidate_features
    if col in df.columns
]

# Convert to numeric
feature_df = df[available_features].apply(
    pd.to_numeric, errors="coerce"
)

# Feature Availability Report
availability = pd.DataFrame({
    "Feature": feature_df.columns,
    "Available Values": feature_df.notna().sum().values,
    "Missing Values": feature_df.isna().sum().values,
    "Missing Percentage": (
        feature_df.isna().mean().values * 100
    ).round(2)
})

availability.to_csv(
    "feature_analysis_results/feature_availability.csv",
    index=False
)

print("\nFEATURE AVAILABILITY:")
print(availability.to_string(index=False))

# Select features with at least 10 observations
selected_features = [
    col for col in feature_df.columns
    if feature_df[col].notna().sum() >= 10
]

analysis_df = feature_df[selected_features]

print("\nSelected Features:", len(selected_features))

# ==========================================
# CORRELATION ANALYSIS
# ==========================================

correlation = analysis_df.corr(
    method="pearson",
    min_periods=5
)

correlation.to_csv(
    "feature_analysis_results/correlation_matrix.csv"
)

# Pairwise observation counts
pair_counts = pd.DataFrame(
    index=selected_features,
    columns=selected_features
)

for col1 in selected_features:
    for col2 in selected_features:
        pair_counts.loc[col1, col2] = (
            analysis_df[[col1, col2]].dropna().shape[0]
        )

pair_counts.to_csv(
    "feature_analysis_results/correlation_sample_counts.csv"
)

# ==========================================
# CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("Water Quality Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    "feature_analysis_results/correlation_heatmap.png",
    dpi=300
)

plt.close()

# ==========================================
# STATISTICAL SUMMARY
# ==========================================

analysis_df.describe().to_csv(
    "feature_analysis_results/feature_statistics.csv"
)

print("\nCorrelation Matrix Saved!")
print("Heatmap Generated Successfully!")

print("\nSTEP 10 COMPLETED SUCCESSFULLY!")