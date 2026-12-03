import os
import pandas as pd
import numpy as np

# ==========================================
# STEP 11: FEATURE SELECTION
# ==========================================

print("\n======================================")
print("     STEP 11: FEATURE SELECTION")
print("======================================")

# 1. Load Dataset

possible_paths = [
    "integrated_water_quality.csv",
    "data/integrated_water_quality.csv"
]

file_path = next(
    (p for p in possible_paths if os.path.exists(p)),
    None
)

if file_path is None:
    raise FileNotFoundError(
        "integrated_water_quality.csv not found!"
    )

df = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 2. Create Output Folder

output_folder = "feature_analysis_results"
os.makedirs(output_folder, exist_ok=True)

# 3. Identify Numerical Features

numeric_df = df.select_dtypes(include=np.number).copy()

# Remove identifiers and geographical columns

excluded_columns = [
    "SlNo", "SlNo_chemical", "SlNo_physical",
    "Latitude", "Longitude",
    "Latitude_chemical", "Longitude_chemical",
    "Latitude_physical", "Longitude_physical",
    "State LGD Code", "District LGD Code"
]

numeric_df.drop(
    columns=[
        col for col in excluded_columns
        if col in numeric_df.columns
    ],
    inplace=True
)

print("\nNumerical Features Found:", len(numeric_df.columns))

# 4. Feature Availability Analysis

total_records = len(df)

availability = numeric_df.notna().sum()
missing = numeric_df.isna().sum()

availability_percentage = (
    availability / total_records
) * 100

# 5. Calculate Variance

variance = numeric_df.var()

# 6. Feature Ranking

ranking_df = pd.DataFrame({
    "Feature": numeric_df.columns,
    "Available Values": availability.values,
    "Missing Values": missing.values,
    "Availability Percentage": availability_percentage.values,
    "Variance": variance.values
})

# Score based on availability and variance

ranking_df["Feature Score"] = (
    ranking_df["Availability Percentage"] / 100
)

ranking_df.loc[
    ranking_df["Variance"] <= 0,
    "Feature Score"
] = 0

ranking_df = ranking_df.sort_values(
    by="Feature Score",
    ascending=False
)

# 7. Select Candidate Features

MIN_AVAILABILITY = 20

selected_df = ranking_df[
    (ranking_df["Availability Percentage"] >= MIN_AVAILABILITY)
    & (ranking_df["Variance"] > 0)
].copy()

selected_features = selected_df["Feature"].tolist()

print("\nSelected Candidate Features:", len(selected_features))

# 8. Correlation Analysis

candidate_data = numeric_df[selected_features]

correlation_matrix = candidate_data.corr(
    method="pearson",
    min_periods=10
)

sample_counts = candidate_data.notna().astype(int).T.dot(
    candidate_data.notna().astype(int)
)

correlation_matrix.to_csv(
    os.path.join(output_folder, "step11_correlation_matrix.csv")
)

# 9. Identify Highly Correlated Feature Pairs

correlation_pairs = []

for i in range(len(selected_features)):
    for j in range(i + 1, len(selected_features)):

        feature_1 = selected_features[i]
        feature_2 = selected_features[j]

        corr = correlation_matrix.loc[
            feature_1, feature_2
        ]

        samples = sample_counts.loc[
            feature_1, feature_2
        ]

        if pd.notna(corr) and abs(corr) >= 0.85:

            correlation_pairs.append({
                "Feature 1": feature_1,
                "Feature 2": feature_2,
                "Correlation": round(corr, 4),
                "Sample Count": int(samples),
                "Review Required": "YES"
            })

correlation_pairs_df = pd.DataFrame(
    correlation_pairs,
    columns=[
        "Feature 1",
        "Feature 2",
        "Correlation",
        "Sample Count",
        "Review Required"
    ]
)

# 10. Save Results

ranking_df.to_csv(
    os.path.join(
        output_folder,
        "feature_ranking.csv"
    ),
    index=False
)

selected_df.to_csv(
    os.path.join(
        output_folder,
        "selected_candidate_features.csv"
    ),
    index=False
)

correlation_pairs_df.to_csv(
    os.path.join(
        output_folder,
        "high_correlation_pairs.csv"
    ),
    index=False
)

sample_counts.to_csv(
    os.path.join(
        output_folder,
        "step11_sample_counts.csv"
    )
)

# 11. Final Summary

print("\n======================================")
print("       STEP 11 FINAL SUMMARY")
print("======================================")

print("Original Records:", total_records)

print("Total Numerical Features:", len(numeric_df.columns))

print("Selected Candidate Features:", len(selected_features))

print("Highly Correlated Pairs:", len(correlation_pairs_df))

print("\nSELECTED CANDIDATE FEATURES:")

for i, feature in enumerate(selected_features, 1):
    print(f"{i}. {feature}")

print("\nAll Reports Saved Successfully!")

print("\nSTEP 11 COMPLETED SUCCESSFULLY!")