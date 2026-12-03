from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "wqi_validation_results"
OUTPUT_DIR = BASE_DIR / "wqi_standards_sensitivity_results"
OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILE = INPUT_DIR / "corrected_core_wqi_comparison.csv"
RATING_FILE = INPUT_DIR / "corrected_core_wqi_quality_ratings.csv"
WEIGHT_FILE = INPUT_DIR / "corrected_core_wqi_weights.csv"

PARAMETERS = [
    "TDS",
    "Turbidity",
    "Chloride",
    "Total_Alkalinity",
    "Total_Hardness",
    "Nitrate_N",
    "pH"
]

# Step 16 standards; only turbidity differs between scenarios.
BASE_STANDARDS = {
    "TDS": 500.0,
    "Turbidity": 1.0,  # replaced per scenario
    "Chloride": 250.0,
    "Total_Alkalinity": 200.0,
    "Total_Hardness": 200.0,
    "Nitrate_N": 45.0,
    "pH": 8.5
}

SCENARIOS = {
    "Turbidity_1_NTU_Acceptable": {
        "turbidity_standard": 1.0,
        "description": "1 NTU acceptable-limit scenario"
    },
    "Turbidity_5_NTU_Conditional_Permissible": {
        "turbidity_standard": 5.0,
        "description": "5 NTU conditional permissible-limit scenario"
    }
}

CATEGORY_BANDS = [
    (25.0, "EXCELLENT"),
    (50.0, "GOOD"),
    (75.0, "POOR"),
    (100.0, "VERY_POOR"),
    (float("inf"), "UNSUITABLE")
]


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required Step 16 file not found: {path}\n"
            "Run Step 16 first and keep this script in the WATER PRED root folder."
        )
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def classify(value):
    if pd.isna(value):
        return "NOT_CALCULATED"
    for upper, label in CATEGORY_BANDS:
        if value <= upper:
            return label
    return "UNCLASSIFIED"


def normalized_weights(standards):
    inverse = pd.Series(
        {p: 1.0 / float(standards[p]) for p in PARAMETERS},
        dtype=float
    )
    k = 1.0 / inverse.sum()
    weights = inverse * k
    return weights


def main():
    print("=" * 76)
    print("STEP 18 - DRINKING WATER STANDARDS SENSITIVITY ANALYSIS")
    print("=" * 76)

    result = read_csv(RESULT_FILE)
    ratings = read_csv(RATING_FILE)
    step16_weights = read_csv(WEIGHT_FILE)

    if "Source_Row_Index" not in result.columns:
        raise ValueError("Step 16 comparison file lacks Source_Row_Index.")
    if "Source_Row_Index" not in ratings.columns:
        raise ValueError("Step 16 ratings file lacks Source_Row_Index.")
    if not {"Parameter", "Normalized_Weight"}.issubset(step16_weights.columns):
        raise ValueError("Step 16 weight file lacks Parameter/Normalized_Weight.")

    qi_cols = [f"{p}_Qi" for p in PARAMETERS]
    missing = [c for c in qi_cols if c not in ratings.columns]
    if missing:
        raise ValueError(f"Missing Step 16 Qi columns: {missing}")

    result["Source_Row_Index"] = pd.to_numeric(
        result["Source_Row_Index"], errors="coerce"
    )
    ratings["Source_Row_Index"] = pd.to_numeric(
        ratings["Source_Row_Index"], errors="coerce"
    )

    merged = result.merge(
        ratings[["Source_Row_Index"] + qi_cols],
        on="Source_Row_Index",
        how="inner",
        validate="one_to_one"
    )
    if merged.empty:
        raise ValueError("No matching source rows between Step 16 output files.")

    qi_base = merged[qi_cols].copy()
    qi_base.columns = PARAMETERS
    for p in PARAMETERS:
        qi_base[p] = pd.to_numeric(qi_base[p], errors="coerce")

    measured_turbidity = pd.to_numeric(
        merged["Turbidity_Measured"], errors="coerce"
    )
    if measured_turbidity.isna().any():
        raise ValueError("Turbidity measured values are missing in the Step 16 cohort.")

    scenario_wqi = pd.DataFrame(index=merged.index)
    scenario_categories = pd.DataFrame(index=merged.index)
    scenario_weight_rows = []
    scenario_contribution_rows = []
    scenario_summary_rows = []
    scenario_parameter_contribution = []

    for scenario_name, scenario_info in SCENARIOS.items():
        standards = BASE_STANDARDS.copy()
        standards["Turbidity"] = scenario_info["turbidity_standard"]
        weights = normalized_weights(standards)

        qi = qi_base.copy()
        # Recalculate turbidity quality rating using the scenario-specific Si.
        qi["Turbidity"] = (
            measured_turbidity / scenario_info["turbidity_standard"] * 100.0
        )

        weighted_contributions = qi.mul(weights, axis=1)
        denominator = qi.notna().mul(weights, axis=1).sum(axis=1)
        wqi = weighted_contributions.sum(axis=1, min_count=1) / denominator.replace(0, np.nan)
        categories = wqi.map(classify)

        scenario_wqi[scenario_name] = wqi
        scenario_categories[scenario_name] = categories

        for p in PARAMETERS:
            scenario_weight_rows.append({
                "Scenario": scenario_name,
                "Scenario_Description": scenario_info["description"],
                "Parameter": p,
                "Standard_Si": standards[p],
                "Normalized_Weight": weights[p],
                "Normalized_Weight_Percent": weights[p] * 100.0
            })
            mean_contribution = weighted_contributions[p].mean()
            scenario_contribution_rows.append({
                "Scenario": scenario_name,
                "Parameter": p,
                "Mean_Qi": qi[p].mean(),
                "Mean_Weighted_Contribution": mean_contribution
            })
            scenario_parameter_contribution.append({
                "Scenario": scenario_name,
                "Parameter": p,
                "Mean_Weighted_Contribution": mean_contribution,
                "Share_of_Mean_WQI_Percent": (
                    mean_contribution / wqi.mean() * 100.0
                    if pd.notna(wqi.mean()) and wqi.mean() != 0 else np.nan
                )
            })

        scenario_summary_rows.append({
            "Scenario": scenario_name,
            "Turbidity_Standard_NTU": scenario_info["turbidity_standard"],
            "Samples": int(wqi.notna().sum()),
            "Mean_WQI": wqi.mean(),
            "Median_WQI": wqi.median(),
            "Minimum_WQI": wqi.min(),
            "Maximum_WQI": wqi.max(),
            "Turbidity_Normalized_Weight_Percent": weights["Turbidity"] * 100.0,
            "Turbidity_Share_of_Mean_WQI_Percent": (
                weighted_contributions["Turbidity"].mean() / wqi.mean() * 100.0
                if pd.notna(wqi.mean()) and wqi.mean() != 0 else np.nan
            )
        })

    # Per-sample comparison, with Step 16 baseline included.
    row_output = merged[
        [c for c in [
            "Source_Row_Index", "Station", "Data_Acquisition_Time",
            "Turbidity_Measured", "Corrected_Core_WQI",
            "Corrected_WQI_Category"
        ] if c in merged.columns]
    ].copy()

    for scenario_name in SCENARIOS:
        row_output[f"{scenario_name}_WQI"] = scenario_wqi[scenario_name].values
        row_output[f"{scenario_name}_Category"] = scenario_categories[scenario_name].values

    scenario_names = list(SCENARIOS.keys())
    row_output["WQI_Difference_5NTU_Minus_1NTU"] = (
        scenario_wqi[scenario_names[1]].values -
        scenario_wqi[scenario_names[0]].values
    )
    row_output["Category_Changed_1NTU_vs_5NTU"] = (
        scenario_categories[scenario_names[0]].values !=
        scenario_categories[scenario_names[1]].values
    )
    row_output.to_csv(
        OUTPUT_DIR / "turbidity_standard_row_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    weights_df = pd.DataFrame(scenario_weight_rows)
    weights_df.to_csv(
        OUTPUT_DIR / "scenario_parameter_weights.csv",
        index=False, encoding="utf-8-sig"
    )

    contributions_df = pd.DataFrame(scenario_parameter_contribution)
    contributions_df.to_csv(
        OUTPUT_DIR / "scenario_parameter_contributions.csv",
        index=False, encoding="utf-8-sig"
    )

    summary_df = pd.DataFrame(scenario_summary_rows)
    summary_df.to_csv(
        OUTPUT_DIR / "turbidity_standard_scenario_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    category_rows = []
    for scenario_name in SCENARIOS:
        counts = scenario_categories[scenario_name].value_counts()
        for category in ["EXCELLENT", "GOOD", "POOR", "VERY_POOR", "UNSUITABLE"]:
            category_rows.append({
                "Scenario": scenario_name,
                "WQI_Category": category,
                "Sample_Count": int(counts.get(category, 0)),
                "Percentage": float(counts.get(category, 0) / len(merged) * 100.0)
            })
    category_df = pd.DataFrame(category_rows)
    category_df.to_csv(
        OUTPUT_DIR / "scenario_category_distribution.csv",
        index=False, encoding="utf-8-sig"
    )

    # Category stability between the two turbidity standard scenarios.
    category_stability = pd.DataFrame([{
        "Comparison": "1 NTU vs 5 NTU turbidity standard",
        "Samples": len(merged),
        "Categories_Matching": int(
            (scenario_categories[scenario_names[0]] ==
             scenario_categories[scenario_names[1]]).sum()
        ),
        "Categories_Changed": int(
            (scenario_categories[scenario_names[0]] !=
             scenario_categories[scenario_names[1]]).sum()
        ),
        "Category_Stability_Percent": float(
            (scenario_categories[scenario_names[0]] ==
             scenario_categories[scenario_names[1]]).mean() * 100.0
        )
    }])
    category_stability.to_csv(
        OUTPUT_DIR / "scenario_category_stability.csv",
        index=False, encoding="utf-8-sig"
    )

    # Plot scenario WQI distributions.
    plt.figure(figsize=(8, 5))
    plt.boxplot(
        [scenario_wqi[name].dropna().values for name in scenario_names],
        tick_labels=["Turbidity 1 NTU", "Turbidity 5 NTU"]
    )
    plt.ylabel("WQI")
    plt.title("WQI Distribution Under Alternative Turbidity Standards")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turbidity_standard_wqi_boxplot.png", dpi=180)
    plt.close()

    # Plot normalized weights for each scenario.
    pivot_weights = weights_df.pivot(
        index="Parameter", columns="Scenario", values="Normalized_Weight_Percent"
    ).reindex(PARAMETERS)
    ax = pivot_weights.plot(kind="bar", figsize=(10, 6))
    ax.set_ylabel("Normalized weight (%)")
    ax.set_xlabel("Parameter")
    ax.set_title("Parameter Weights: Turbidity Standard 1 NTU vs 5 NTU")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turbidity_standard_weight_comparison.png", dpi=180)
    plt.close()

    # Plot category counts by scenario.
    category_pivot = category_df.pivot(
        index="WQI_Category", columns="Scenario", values="Sample_Count"
    ).reindex(["EXCELLENT", "GOOD", "POOR", "VERY_POOR", "UNSUITABLE"])
    ax = category_pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_ylabel("Number of samples")
    ax.set_xlabel("Indicative WQI category")
    ax.set_title("Category Distribution Under Turbidity Standard Scenarios")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "turbidity_standard_category_comparison.png", dpi=180)
    plt.close()

    # Report.
    report = [
        "STEP 18 - DRINKING WATER STANDARDS SENSITIVITY ANALYSIS REPORT",
        "=" * 76,
        f"Step 16 complete-cohort records analysed: {len(merged)}",
        f"Core parameters: {len(PARAMETERS)}",
        "",
        "SCENARIOS:",
        "- Scenario A: turbidity weighting/rating standard = 1 NTU.",
        "- Scenario B: turbidity weighting/rating standard = 5 NTU.",
        "- 1 NTU is treated as the acceptable-limit scenario.",
        "- 5 NTU is treated as a conditional permissible-limit scenario.",
        "- Verify the applicable BIS edition, amendments and regulatory context before final submission.",
        "",
        "METHOD:",
        "- For each scenario, Wi = K / Si and K = 1 / sum(1 / Si).",
        "- Turbidity Qi is recalculated as (measured turbidity / scenario Si) * 100.",
        "- Qi for the other six parameters is retained from the validated Step 16 calculation.",
        "- WQI = sum(Wi * Qi) / sum(Wi).",
        "- Same 11 complete records are used in both scenarios; no imputation.",
        "",
        "SCENARIO SUMMARY:"
    ]
    for _, row in summary_df.iterrows():
        report.extend([
            f"- {row['Scenario']}:",
            f"  Mean WQI = {row['Mean_WQI']:.3f}",
            f"  Median WQI = {row['Median_WQI']:.3f}",
            f"  Minimum WQI = {row['Minimum_WQI']:.3f}",
            f"  Maximum WQI = {row['Maximum_WQI']:.3f}",
            f"  Turbidity normalized weight = {row['Turbidity_Normalized_Weight_Percent']:.4f}%",
            f"  Turbidity share of mean WQI = {row['Turbidity_Share_of_Mean_WQI_Percent']:.2f}%"
        ])

    report.extend([
        "",
        "NORMALIZED PARAMETER WEIGHTS BY SCENARIO:"
    ])
    for scenario_name in SCENARIOS:
        report.append(f"- {scenario_name}:")
        subset = weights_df[weights_df["Scenario"] == scenario_name]
        for _, row in subset.iterrows():
            report.append(
                f"  {row['Parameter']}: {row['Normalized_Weight_Percent']:.4f}% "
                f"(Si={row['Standard_Si']})"
            )

    report.extend([
        "",
        "CATEGORY DISTRIBUTION:"
    ])
    for _, row in category_df.iterrows():
        report.append(
            f"- {row['Scenario']} | {row['WQI_Category']}: "
            f"{row['Sample_Count']} ({row['Percentage']:.2f}%)"
        )

    stability_row = category_stability.iloc[0]
    report.extend([
        "",
        "CATEGORY STABILITY BETWEEN SCENARIOS:",
        f"- Matching categories: {stability_row['Categories_Matching']}",
        f"- Changed categories: {stability_row['Categories_Changed']}",
        f"- Stability: {stability_row['Category_Stability_Percent']:.2f}%",
        "",
        "LIMITATIONS:",
        "- This is a sensitivity experiment, not a change to the selected Step 16 baseline.",
        "- The 5 NTU scenario represents a conditional permissible limit and must not be presented as the routine acceptable target.",
        "- The selected WQI category bands are indicative literature-style bands, not BIS categories.",
        "- WQI is a screening index and does not prove potability.",
        "- Microbiological testing is absent.",
        "- Only 11 complete records are available; results are descriptive and have limited generalizability.",
        "- The chosen standard affects both the parameter weight and its quality rating in this scenario comparison.",
        "",
        "OUTPUT FILES:",
        "- turbidity_standard_row_comparison.csv",
        "- scenario_parameter_weights.csv",
        "- scenario_parameter_contributions.csv",
        "- turbidity_standard_scenario_summary.csv",
        "- scenario_category_distribution.csv",
        "- scenario_category_stability.csv",
        "- turbidity_standard_wqi_boxplot.png",
        "- turbidity_standard_weight_comparison.png",
        "- turbidity_standard_category_comparison.png",
        "- step18_standards_sensitivity_report.txt"
    ])

    (OUTPUT_DIR / "step18_standards_sensitivity_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nSCENARIO SUMMARY")
    print(summary_df.to_string(index=False))
    print("\nCATEGORY DISTRIBUTION")
    print(category_df.to_string(index=False))
    print("\nCATEGORY STABILITY")
    print(category_stability.to_string(index=False))
    print("\nOUTPUTS SAVED IN:", OUTPUT_DIR)
    print("STEP 18 STANDARDS SENSITIVITY ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
