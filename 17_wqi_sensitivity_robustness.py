"""
STEP 17 - WQI SENSITIVITY & ROBUSTNESS ANALYSIS

Inputs (created by Step 16):
  wqi_validation_results/corrected_core_wqi_comparison.csv
  wqi_validation_results/corrected_core_wqi_quality_ratings.csv
  wqi_validation_results/corrected_core_wqi_weights.csv

Analyses:
  1. Reconstructs and checks the Step 16 baseline WQI.
  2. Calculates average weighted contribution by parameter.
  3. Performs leave-one-parameter-out sensitivity analysis.
  4. Compares alternative weighting scenarios:
       - Equal weights
       - Square-root transformed Step 16 weights
       - Step 16 weights with turbidity excluded (renormalized)
  5. Measures category stability across scenarios.
  6. Creates CSV reports, plots, and an engineering report.

No values are imputed. This script does not overwrite earlier outputs.
Alternative scenarios are sensitivity experiments, not replacements for
the selected Step 16 methodology or official BIS classifications.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "wqi_validation_results"
OUTPUT_DIR = BASE_DIR / "wqi_sensitivity_results"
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
            f"Required input not found: {path}\n"
            "Run Step 16 first and keep this script in the WATER PRED folder."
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


def normalize_weights(values):
    values = pd.Series(values, dtype=float)
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Weight total must be positive and finite.")
    return values / total


def weighted_wqi(qi_frame, weights):
    """Compute row-wise weighted arithmetic WQI using available Qi values."""
    weights = pd.Series(weights, dtype=float).reindex(qi_frame.columns)
    weighted = qi_frame.mul(weights, axis=1)
    numerator = weighted.sum(axis=1, min_count=1)
    denominator = qi_frame.notna().mul(weights, axis=1).sum(axis=1)
    return numerator / denominator.replace(0, np.nan)


def main():
    print("=" * 72)
    print("STEP 17 - WQI SENSITIVITY & ROBUSTNESS ANALYSIS")
    print("=" * 72)

    result = read_csv(RESULT_FILE)
    ratings = read_csv(RATING_FILE)
    weight_table = read_csv(WEIGHT_FILE)

    required_result_cols = {"Source_Row_Index", "Corrected_Core_WQI"}
    if not required_result_cols.issubset(result.columns):
        raise ValueError(
            f"{RESULT_FILE.name} must contain {sorted(required_result_cols)}"
        )

    if "Source_Row_Index" not in ratings.columns:
        raise ValueError(f"{RATING_FILE.name} must contain Source_Row_Index")

    if not {"Parameter", "Normalized_Weight"}.issubset(weight_table.columns):
        raise ValueError(
            f"{WEIGHT_FILE.name} must contain Parameter and Normalized_Weight"
        )

    qi_columns = [f"{p}_Qi" for p in PARAMETERS]
    missing_qi = [c for c in qi_columns if c not in ratings.columns]
    if missing_qi:
        raise ValueError(f"Missing Qi columns in Step 16 ratings file: {missing_qi}")

    result["Source_Row_Index"] = pd.to_numeric(
        result["Source_Row_Index"], errors="coerce"
    )
    ratings["Source_Row_Index"] = pd.to_numeric(
        ratings["Source_Row_Index"], errors="coerce"
    )

    merged = result.merge(
        ratings[["Source_Row_Index"] + qi_columns],
        on="Source_Row_Index",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError("No matching Source_Row_Index values between Step 16 files.")

    qi = merged[qi_columns].copy()
    qi.columns = PARAMETERS
    for parameter in PARAMETERS:
        qi[parameter] = pd.to_numeric(qi[parameter], errors="coerce")

    raw_weights = weight_table.set_index("Parameter")["Normalized_Weight"]
    raw_weights = pd.to_numeric(raw_weights, errors="coerce").reindex(PARAMETERS)
    if raw_weights.isna().any():
        raise ValueError(
            "One or more Step 16 weights are missing for: "
            + ", ".join(raw_weights[raw_weights.isna()].index)
        )
    base_weights = normalize_weights(raw_weights)

    # Reconstruct the baseline from Qi and weights, then compare to Step 16.
    baseline_reconstructed = weighted_wqi(qi, base_weights)
    step16_wqi = pd.to_numeric(merged["Corrected_Core_WQI"], errors="coerce")
    baseline_difference = baseline_reconstructed - step16_wqi

    baseline_check = pd.DataFrame({
        "Source_Row_Index": merged["Source_Row_Index"],
        "Step16_Reported_WQI": step16_wqi,
        "Reconstructed_Baseline_WQI": baseline_reconstructed,
        "Difference_Reconstructed_Minus_Reported": baseline_difference
    })
    baseline_check.to_csv(
        OUTPUT_DIR / "step16_baseline_recalculation_check.csv",
        index=False, encoding="utf-8-sig"
    )

    # Mean weighted contribution and share, using the Step 16 weights.
    contribution = qi.mul(base_weights, axis=1)
    mean_contribution = contribution.mean()
    total_mean_contribution = mean_contribution.sum()
    contribution_rows = []
    for p in PARAMETERS:
        share = (
            mean_contribution[p] / total_mean_contribution * 100
            if total_mean_contribution != 0 else np.nan
        )
        contribution_rows.append({
            "Parameter": p,
            "Step16_Normalized_Weight_Percent": base_weights[p] * 100,
            "Mean_Qi": qi[p].mean(),
            "Mean_Weighted_Contribution": mean_contribution[p],
            "Share_of_Mean_WQI_Percent": share
        })
    contribution_summary = pd.DataFrame(contribution_rows).sort_values(
        "Share_of_Mean_WQI_Percent", ascending=False
    )
    contribution_summary.to_csv(
        OUTPUT_DIR / "parameter_contribution_sensitivity.csv",
        index=False, encoding="utf-8-sig"
    )

    # Scenario weights.
    equal_weights = normalize_weights(pd.Series(1.0, index=PARAMETERS))
    sqrt_weights = normalize_weights(np.sqrt(base_weights))
    no_turbidity_raw = base_weights.drop(labels=["Turbidity"])
    no_turbidity_weights = normalize_weights(no_turbidity_raw)

    scenario_weights = {
        "Step16_Baseline": base_weights,
        "Equal_Weights": equal_weights,
        "SquareRoot_Weights": sqrt_weights,
        "Exclude_Turbidity": no_turbidity_weights
    }

    # Leave-one-parameter-out: remove one parameter, renormalize remaining weights.
    for excluded in PARAMETERS:
        remaining = base_weights.drop(labels=[excluded])
        scenario_weights[f"Leave_Out_{excluded}"] = normalize_weights(remaining)

    scenario_records = []
    scenario_wqi = pd.DataFrame(index=merged.index)
    for scenario_name, weights in scenario_weights.items():
        usable_columns = list(weights.index)
        scenario_score = weighted_wqi(qi[usable_columns], weights)
        scenario_wqi[scenario_name] = scenario_score
        scenario_records.append({
            "Scenario": scenario_name,
            "Parameters_Included": " + ".join(usable_columns),
            "Number_Of_Parameters": len(usable_columns),
            "Mean_WQI": scenario_score.mean(),
            "Median_WQI": scenario_score.median(),
            "Minimum_WQI": scenario_score.min(),
            "Maximum_WQI": scenario_score.max(),
            "Mean_Absolute_Difference_From_Step16": (
                (scenario_score - step16_wqi).abs().mean()
            ),
            "Mean_Percent_Difference_From_Step16": (
                ((scenario_score - step16_wqi) /
                 step16_wqi.replace(0, np.nan)).mean() * 100
            )
        })

    scenario_summary = pd.DataFrame(scenario_records)
    scenario_summary.to_csv(
        OUTPUT_DIR / "wqi_scenario_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    # Per-row scenario scores and categories.
    row_output = merged[
        [c for c in [
            "Source_Row_Index", "Station", "Data_Acquisition_Time",
            "Corrected_Core_WQI", "Corrected_WQI_Category"
        ] if c in merged.columns]
    ].copy()
    for scenario_name in scenario_wqi.columns:
        row_output[f"{scenario_name}_WQI"] = scenario_wqi[scenario_name].values
        row_output[f"{scenario_name}_Category"] = (
            scenario_wqi[scenario_name].map(classify).values
        )
    row_output.to_csv(
        OUTPUT_DIR / "row_level_sensitivity_results.csv",
        index=False, encoding="utf-8-sig"
    )

    # Category stability against Step 16 baseline.
    stability_rows = []
    baseline_categories = step16_wqi.map(classify)
    for scenario_name in scenario_wqi.columns:
        categories = scenario_wqi[scenario_name].map(classify)
        stability_rows.append({
            "Scenario": scenario_name,
            "Samples": len(categories),
            "Categories_Matching_Step16": int(
                (categories == baseline_categories).sum()
            ),
            "Categories_Changed_From_Step16": int(
                (categories != baseline_categories).sum()
            ),
            "Category_Stability_Percent": (
                (categories == baseline_categories).mean() * 100
            )
        })
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(
        OUTPUT_DIR / "category_stability_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    # Save all scenario weights in a long-form table.
    weight_rows = []
    for scenario_name, weights in scenario_weights.items():
        for parameter in PARAMETERS:
            weight_rows.append({
                "Scenario": scenario_name,
                "Parameter": parameter,
                "Weight": weights.get(parameter, 0.0),
                "Weight_Percent": weights.get(parameter, 0.0) * 100
            })
    pd.DataFrame(weight_rows).to_csv(
        OUTPUT_DIR / "scenario_parameter_weights.csv",
        index=False, encoding="utf-8-sig"
    )

    # Plot mean weighted contributions.
    plot_data = contribution_summary.sort_values(
        "Share_of_Mean_WQI_Percent", ascending=True
    )
    plt.figure(figsize=(9, 5))
    plt.barh(
        plot_data["Parameter"],
        plot_data["Share_of_Mean_WQI_Percent"]
    )
    plt.xlabel("Share of mean WQI (%)")
    plt.ylabel("Parameter")
    plt.title("Mean WQI Contribution by Parameter")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "parameter_contribution_sensitivity.png", dpi=180)
    plt.close()

    # Plot scenario means.
    scenario_plot = scenario_summary.sort_values("Mean_WQI")
    plt.figure(figsize=(11, 6))
    plt.barh(scenario_plot["Scenario"], scenario_plot["Mean_WQI"])
    plt.xlabel("Mean WQI")
    plt.ylabel("Sensitivity scenario")
    plt.title("WQI Sensitivity Across Weighting Scenarios")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi_scenario_mean_comparison.png", dpi=180)
    plt.close()

    # Plot scenario category stability.
    plt.figure(figsize=(11, 6))
    plt.barh(
        stability["Scenario"],
        stability["Category_Stability_Percent"]
    )
    plt.xlabel("Category stability vs Step 16 (%)")
    plt.ylabel("Sensitivity scenario")
    plt.xlim(0, 100)
    plt.title("Indicative Category Stability Across Scenarios")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi_category_stability.png", dpi=180)
    plt.close()

    max_abs_baseline_error = baseline_difference.abs().max()
    report = [
        "STEP 17 - WQI SENSITIVITY & ROBUSTNESS ANALYSIS REPORT",
        "=" * 72,
        f"Step 16 records analysed: {len(merged)}",
        f"Parameters in Step 16 baseline: {len(PARAMETERS)}",
        "",
        "BASELINE RECONSTRUCTION CHECK:",
        f"- Maximum absolute difference from Step 16 WQI: {max_abs_baseline_error:.10f}",
        "- Small floating-point differences are expected.",
        "",
        "STEP 16 NORMALIZED WEIGHTS:"
    ]
    for p in PARAMETERS:
        report.append(f"- {p}: {base_weights[p] * 100:.4f}%")

    report.extend([
        "",
        "MEAN WEIGHTED CONTRIBUTION SHARE:"
    ])
    for _, row in contribution_summary.iterrows():
        report.append(
            f"- {row['Parameter']}: "
            f"{row['Share_of_Mean_WQI_Percent']:.2f}% of mean WQI "
            f"(mean Qi={row['Mean_Qi']:.3f})"
        )

    report.extend([
        "",
        "SCENARIO RESULTS:"
    ])
    for _, row in scenario_summary.iterrows():
        report.append(
            f"- {row['Scenario']}: mean={row['Mean_WQI']:.3f}, "
            f"median={row['Median_WQI']:.3f}, "
            f"min={row['Minimum_WQI']:.3f}, "
            f"max={row['Maximum_WQI']:.3f}"
        )

    report.extend([
        "",
        "CATEGORY STABILITY VS STEP 16:"
    ])
    for _, row in stability.iterrows():
        report.append(
            f"- {row['Scenario']}: "
            f"{row['Categories_Matching_Step16']} matching, "
            f"{row['Categories_Changed_From_Step16']} changed, "
            f"stability={row['Category_Stability_Percent']:.2f}%"
        )

    report.extend([
        "",
        "INTERPRETATION NOTES:",
        "- Leave-one-parameter-out results show how the index changes when one input is removed and remaining weights are renormalized.",
        "- Equal and square-root weighting are alternative sensitivity scenarios, not replacements for the Step 16 method.",
        "- Excluding turbidity is a diagnostic scenario only; it is not automatically a preferred WQI.",
        "- Category bands are indicative literature-style bands, not BIS categories.",
        "- WQI is a screening index and does not establish potability.",
        "- Microbiological testing is absent from the supplied dataset.",
        "- The analysis uses the same complete measured cohort; no missing values are imputed.",
        "- With only 11 complete records, findings are descriptive and should not be generalized.",
        "",
        "OUTPUT FILES:",
        "- step16_baseline_recalculation_check.csv",
        "- parameter_contribution_sensitivity.csv",
        "- wqi_scenario_summary.csv",
        "- row_level_sensitivity_results.csv",
        "- category_stability_summary.csv",
        "- scenario_parameter_weights.csv",
        "- parameter_contribution_sensitivity.png",
        "- wqi_scenario_mean_comparison.png",
        "- wqi_category_stability.png",
        "- step17_wqi_sensitivity_report.txt"
    ])

    (OUTPUT_DIR / "step17_wqi_sensitivity_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nBASELINE RECONSTRUCTION")
    print("Maximum absolute difference:", round(float(max_abs_baseline_error), 10))
    print("\nPARAMETER CONTRIBUTION SHARE")
    print(contribution_summary.to_string(index=False))
    print("\nSCENARIO SUMMARY")
    print(scenario_summary.to_string(index=False))
    print("\nCATEGORY STABILITY")
    print(stability.to_string(index=False))
    print("\nOutputs saved in:", OUTPUT_DIR)
    print("STEP 17 SENSITIVITY ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
