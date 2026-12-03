"""
STEP 13 - DATASET ALIGNMENT AUDIT
Audits source and integrated water-quality data without merging or imputing.
Run from the WATER PRED project folder:
    python 13_dataset_alignment_audit.py
"""

from pathlib import Path
import re
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dataset_alignment_results"
OUTPUT_DIR.mkdir(exist_ok=True)
INPUT_NAME = "integrated_water_quality.csv"


def norm(value):
    value = str(value).replace("\ufeff", "").lower().strip()
    value = re.sub(r"[*_]+", " ", value)
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def find_col(columns, terms):
    normalized = {c: norm(c) for c in columns}
    for term in terms:
        t = norm(term)
        for col, name in normalized.items():
            if name == t or name.startswith(t + " "):
                return col
    for term in terms:
        t = norm(term)
        for col, name in normalized.items():
            if t and t in name:
                return col
    return None


def read_csv(path):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path, low_memory=False)


def numeric(series):
    s = series.astype("string").str.strip()
    s = s.replace({"": pd.NA, "-": pd.NA, "--": pd.NA, "NA": pd.NA,
                   "N/A": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA})
    return pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")


def get_keys(df):
    station = find_col(df.columns, ["station", "station name", "sampling station", "location"])
    date = find_col(df.columns, ["data acquisition time", "sampling date", "sample date",
                                 "date of sampling", "collection date", "date"])
    keys = pd.DataFrame(index=df.index)
    keys["Station_Key"] = (
        df[station].astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
        if station else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    if date:
        parsed = pd.to_datetime(df[date], errors="coerce", dayfirst=True)
        keys["Date_Key"] = parsed.dt.strftime("%Y-%m-%d")
    else:
        keys["Date_Key"] = pd.NA
    keys["Alignment_Key"] = keys["Station_Key"].fillna("") + " | " + keys["Date_Key"].fillna("")
    keys.loc[keys["Station_Key"].isna() | keys["Date_Key"].isna(), "Alignment_Key"] = pd.NA
    return station, date, keys


CHEMICAL_TERMS = [
    "amonia n", "ammonia n", "boron", "carbonate", "calcium", "chloride",
    "dissolved oxygen", "total dissolved solids", "fluoride", "bicarbonate",
    "potassium", "magnesium", "sodium", "nitrite", "nitrate",
    "potential of hydrogen", "sulphate", "total phosphorus", "arsenic",
    "total alkalinity", "cadmium", "chromium", "iron", "hardness calcium",
    "hardness magnesium", "total hardness", "manganese", "nickel", "lead",
    "zinc", "sodium adsorption", "copper"
]
PHYSICAL_TERMS = [
    "electric conductivity", "colour", "color", "odour", "odor",
    "turbidity", "temperature", "total solids"
]
METADATA_TERMS = [
    "slno", "agency", "state", "district", "tehsil", "block", "village",
    "river", "basin", "tributary", "latitude", "longitude", "station",
    "data acquisition time", "wqi", "weight coverage"
]


def measurement_columns(df, kind):
    terms = CHEMICAL_TERMS if kind == "chemical" else PHYSICAL_TERMS
    if kind == "integrated":
        terms = CHEMICAL_TERMS + PHYSICAL_TERMS
    out = []
    for col in df.columns:
        name = norm(col)
        if any(norm(m) in name for m in METADATA_TERMS):
            continue
        if any(norm(t) in name for t in terms):
            out.append(col)
    return out


def main():
    print("=" * 65)
    print("STEP 13: DATASET ALIGNMENT AUDIT")
    print("=" * 65)

    found = list(BASE_DIR.rglob(INPUT_NAME))
    if not found:
        raise FileNotFoundError(f"{INPUT_NAME} not found under {BASE_DIR}")
    integrated_path = found[0]
    integrated = read_csv(integrated_path)
    print("Integrated file:", integrated_path.name)
    print("Integrated shape:", integrated.shape)

    # Find likely original SWQ source files.
    csvs = [p for p in BASE_DIR.rglob("*.csv") if OUTPUT_DIR not in p.parents]
    source_files = {}
    for kind in ("chemical", "physical"):
        candidates = [p for p in csvs if "swq" in p.name.lower() and kind in p.name.lower()]
        if candidates:
            candidates.sort(key=lambda p: (
                any(x in p.name.lower() for x in ("cleaned", "updated", "imputed")),
                -p.stat().st_size
            ))
            source_files[kind] = candidates[0]

    frames = {"integrated": integrated}
    for kind, path in source_files.items():
        frames[kind] = read_csv(path)
        print(f"{kind.title()} source:", path.name, "| shape:", frames[kind].shape)
    for kind in ("chemical", "physical"):
        if kind not in frames:
            print(f"{kind.title()} source file not found by filename.")

    # Parameter availability by source.
    availability_rows = []
    for kind, frame in frames.items():
        for col in measurement_columns(frame, kind):
            vals = numeric(frame[col])
            availability_rows.append({
                "Dataset": kind,
                "Parameter_Column": str(col),
                "Available_Values": int(vals.notna().sum()),
                "Missing_Values": int(vals.isna().sum()),
                "Availability_Percent": round(vals.notna().mean() * 100, 2)
            })
    pd.DataFrame(availability_rows).to_csv(
        OUTPUT_DIR / "parameter_availability_audit.csv",
        index=False, encoding="utf-8-sig"
    )

    # Integrated station/date key audit.
    station_col, date_col, ikeys = get_keys(integrated)
    duplicate_mask = ikeys["Alignment_Key"].notna() & ikeys["Alignment_Key"].duplicated(keep=False)
    row_audit = integrated.copy()
    row_audit.insert(0, "Audit_Row_Index", integrated.index)
    row_audit["Audit_Station_Key"] = ikeys["Station_Key"]
    row_audit["Audit_Date_Key"] = ikeys["Date_Key"]
    row_audit["Audit_Alignment_Key"] = ikeys["Alignment_Key"]
    row_audit["Audit_Key_Complete"] = ikeys["Alignment_Key"].notna()
    row_audit["Audit_Duplicate_Station_Date"] = duplicate_mask
    row_audit.to_csv(
        OUTPUT_DIR / "integrated_station_date_audit.csv",
        index=False, encoding="utf-8-sig"
    )

    # Compare chemical and physical station/date keys, if both source files exist.
    comparison_notes = []
    if "chemical" in frames and "physical" in frames:
        chem = frames["chemical"]
        phys = frames["physical"]
        cs, cd, ck = get_keys(chem)
        ps, pdcol, pk = get_keys(phys)
        if cs and cd and ps and pdcol:
            cvalid = ck.dropna(subset=["Alignment_Key"])
            pvalid = pk.dropna(subset=["Alignment_Key"])
            cc = cvalid["Alignment_Key"].value_counts().rename("Chemical_Rows")
            pc = pvalid["Alignment_Key"].value_counts().rename("Physical_Rows")
            compare = pd.concat([cc, pc], axis=1).fillna(0).astype(int)
            compare["Present_In_Chemical"] = compare["Chemical_Rows"] > 0
            compare["Present_In_Physical"] = compare["Physical_Rows"] > 0
            compare["Present_In_Both"] = compare["Present_In_Chemical"] & compare["Present_In_Physical"]
            compare.reset_index(names="Alignment_Key").to_csv(
                OUTPUT_DIR / "chemical_physical_station_date_comparison.csv",
                index=False, encoding="utf-8-sig"
            )
            comparison_notes = [
                f"Chemical source rows: {len(chem)}",
                f"Physical source rows: {len(phys)}",
                f"Chemical rows with valid station/date: {len(cvalid)}",
                f"Physical rows with valid station/date: {len(pvalid)}",
                f"Unique chemical station/date keys: {cvalid['Alignment_Key'].nunique()}",
                f"Unique physical station/date keys: {pvalid['Alignment_Key'].nunique()}",
                f"Keys present in both: {int(compare['Present_In_Both'].sum())}",
                f"Chemical-only keys: {int((compare['Present_In_Chemical'] & ~compare['Present_In_Physical']).sum())}",
                f"Physical-only keys: {int((compare['Present_In_Physical'] & ~compare['Present_In_Chemical']).sum())}"
            ]
        else:
            comparison_notes = [
                "Source comparison skipped: could not identify station/date columns.",
                f"Chemical key columns: station={cs!r}, date={cd!r}",
                f"Physical key columns: station={ps!r}, date={pdcol!r}"
            ]
    else:
        comparison_notes = [
            "Raw chemical/physical comparison unavailable: one or both source CSVs were not found."
        ]

    complete_keys = int(ikeys["Alignment_Key"].notna().sum())
    duplicate_rows = int(duplicate_mask.sum())
    report = [
        "STEP 13 - DATASET ALIGNMENT AUDIT REPORT",
        "=" * 58,
        f"Integrated input: {integrated_path.name}",
        f"Integrated rows: {len(integrated)}",
        f"Integrated columns: {len(integrated.columns)}",
        f"Detected station column: {station_col or 'NOT FOUND'}",
        f"Detected date column: {date_col or 'NOT FOUND'}",
        f"Rows with complete station/date key: {complete_keys}",
        f"Rows missing station or date key: {len(integrated) - complete_keys}",
        f"Rows involved in duplicate station/date keys: {duplicate_rows}",
        "",
        "SOURCE ALIGNMENT:",
        *comparison_notes,
        "",
        "INTERPRETATION:",
        "- This audit does not merge datasets or impute missing values.",
        "- A matching station and calendar date is only a candidate match, not proof",
        "  that two measurements came from the same sample/event.",
        "- Confirm agency, sample ID, collection time and metadata before merging.",
        "- Review parameter_availability_audit.csv for column-level coverage.",
        "- Review integrated_station_date_audit.csv for each integrated record."
    ]
    (OUTPUT_DIR / "dataset_alignment_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\nINTEGRATED KEY AUDIT")
    print("Station column:", station_col)
    print("Date column:", date_col)
    print("Complete station/date keys:", complete_keys, "/", len(integrated))
    print("Rows involved in duplicate station/date keys:", duplicate_rows)
    print("\nOutputs saved in:", OUTPUT_DIR)
    print("STEP 13 AUDIT COMPLETED.")


if __name__ == "__main__":
    main()
