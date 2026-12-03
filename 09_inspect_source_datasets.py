import pandas as pd

files = {
    "CHEMICAL DATASET":
    "swq_chemical_parameter_manual_cpcb_ch_2021_2025.csv",

    "PHYSICAL DATASET":
    "swq_physical_parameter_manual_cpcb_ch_2021_2025.csv"
}

for name, file in files.items():

    df = pd.read_csv(file)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nDataset Shape:", df.shape)

    print("\nALL COLUMN NAMES:")

    for i, col in enumerate(df.columns, 1):
        print(i, col)

    print("\nNUMERICAL DATA AVAILABILITY:")

    for col in df.columns:

        values = pd.to_numeric(
            df[col], errors="coerce"
        )

        if values.notna().sum() > 0:

            print(
                col,
                "| Available:",
                values.notna().sum(),
                "| Missing:",
                values.isna().sum()
            )

print("\nSOURCE DATASET INSPECTION COMPLETED!")