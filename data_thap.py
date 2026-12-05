import argparse
from pathlib import Path

import pandas as pd
import numpy as np

TE_SCALES = ("log10", "log2", "ln", "raw")


def te_to_log10(values, input_scale):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("TE labels must be finite.")
    if input_scale == "raw":
        if (values < 0).any():
            raise ValueError("Raw TE must be nonnegative. Specify the input log scale for processed TE.")
        return np.log10(values + 1e-6)
    return values / {"log10": 1.0, "log2": np.log2(10), "ln": np.log(10)}[input_scale]


def create_deep_learning_dataset(base_dir):
    control_file = base_dir / "result.xlsx"
    stress_file = base_dir / "result_thap_seq.xlsx"
    output_file = base_dir / "final_dataset_for_dl.csv"

    print(f"Reading source data from {base_dir}")
    
    df_control = pd.read_excel(control_file)
    df_stress = pd.read_excel(stress_file)

    print(f"DMSO control records: {len(df_control)}")
    print(f"THAP stress records: {len(df_stress)}")

    stress_subset = df_stress[['Gene_ID', 'TE_mean_THAP']]
    
    merged_df = pd.merge(df_control, stress_subset, on='Gene_ID', how='inner')
    
    print(f"Matched records: {len(merged_df)}")

    cols_to_check = ['TE_DMSO_mean', 'TE_mean_THAP', 'mRNA', '5_UTR', 'CDS', '3_UTR']
    merged_df.dropna(subset=cols_to_check, inplace=True)

    control_te = pd.to_numeric(merged_df["TE_DMSO_mean"], errors="raise")
    valid_control = np.isfinite(control_te) & control_te.ge(0)
    merged_df["log10_TE_DMSO"] = np.nan
    merged_df.loc[valid_control, "log10_TE_DMSO"] = te_to_log10(control_te[valid_control], "raw")
    merged_df["log10_TE_THAP"] = te_to_log10(merged_df["TE_mean_THAP"], "raw")

    length_cols = ['transcript_length', '5_UTR_length', 'CDS_length', '3_UTR_length']
    for col in length_cols:
        if col in merged_df.columns:
            merged_df[f'log_{col}'] = np.log1p(merged_df[col])

    merged_df.to_csv(output_file, index=False)
    print(f"Saved processed data to {output_file}")
    
    print("\nLog10 TE summary:")
    print(merged_df[["log10_TE_DMSO", "log10_TE_THAP"]].describe())
    
    return merged_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the ER stress evaluation dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    create_deep_learning_dataset(parser.parse_args().data_dir)
