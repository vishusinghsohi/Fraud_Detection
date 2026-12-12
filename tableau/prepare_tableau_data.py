"""Prepare aggregate Tableau data from the original PaySim CSV; no account IDs exported."""
import argparse
from pathlib import Path
import pandas as pd

def aggregate(csv_path, output_dir, chunksize=250000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    bands = [-float("inf"), 1000, 10000, 100000, 1000000, float("inf")]
    labels = ["01 Under 1k", "02 1k–10k", "03 10k–100k", "04 100k–1m", "05 1m+"]
    for chunk in pd.read_csv(csv_path, usecols=["step", "type", "amount", "isFraud"], chunksize=chunksize):
        if chunk.isna().any().any() or not chunk["isFraud"].isin([0,1]).all():
            raise ValueError("Missing data or invalid fraud labels")
        if (chunk["amount"] < 0).any() or (chunk["step"] < 1).any():
            raise ValueError("Unexpected amount or simulation step")
        chunk["Amount Band"] = pd.cut(chunk["amount"], bands, labels=labels, right=False)
        chunk["Fraud Amount"] = chunk["amount"] * chunk["isFraud"]
        chunk["Simulation Day"] = (chunk["step"] - 1) // 24 + 1
        parts.append(chunk.groupby(["Simulation Day","type","Amount Band"], observed=True).agg(
            Transactions=("isFraud","size"), Fraud_Transactions=("isFraud","sum"),
            Total_Amount=("amount","sum"), Fraud_Amount=("Fraud Amount","sum")).reset_index())
    if not parts:
        raise ValueError("Empty dataset")
    result = pd.concat(parts, ignore_index=True).groupby(
        ["Simulation Day","type","Amount Band"], observed=True, as_index=False
    )[["Transactions","Fraud_Transactions","Total_Amount","Fraud_Amount"]].sum()
    result = result.rename(columns={"type":"Transaction Type"})
    result.to_csv(output_dir/"transaction_aggregates.csv", index=False)
    print(f"Rows: {result['Transactions'].sum():,}; fraud: {result['Fraud_Transactions'].sum():,}")
    print(output_dir/"transaction_aggregates.csv")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--output", default="tableau/Data")
    args = parser.parse_args()
    aggregate(args.csv, args.output)
