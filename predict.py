import argparse
import pickle
import numpy as np
import pandas as pd

CAT_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]


def prepare_features(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    out = df.copy()
    exclude = set(CAT_COLS + meta.get("dropped_cols", []))
    for col in [c for c in out.columns if c not in exclude]:
        if pd.api.types.is_numeric_dtype(out[col]):
            neg_mask = out[col] < 0
            if neg_mask.any():
                out[f"{col}_missing"] = neg_mask.astype(int)
                out.loc[neg_mask, col] = np.nan

    for col in meta.get("cat_cols", []):
        if col in out.columns:
            out[col] = out[col].astype("category")

    for col in meta.get("dropped_cols", []):
        if col in out.columns:
            out = out.drop(columns=[col])

    train_cols = meta.get("feature_cols")
    if train_cols:
        out = out.reindex(columns=train_cols, fill_value=0)
        for col in meta.get("cat_cols", []):
            if col in out.columns and col in meta.get("categories", {}):
                out[col] = pd.Categorical(out[col], categories=meta["categories"][col])

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Skoring pengajuan rekening baru")
    parser.add_argument("--input", required=True, help="Path CSV data input")
    parser.add_argument("--output", default="predictions.csv", help="Path CSV output")
    parser.add_argument("--model", default="models/model.pkl", help="Path model.pkl")
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)

    raw_df = pd.read_csv(args.input)
    X_new = prepare_features(raw_df, bundle.get("metadata", {}))
    scores = bundle["model"].predict_proba(X_new)[:, 1]
    threshold = bundle["threshold_valid"]

    out_df = raw_df.copy()
    out_df["fraud_score"] = scores
    out_df["flagged"] = (scores >= threshold).astype(int)
    out_df.to_csv(args.output, index=False)
    print(f"Tersimpan ke {args.output}")


if __name__ == "__main__":
    main()
