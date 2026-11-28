import argparse
import joblib
import numpy as np
import pandas as pd


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    tenure_col = next((c for c in ["tenure", "Tenure", "YearsAtCompany"] if c in out.columns), None)
    monthly_col = next((c for c in ["MonthlyCharges", "MonthlyIncome"] if c in out.columns), None)
    total_col = next((c for c in ["TotalCharges", "TotalWorkingYears"] if c in out.columns), None)

    if tenure_col is not None:
        out["tenure_group"] = pd.cut(
            out[tenure_col].fillna(0),
            bins=[-1, 12, 24, 48, 200],
            labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"],
        ).astype(str)

    if monthly_col is not None and total_col is not None:
        denom = out[tenure_col].replace(0, np.nan) if tenure_col is not None else 1
        out["spend_per_month"] = (out[total_col] / denom).fillna(out[monthly_col])
        out["charge_ratio"] = out[monthly_col] / (out["spend_per_month"].abs() + 1.0)
    elif monthly_col is not None:
        out["spend_per_month"] = out[monthly_col]
        out["charge_ratio"] = out[monthly_col] / 100.0

    service_candidates = [
        c for c in [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        if c in out.columns
    ]
    if service_candidates:
        out["service_count"] = (
            (out[service_candidates] != "No") & (out[service_candidates].notna())
        ).sum(axis=1)
    else:
        num_c = out.select_dtypes(include=[np.number]).columns
        out["service_count"] = (out[num_c] > out[num_c].median()).sum(axis=1) if len(num_c) > 0 else 0

    if "SupportCalls" in out.columns and tenure_col is not None:
        out["calls_per_tenure"] = out["SupportCalls"] / (out[tenure_col].clip(lower=1))
    else:
        out["high_value_flag"] = (
            (out["spend_per_month"] > out["spend_per_month"].median())
            if "spend_per_month" in out.columns
            else 0
        ).astype(int)

    return out


def main():
    parser = argparse.ArgumentParser(description="Predict churn probabilities for new customers CSV.")
    parser.add_argument("--input", default="new_customers.csv", help="Path to input CSV file")
    parser.add_argument("--output", default="predictions.csv", help="Path to output CSV file")
    parser.add_argument("--model", default="churn_model.joblib", help="Path to saved joblib model")
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    model = artifact["model"]
    threshold = artifact.get("threshold", 0.5)

    raw_df = pd.read_csv(args.input)
    X_new_fe = add_features(raw_df)

    probs = model.predict_proba(X_new_fe)[:, 1]
    preds = (probs >= threshold).astype(int)

    out_df = raw_df.copy()
    out_df["churn_probability"] = probs.round(4)
    out_df["predicted_churn"] = preds

    out_df.to_csv(args.output, index=False)
    print(f"Saved {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()