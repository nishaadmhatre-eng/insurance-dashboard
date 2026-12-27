"""Score a customer file with the user's model and rank it. No AI model is involved: this is plain, deterministic scoring."""
from __future__ import annotations
import numpy as np
import pandas as pd
import predictor as P
import tools as T

REQUIRED = ["Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured", "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel"]
MAX_ROWS = 200_000
GENDERS, VEH, YESNO = {"Male", "Female"}, set(P.VEHICLE_AGES), {"Yes", "No"}


def check(df: pd.DataFrame) -> list[str]:
    """Plain-English problems with the file (empty list = fine). Never echoes cell contents beyond a short list of bad values."""
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss: return ["Missing column(s): " + ", ".join(miss) + ". Required columns: " + ", ".join(REQUIRED) + "."]
    if len(df) == 0: return ["The file has no rows."]
    if len(df) > MAX_ROWS: return [f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}. Split it into smaller files."]
    probs = []
    def bad(col, ok):
        v = df[col][~df[col].isin(ok)].astype(str).unique()[:3]
        if len(v): probs.append(f"{col}: unexpected value(s) {', '.join(repr(x) for x in v)}; allowed: {', '.join(sorted(ok))}.")
    bad("Gender", GENDERS); bad("Vehicle_Age", VEH); bad("Vehicle_Damage", YESNO)
    for c in ("Age", "Driving_License", "Region_Code", "Previously_Insured", "Annual_Premium", "Policy_Sales_Channel"):
        n = pd.to_numeric(df[c], errors="coerce").isna().sum()
        if n: probs.append(f"{c}: {n:,} row(s) are empty or not a number.")
    if not probs:
        if not pd.to_numeric(df["Previously_Insured"]).isin([0, 1]).all(): probs.append("Previously_Insured must be 0 or 1.")
        if not pd.to_numeric(df["Driving_License"]).isin([0, 1]).all(): probs.append("Driving_License must be 0 or 1.")
    return probs


def score_file(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with Score (calibrated purchase probability) and Rank (1 = call first)."""
    bundle = P.load_bundle()
    d = df.copy()
    for c in ("Age", "Driving_License", "Region_Code", "Previously_Insured", "Annual_Premium", "Policy_Sales_Channel"):
        d[c] = pd.to_numeric(d[c])
    d["Score"] = bundle["model"].predict_proba(T._encode_all(d, bundle))[:, 1]
    d["Rank"] = d["Score"].rank(method="first", ascending=False).astype(int)
    return d.sort_values("Rank")


def call_list(scored: pd.DataFrame, n_calls: int) -> pd.DataFrame:
    out = scored.copy()
    out["Call"] = np.where(out["Rank"] <= n_calls, "Yes", "No")
    return out


def summary(scored: pd.DataFrame, n_calls: int) -> dict:
    top = scored.nsmallest(n_calls, "Rank")
    return {"customers": len(scored), "calls": len(top), "expected_buyers": float(top["Score"].sum()),
            "hit_rate": float(top["Score"].mean()), "average_hit_rate_everyone": float(scored["Score"].mean())}
