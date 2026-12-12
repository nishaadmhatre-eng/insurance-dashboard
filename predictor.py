"""Encoding + prediction for the calibrated XGBoost model.

Mirrors the training notebook: binary maps, frequency-bucketed channel/region,
one-hot (drop_first), Region 15 dropped, sanitized column names.
Run `python predictor.py --selftest` to verify against known predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "final_xgb_isotonic_model.joblib"

THRESHOLD = 0.12967          # Youden's J
BASE_RATE = 0.1226           # average-customer response rate
VEHICLE_AGES = ["< 1 Year", "1-2 Year", "> 2 Years"]

# Soft training ranges (used only for warnings)
RANGES = {"Age": (20, 85), "Annual_Premium": (2630, 540165)}


def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def _category(code: float, freq: pd.Series) -> object:
    """Frequent code -> the float code itself, otherwise 'Others' (never crashes)."""
    code = float(code)
    return code if bool(freq.get(code, False)) else "Others"


def encode_row(raw: dict, bundle: dict) -> pd.DataFrame:
    """Turn the 9 raw inputs into a 1-row frame with EXACTLY bundle['feature_columns']."""
    cols = bundle["feature_columns"]
    row = {
        "Gender": {"Female": 0, "Male": 1}[raw["Gender"]],
        "Age": float(raw["Age"]),
        "Driving_License": int(raw["Driving_License"]),
        "Previously_Insured": int(raw["Previously_Insured"]),
        "Vehicle_Damage": {"No": 0, "Yes": 1}[raw["Vehicle_Damage"]],
        "Annual_Premium": float(raw["Annual_Premium"]),
    }
    if raw["Vehicle_Age"] not in VEHICLE_AGES:
        raise ValueError(f"Unknown Vehicle_Age: {raw['Vehicle_Age']!r}")
    # one-hot, drop_first: '1-2 Year' is the baseline (both dummies 0)
    row["Vehicle_Age_less_than 1 Year"] = int(raw["Vehicle_Age"] == "< 1 Year")
    row["Vehicle_Age_greater_than 2 Years"] = int(raw["Vehicle_Age"] == "> 2 Years")

    ch = _category(raw["Policy_Sales_Channel"], bundle["frequency_channels"])
    rg = _category(raw["Region_Code"], bundle["frequency_region"])
    # Baselines (channel 26, region 8) and the dropped region 15 have no column -> all zeros.
    row[f"Policy_Sales_Channel_Category_{ch}"] = 1
    row[f"Region_Code_Category_{rg}"] = 1

    df = pd.DataFrame([row])
    return df.reindex(columns=cols, fill_value=0.0).astype("float64")


def predict_proba(raw: dict, bundle: dict) -> tuple[float, pd.DataFrame]:
    X = encode_row(raw, bundle)
    p = float(bundle["model"].predict_proba(X)[:, 1][0])
    return p, X


def verdict(p: float) -> str:
    return "Low" if p < 0.13 else ("Medium" if p < 0.35 else "High")


def range_warnings(raw: dict) -> list[str]:
    out = []
    for k, (lo, hi) in RANGES.items():
        v = raw.get(k)
        if v is not None and not (lo <= float(v) <= hi):
            out.append(f"{k.replace('_', ' ')} {v:,} is outside the training range ({lo:,} to {hi:,}).")
    return out


SELFTEST = [
    (dict(Gender="Male", Age=44, Driving_License=1, Region_Code=28.0, Previously_Insured=0,
          Vehicle_Age="> 2 Years", Vehicle_Damage="Yes", Annual_Premium=40454, Policy_Sales_Channel=26.0), 0.466),
    (dict(Gender="Male", Age=21, Driving_License=1, Region_Code=11.0, Previously_Insured=1,
          Vehicle_Age="< 1 Year", Vehicle_Damage="No", Annual_Premium=28619, Policy_Sales_Channel=152.0), 0.0003),
    (dict(Gender="Male", Age=76, Driving_License=1, Region_Code=3.0, Previously_Insured=0,
          Vehicle_Age="1-2 Year", Vehicle_Damage="No", Annual_Premium=33536, Policy_Sales_Channel=26.0), 0.010),
    (dict(Gender="Female", Age=35, Driving_License=1, Region_Code=8.0, Previously_Insured=0,
          Vehicle_Age="1-2 Year", Vehicle_Damage="Yes", Annual_Premium=30000, Policy_Sales_Channel=124.0), 0.432),
]


def selftest() -> bool:
    b = load_bundle()
    ok = True
    for raw, want in SELFTEST:
        p, _ = predict_proba(raw, b)
        good = abs(p - want) <= 0.005
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  got {p:.4f}  want {want:.4f}")
    # Region 15 must equal region 8
    r = dict(SELFTEST[3][0])
    p8, _ = predict_proba(r, b)
    p15, _ = predict_proba({**r, "Region_Code": 15.0}, b)
    good = abs(p8 - p15) < 1e-12
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  region 15 == region 8 ({p15:.4f} vs {p8:.4f})")
    # Unseen codes must not crash
    pu, _ = predict_proba({**r, "Region_Code": 99.0, "Policy_Sales_Channel": 999.0}, b)
    print(f"PASS  unseen codes handled ({pu:.4f})")
    print("ALL PASSED" if ok else "SELF-TEST FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
