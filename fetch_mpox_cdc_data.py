"""Load CDC mpox surveillance data from data-table.csv (monthly new cases)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_CANDIDATES = [
    ROOT / "data" / "data-table.csv",
    ROOT / "data-table.csv",
]
PROCESSED_PATH = ROOT / "data" / "mpox_monthly_cases.csv"

# Hold-out split aligned with manuscript-style forward testing
TRAIN_END_DATE = "2024-12-01"
EXTRAP_TRAIN_END_DATE = "2024-12-01"


def load_raw_table() -> pd.DataFrame:
    raw_path = next((p for p in RAW_CANDIDATES if p.exists()), None)
    if raw_path is not None:
        df = pd.read_csv(raw_path, encoding="utf-8-sig")
    elif PROCESSED_PATH.exists():
        df = pd.read_csv(PROCESSED_PATH)
        if "date" in df.columns and "new_cases" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values("date").reset_index(drop=True)
        raise ValueError(f"{PROCESSED_PATH} missing required columns")
    else:
        raise FileNotFoundError(
            f"Expected CDC data at one of {[str(p) for p in RAW_CANDIDATES]} or {PROCESSED_PATH}"
        )
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next(c for c in df.columns if "month" in c or "date" in c)
    cases_col = "cases" if "cases" in df.columns else next(c for c in df.columns if "case" in c)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col]),
            "new_cases": pd.to_numeric(df[cases_col], errors="coerce"),
            "year": pd.to_numeric(df.get("year", pd.Series([np.nan] * len(df))), errors="coerce"),
        }
    )
    out = out.dropna(subset=["date", "new_cases"]).sort_values("date").reset_index(drop=True)
    base = out["date"].iloc[0]
    out["month_index"] = np.arange(len(out), dtype=int)
    out["month_start_day"] = (out["date"] - base).dt.days.astype(float)
    # End of month ≈ day before next month start, or +30 for last row
    next_start = out["month_start_day"].shift(-1)
    out["month_end_day"] = next_start.fillna(out["month_start_day"].iloc[-1] + 30.0)
    out["day"] = (out["month_start_day"] + out["month_end_day"]) / 2.0
    out["cumulative_cases"] = out["new_cases"].cumsum()
    out["source"] = raw_path.name if raw_path is not None else "mpox_monthly_cases.csv"
    return out


def load_mpox_data() -> pd.DataFrame:
    """Return chronologically sorted monthly CDC mpox case table."""
    df = load_raw_table()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    return df


def split_holdout(df: pd.DataFrame, train_end_date: str = TRAIN_END_DATE):
    cutoff = pd.Timestamp(train_end_date)
    train_df = df[df["date"] <= cutoff].copy()
    test_df = df[df["date"] > cutoff].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Hold-out split produced empty train or test set; check TRAIN_END_DATE.")
    return train_df, test_df


def simulation_horizon_days(df: pd.DataFrame) -> float:
    return float(df["month_end_day"].iloc[-1] + 5.0)


if __name__ == "__main__":
    df = load_mpox_data()
    train, test = split_holdout(df)
    print(f"Loaded {len(df)} monthly records (source: {df['source'].iloc[0]})")
    print(f"Range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"Train months: {len(train)} ({train['date'].min().date()} – {train['date'].max().date()})")
    print(f"Test months:  {len(test)} ({test['date'].min().date()} – {test['date'].max().date()})")
    print(df.head(3))
    print(df.tail(3))
