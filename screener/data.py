"""Create a synthetic transaction dataset and load it into SQLite."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "fraud_transactions.csv"

CATEGORIES = ["grocery", "fuel", "dining", "travel", "electronics", "online"]


def generate(n: int = 50_000, customers: int = 1_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    typical = rng.lognormal(mean=6.5, sigma=0.6, size=customers)  # INR per customer
    cid = rng.integers(0, customers, n)
    start = pd.Timestamp("2026-01-01")
    day = rng.integers(0, 180, n)
    hour = np.clip(rng.normal(14, 4.5, n), 0, 23).astype(int)

    df = pd.DataFrame({
        "customer_id": cid,
        "amount": typical[cid] * rng.lognormal(0, 0.5, n),
        "category": rng.choice(CATEGORIES, n, p=[.3, .15, .2, .08, .07, .2]),
        "is_foreign": (rng.random(n) < 0.03).astype(int),
        "new_device": (rng.random(n) < 0.05).astype(int),
        "is_fraud": (rng.random(n) < 0.015).astype(int),
    })

    # Fraud shifts behaviour only *probabilistically*, so classes overlap.
    f = df["is_fraud"].to_numpy() == 1
    k = f.sum()
    df.loc[f, "amount"] *= rng.lognormal(1.0, 0.8, k)
    night = f & (rng.random(n) < 0.5)
    hour[night] = rng.integers(0, 6, night.sum())
    df.loc[f, "is_foreign"] = (rng.random(k) < 0.35).astype(int)
    df.loc[f, "new_device"] = (rng.random(k) < 0.55).astype(int)
    risky = f & (rng.random(n) < 0.6)
    df.loc[risky, "category"] = rng.choice(["electronics", "online", "travel"], risky.sum())

    ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h")
    ts += pd.to_timedelta(rng.integers(0, 3600, n), unit="s")
    df["ts"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    df["amount"] = df["amount"].round(2)
    df = df.sort_values("ts").reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(1, n + 1))
    return df


def main() -> None:
    CSV_PATH.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(CSV_PATH, index=False)
    print(f"{len(df)} transactions, {df.is_fraud.mean():.2%} fraud -> {CSV_PATH}")


if __name__ == "__main__":
    main()
