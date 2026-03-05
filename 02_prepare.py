from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")


def find_csv() -> Path:
    # dataset may contain one csv; we pick the first
    csvs = list(DATA_DIR.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError("No CSV found in /data. Run 01_download_kaggle.py first.")
    return csvs[0]


def add_synthetic_time_features(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Dataset doesn't include timestamps, but lab needs 'peak hours'.
    We'll create a realistic synthetic 'hour' (0..23) with more weight on evening hours.
    Then define is_peak for typical peak windows (18-22).
    """
    rng = np.random.default_rng(seed)

    hours = np.arange(24)

    # Weighted distribution: evenings higher probability
    weights = np.array([
        1, 1, 1, 1, 1, 2,  # 0-5
        3, 4, 5, 5, 4, 4,  # 6-11
        4, 4, 4, 5, 6, 7,  # 12-17
        9, 10, 10, 8, 5, 2 # 18-23
    ], dtype=float)
    weights = weights / weights.sum()

    df = df.copy()
    df["hour"] = rng.choice(hours, size=len(df), p=weights).astype(int)
    df["is_peak"] = df["hour"].between(18, 22).astype(int)
    return df


def main():
    csv_path = find_csv()
    print("Reading:", csv_path)

    df = pd.read_csv(csv_path)

    # Normalize column names (strip)
    df.columns = [c.strip() for c in df.columns]

    required_cols = [
        "Page Views",
        "Session Duration",
        "Bounce Rate",
        "Traffic Source",
        "Time on Page",
        "Previous Visits",
        "Conversion Rate",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}\nAvailable: {list(df.columns)}")

    # --- Target: "active_users" (proxy) ---
    # Logical proxy for activity:
    # more page views + more returning behavior -> higher active user activity
    df["active_users"] = df["Page Views"].astype(float) + df["Previous Visits"].astype(float)

    # Add synthetic hour + peak flag
    df = add_synthetic_time_features(df, seed=42)

    # Basic cleaning: ensure numeric
    numeric_cols = ["Page Views", "Session Duration", "Bounce Rate", "Time on Page", "Previous Visits", "Conversion Rate", "active_users"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    out_path = DATA_DIR / "prepared.csv"
    df.to_csv(out_path, index=False)
    print("Saved:", out_path)
    print(df.head(5))


if __name__ == "__main__":
    main()