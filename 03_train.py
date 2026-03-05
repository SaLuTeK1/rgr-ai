from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

PREPARED_PATH = DATA_DIR / "prepared.csv"
MODEL_PATH = MODEL_DIR / "digital_twin.pkl"


def main():
    if not PREPARED_PATH.exists():
        raise FileNotFoundError("prepared.csv not found. Run 02_prepare.py first.")

    df = pd.read_csv(PREPARED_PATH)
    df.columns = [c.strip() for c in df.columns]

    target = "active_users"

    feature_cols = [
        "Page Views",
        "Session Duration",
        "Bounce Rate",
        "Time on Page",
        "Previous Visits",
        "Conversion Rate",
        "Traffic Source",
        "hour",
        "is_peak",
    ]

    X = df[feature_cols]
    y = df[target]

    numeric_features = [
        "Page Views",
        "Session Duration",
        "Bounce Rate",
        "Time on Page",
        "Previous Visits",
        "Conversion Rate",
        "hour",
        "is_peak",
    ]
    categorical_features = ["Traffic Source"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop"
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("Model trained.")
    print(f"MAE: {mae:.4f}")
    print(f"R2:  {r2:.4f}")

    joblib.dump(
        {
            "pipeline": pipe,
            "feature_cols": feature_cols,
            "target": target
        },
        MODEL_PATH
    )
    print("Saved model to:", MODEL_PATH)


if __name__ == "__main__":
    main()