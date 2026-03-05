from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

MODEL_PATH = Path("models/digital_twin.pkl")


def risk_score(predicted_users: float, threshold: float) -> float:
    """
    Simple risk score 0..100 based on proximity to threshold.
    """
    if predicted_users <= threshold:
        return max(0.0, (predicted_users / threshold) * 70.0)
    overflow = predicted_users - threshold
    return min(100.0, 70.0 + (overflow / threshold) * 60.0)


def get_feature_names(pipeline) -> list[str]:
    """
    Extract feature names after preprocessing (numeric + onehot).
    """
    preprocess = pipeline.named_steps["preprocess"]
    num_features = preprocess.transformers_[0][2]  # ("num", "passthrough", [...])
    ohe = preprocess.transformers_[1][1]           # OneHotEncoder
    cat_features = preprocess.transformers_[1][2]  # ["Traffic Source"]

    cat_names = list(ohe.get_feature_names_out(cat_features))
    return list(num_features) + cat_names


def plot_feature_importance(pipeline, top_n: int = 12):
    model = pipeline.named_steps["model"]
    names = get_feature_names(pipeline)
    importances = model.feature_importances_

    df_imp = pd.DataFrame({"feature": names, "importance": importances})
    df_imp = df_imp.sort_values("importance", ascending=False).head(top_n)

    plt.figure()
    plt.bar(df_imp["feature"], df_imp["importance"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Top feature importances (RandomForest)")
    plt.tight_layout()
    plt.show()


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 03_train.py first.")

    pack = joblib.load(MODEL_PATH)
    pipe = pack["pipeline"]
    feature_cols = pack["feature_cols"]

    # Set threshold (порог “критичного режиму”).
    # Тут для простоти — фіксований:
    THRESHOLD = 18.0

    scenarios = [
        {
            "Scenario": "1) Низька активність (ранок, organic)",
            "Page Views": 3, "Session Duration": 3, "Bounce Rate": 0.7, "Time on Page": 1.5,
            "Previous Visits": 0, "Conversion Rate": 0.02, "Traffic Source": "Organic",
            "hour": 9, "is_peak": 0
        },
        {
            "Scenario": "2) Середня активність (день, social)",
            "Page Views": 6, "Session Duration": 6, "Bounce Rate": 0.5, "Time on Page": 3.5,
            "Previous Visits": 2, "Conversion Rate": 0.04, "Traffic Source": "Social",
            "hour": 14, "is_peak": 0
        },
        {
            "Scenario": "3) Перед піком (17:00, organic)",
            "Page Views": 8, "Session Duration": 7, "Bounce Rate": 0.45, "Time on Page": 4.0,
            "Previous Visits": 3, "Conversion Rate": 0.05, "Traffic Source": "Organic",
            "hour": 17, "is_peak": 0
        },
        {
            "Scenario": "4) Пік (20:00, paid)",
            "Page Views": 12, "Session Duration": 8, "Bounce Rate": 0.35, "Time on Page": 5.0,
            "Previous Visits": 6, "Conversion Rate": 0.07, "Traffic Source": "Paid",
            "hour": 20, "is_peak": 1
        },
        {
            "Scenario": "5) Пік, але високий bounce (21:00, social)",
            "Page Views": 11, "Session Duration": 4, "Bounce Rate": 0.85, "Time on Page": 1.0,
            "Previous Visits": 4, "Conversion Rate": 0.01, "Traffic Source": "Social",
            "hour": 21, "is_peak": 1
        },
        {
            "Scenario": "6) Нічний спад (02:00, organic)",
            "Page Views": 2, "Session Duration": 2, "Bounce Rate": 0.6, "Time on Page": 1.2,
            "Previous Visits": 0, "Conversion Rate": 0.01, "Traffic Source": "Organic",
            "hour": 2, "is_peak": 0
        },
    ]

    df_s = pd.DataFrame(scenarios)

    # Predict
    X = df_s[feature_cols]
    preds = pipe.predict(X)

    # Add results
    df_s["Predicted active_users"] = np.round(preds, 3)
    df_s["Risk %"] = np.round([risk_score(p, THRESHOLD) for p in preds], 1)

    # Show table
    cols_out = ["Scenario", "hour", "is_peak", "Traffic Source", "Page Views", "Previous Visits", "Predicted active_users", "Risk %"]
    print(df_s[cols_out].to_string(index=False))

    # Feature importance plot
    plot_feature_importance(pipe, top_n=12)


if __name__ == "__main__":
    main()