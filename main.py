from __future__ import annotations

import glob
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


# ============================
# Kaggle download helpers
# ============================
def setup_kaggle_creds(kaggle_json_path: str = "secrets/kaggle.json") -> None:
    """Copies kaggle.json to ~/.kaggle/kaggle.json with correct permissions."""
    src = Path(kaggle_json_path)
    if not src.exists():
        raise FileNotFoundError(
            f"Не знайдено {kaggle_json_path}. Покладіть kaggle.json у папку secrets/."
        )

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    dst = kaggle_dir / "kaggle.json"
    dst.write_bytes(src.read_bytes())

    try:
        os.chmod(dst, 0o600)
    except Exception:
        pass


def download_kaggle_dataset(dataset_slug: str, out_dir: str = "data") -> None:
    """
    Downloads and unzips kaggle dataset to out_dir using Kaggle API.
    dataset_slug example: "ahmadilmanashraf/project-management-dataset-example"
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", out_dir, "--unzip"]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def ensure_csv(
    csv_path: str = "data/data.csv",
    dataset_slug: str = "ahmadilmanashraf/project-management-dataset-example",
    kaggle_json_path: str = "secrets/kaggle.json",
    prefer_csv_name: Optional[str] = None,
) -> str:
    """
    Ensures csv exists. If missing, downloads dataset from Kaggle.
    Returns resolved csv path.
    """
    csv_file = Path(csv_path)
    if csv_file.exists():
        return str(csv_file)

    print(f"CSV не знайдено: {csv_path} → качаю датасет з Kaggle...")
    setup_kaggle_creds(kaggle_json_path)
    download_kaggle_dataset(dataset_slug, out_dir=str(csv_file.parent))

    csv_files = glob.glob(str(csv_file.parent / "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Після завантаження не знайдено жодного CSV у {csv_file.parent}.")

    if prefer_csv_name:
        candidate = csv_file.parent / prefer_csv_name
        if candidate.exists():
            print("Знайшов потрібний CSV:", candidate)
            return str(candidate)

    chosen = Path(csv_files[0])
    target = csv_file.parent / "data.csv"
    if not target.exists():
        target.write_bytes(chosen.read_bytes())
        print(f"CSV збережено як: {target} (взято з {chosen.name})")

    return str(target)


# ============================
# Config
# ============================
@dataclass
class Config:
    csv_path: str = "data/data.csv"

    # If your dataset uses non-standard names, put exact column names here:
    due_col: Optional[str] = None
    planned_end_col: Optional[str] = None
    actual_end_col: Optional[str] = None
    end_col: Optional[str] = None

    # --- Fallback: status-based delay target
    status_col: Optional[str] = "Project Status"
    delayed_status_values: Tuple[str, ...] = ("Behind",)

    # columns that must NOT be used as features (target leakage)
    leakage_cols: Tuple[str, ...] = ("Project Status",)

    # Demo
    high_risk_threshold: float = 0.6

    # Split / model params
    test_size: float = 0.2
    random_state: int = 42
    max_depth: int = 5
    min_samples_leaf: int = 5


# ============================
# Utility functions
# ============================
def pick_col(cols: List[str], keywords: List[str]) -> Optional[str]:
    cols_lower = [(c, c.lower()) for c in cols]
    for kw in keywords:
        kw = kw.lower()
        for c, cl in cols_lower:
            if kw in cl:
                return c
    return None


def detect_date_columns(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if any(k in c.lower() for k in ["date", "start", "end", "due", "deadline", "resolved", "created"])
    ]


def parse_dates_inplace(df: pd.DataFrame, date_cols: List[str]) -> None:
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=True)


def build_target_delayed(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, str]:
    """
    Build delayed target:
      - if due + end exists => end > due
      - elif planned_end + actual_end exists => actual_end > planned_end
      - else fallback: Project Status in ("Behind",)
    """
    cols = list(df.columns)

    due_col = cfg.due_col or pick_col(cols, ["due", "deadline"])
    planned_end = cfg.planned_end_col or pick_col(cols, ["planned end", "plan end", "target end"])
    actual_end = cfg.actual_end_col or pick_col(cols, ["actual end", "real end"])
    end_col = cfg.end_col or pick_col(cols, ["end"])

    # Parse date-like columns
    date_cols = detect_date_columns(df)
    parse_dates_inplace(df, date_cols)

    # Rule 1: end > due
    if (
        due_col and end_col
        and due_col in df.columns and end_col in df.columns
        and pd.api.types.is_datetime64_any_dtype(df[due_col])
        and pd.api.types.is_datetime64_any_dtype(df[end_col])
    ):
        out = df.copy()
        out["delayed"] = (out[end_col] > out[due_col]).astype("Int64")
        return out, f"Target delayed: ({end_col} > {due_col})"

    # Rule 2: actual_end > planned_end
    if (
        planned_end and actual_end
        and planned_end in df.columns and actual_end in df.columns
        and pd.api.types.is_datetime64_any_dtype(df[planned_end])
        and pd.api.types.is_datetime64_any_dtype(df[actual_end])
    ):
        out = df.copy()
        out["delayed"] = (out[actual_end] > out[planned_end]).astype("Int64")
        return out, f"Target delayed: ({actual_end} > {planned_end})"

    # Fallback: status-based
    if cfg.status_col and cfg.status_col in df.columns:
        out = df.copy()
        out["delayed"] = out[cfg.status_col].isin(cfg.delayed_status_values).astype("Int64")
        return out, f"Target delayed: ({cfg.status_col} in {list(cfg.delayed_status_values)})"

    raise ValueError(
        "Не вдалося автоматично побудувати target 'delayed'.\n"
        "Потрібні колонки типу Due/Deadline + End (факт) або Planned End + Actual End.\n"
        "Або вкажіть status_col для fallback-варіанту.\n"
        f"Доступні колонки: {cols}"
    )


def train_model(df: pd.DataFrame, cfg: Config) -> Tuple[Pipeline, dict, List[str]]:
    """
    Train Decision Tree classifier with preprocessing.
    Returns pipeline, report dict, and feature_cols used by model.
    """
    df2 = df.dropna(subset=["delayed"]).copy()
    df2["delayed"] = df2["delayed"].astype(int)

    X = df2.drop(columns=["delayed"])
    y = df2["delayed"]

    # Remove leakage columns
    leakage = [c for c in cfg.leakage_cols if c in X.columns]
    if leakage:
        X = X.drop(columns=leakage)

    # Feature engineering: duration_days from Start/End if present
    for c in ["Start Date", "End Date"]:
        if c in X.columns:
            X[c] = pd.to_datetime(X[c], errors="coerce", dayfirst=True)

    if "Start Date" in X.columns and "End Date" in X.columns:
        X["duration_days"] = (X["End Date"] - X["Start Date"]).dt.days
        X = X.drop(columns=["Start Date", "End Date"])

    # Save the exact feature columns for demo (to avoid mismatch)
    feature_cols = X.columns.tolist()

    # Separate by dtype
    num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    model = DecisionTreeClassifier(
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.random_state,
        class_weight="balanced",
    )

    clf = Pipeline(steps=[
        ("prep", preprocess),
        ("model", model),
    ])

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=stratify,
    )

    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    proba = None
    if hasattr(clf.named_steps["model"], "predict_proba") and y_test.nunique() > 1:
        proba = clf.predict_proba(X_test)[:, 1]

    report = {
        "rows_total": int(df2.shape[0]),
        "features_total": int(X.shape[1]),
        "target_positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y_test, pred)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True),
    }

    if proba is not None:
        report["roc_auc"] = float(roc_auc_score(y_test, proba))

    # Feature importances (best-effort)
    try:
        ohe = clf.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names = num_cols + cat_feature_names
        importances = clf.named_steps["model"].feature_importances_

        top_idx = np.argsort(importances)[::-1][:15]
        top_features = [(feature_names[i], float(importances[i])) for i in top_idx if importances[i] > 0]
        report["top_features"] = top_features
    except Exception:
        report["top_features"] = []

    return clf, report, feature_cols


def print_report(report: dict, target_explanation: str) -> None:
    print("\n=== LAB 2: Оцінка ризику затримки дедлайнів (класифікація) ===")
    print("Target:", target_explanation)
    print(f"Rows used: {report['rows_total']}")
    print(f"Features used: {report['features_total']}")
    print(f"Positive rate (delayed=1): {report['target_positive_rate']:.3f}")
    print(f"Accuracy: {report['accuracy']:.3f}")

    if "roc_auc" in report:
        print(f"ROC-AUC: {report['roc_auc']:.3f}")

    print("\nConfusion matrix [ [TN, FP], [FN, TP] ]:")
    print(np.array(report["confusion_matrix"]))

    print("\nTop factors (feature importances):")
    if report.get("top_features"):
        for name, val in report["top_features"]:
            print(f" - {name}: {val:.4f}")
    else:
        print(" (не вдалося витягнути назви ознак після one-hot, але модель навчилась)")

    print("\nClassification report (short):")
    cr = report["classification_report"]
    if "1" in cr:
        print(
            f" delayed=1 -> precision={cr['1']['precision']:.3f}, "
            f"recall={cr['1']['recall']:.3f}, f1={cr['1']['f1-score']:.3f}"
        )
    print("============================================\n")


def interactive_demo(clf: Pipeline, df: pd.DataFrame, cfg: Config, feature_cols: List[str]) -> None:
    print("=== Демо-інтерфейс: введіть характеристики задачі/проєкту ===")
    print("Автополя: Project Type, Priority, Hours Spent, Budget, Actual Cost, Progress (+ duration_days якщо є)")
    print("Порожній ввід (Enter) = взяти перше з прикладів або пропустити (для чисел).\n")

    # Autopick fields that usually matter
    base_fields = ["Project Type", "Priority", "Hours Spent", "Budget", "Actual Cost", "Progress"]
    if "duration_days" in feature_cols:
        base_fields.append("duration_days")

    # Keep only those that exist in the model feature space
    chosen_cols = [c for c in base_fields if c in feature_cols]

    # If some fields were renamed/missing, fall back to first 6 features
    if len(chosen_cols) < 4:
        chosen_cols = feature_cols[:6]
        print("⚠️ Не знайшов стандартні автополя у feature space. Використовую перші поля моделі:\n", chosen_cols)

    sample = {}

    for c in chosen_cols:
        # Categorical
        if c in df.columns and df[c].dtype == "object":
            top_vals = df[c].dropna().astype(str).value_counts().head(8).index.tolist()
            print(f"{c} (категоріальне). Приклади: {top_vals}")
            val = input(f"Введіть значення для '{c}': ").strip()
            sample[c] = val if val else (top_vals[0] if top_vals else "")
            print()
            continue

        # Numeric / engineered
        print(f"{c} (числове).")
        val = input(f"Введіть число для '{c}' (Enter = пропустити): ").strip()
        if val == "":
            sample[c] = np.nan
        else:
            try:
                sample[c] = float(val)
            except Exception:
                sample[c] = np.nan
        print()

    # Build input row exactly with model features
    x = pd.DataFrame([{**{col: np.nan for col in feature_cols}, **sample}])

    proba = clf.predict_proba(x)[0, 1]
    label = "ВИСОКИЙ ризик затримки" if proba >= cfg.high_risk_threshold else "низький/середній ризик"

    print("\n--- Прогноз ---")
    print(f"Ймовірність затримки: {proba:.3f}")
    print(f"Поріг високого ризику: {cfg.high_risk_threshold:.2f}")
    print(f"Клас: {label}")
    print("----------------\n")


def main():
    cfg = Config()

    # Auto-download dataset if needed
    cfg.csv_path = ensure_csv(
        csv_path=cfg.csv_path,
        dataset_slug="ahmadilmanashraf/project-management-dataset-example",
        kaggle_json_path="secrets/kaggle.json",
        prefer_csv_name=None,
    )

    df = pd.read_csv(cfg.csv_path)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    df, target_explanation = build_target_delayed(df, cfg)

    clf, report, feature_cols = train_model(df, cfg)
    print_report(report, target_explanation)

    Path("out").mkdir(exist_ok=True)
    Path("out/report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved: out/report.json")

    go_demo = input("Запустити демо-інтерфейс? (так/ні): ").strip().lower()
    if go_demo in ("так", "y", "yes", "т", "1"):
        interactive_demo(clf, df, cfg, feature_cols)


if __name__ == "__main__":
    main()
