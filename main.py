import os
import json
import shutil
from pathlib import Path
from itertools import product

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


# =========================
# НАЛАШТУВАННЯ ШЛЯХІВ
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
SECRETS_DIR = PROJECT_ROOT / "secrets"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
KAGGLE_RUNTIME_DIR = PROJECT_ROOT / ".kaggle_runtime"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
KAGGLE_RUNTIME_DIR.mkdir(exist_ok=True)


# =========================
# ЧАСТИНА 1. KAGGLE SETUP
# =========================
def setup_kaggle_credentials():
    """
    Беремо secrets/kb.json, копіюємо у тимчасову папку
    як kaggle.json і вказуємо Kaggle API, де його шукати.
    """
    source = SECRETS_DIR / "kaggle.json"
    target = KAGGLE_RUNTIME_DIR / "kaggle.json"

    if not source.exists():
        raise FileNotFoundError(
            f"Не знайдено файл з кредами: {source}\n"
            f"Створіть папку secrets і покладіть туди kb.json"
        )

    shutil.copy(source, target)

    # Для сумісності з kaggle API
    os.environ["KAGGLE_CONFIG_DIR"] = str(KAGGLE_RUNTIME_DIR)

    # На деяких системах kaggle хоче обмежені права
    try:
        os.chmod(target, 0o600)
    except PermissionError:
        pass


def download_titanic_dataset():
    """
    Завантаження competition dataset:
    Titanic - Machine Learning from Disaster
    """
    print("\n[1/6] Налаштування Kaggle credentials...")
    setup_kaggle_credentials()

    print("[2/6] Імпорт Kaggle API...")
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    print("[3/6] Завантаження Titanic dataset у папку data/ ...")
    api.competition_download_files(
        competition="titanic",
        path=str(DATA_DIR)
    )

    zip_path = DATA_DIR / "titanic.zip"
    if zip_path.exists():
        print("[4/6] Розпакування архіву...")
        shutil.unpack_archive(str(zip_path), str(DATA_DIR))
        zip_path.unlink()
    else:
        print("Архів titanic.zip не знайдено, можливо файли вже розпаковані.")

    required_files = ["train.csv", "test.csv", "gender_submission.csv"]
    for file_name in required_files:
        file_path = DATA_DIR / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Після завантаження не знайдено {file_path}")

    print("Titanic dataset успішно завантажено.")


# =========================
# ЧАСТИНА 2. ОПЕРАЦІЯ ПІРСА
# =========================
def pierce_operation(x: int, y: int) -> int:
    """
    Операція Пірса (NOR, АБО-НЕ):
    x ↓ y = NOT(x OR y)
    """
    return int(not (x or y))


def build_pierce_truth_table() -> pd.DataFrame:
    rows = []
    for x, y in product([0, 1], repeat=2):
        result = pierce_operation(x, y)
        rows.append({
            "x": x,
            "y": y,
            "x_OR_y": int(x or y),
            "NOR_result": result
        })
    return pd.DataFrame(rows)


def build_pierce_tree_text() -> str:
    """
    Текстове дерево перебору.
    """
    lines = [
        "ДЕРЕВО ПЕРЕБОРУ ДЛЯ ОПЕРАЦІЇ ПІРСА (АБО-НЕ)",
        "",
        "root",
        "├── x = 0",
        f"│   ├── y = 0 -> f(0,0) = {pierce_operation(0, 0)}",
        f"│   └── y = 1 -> f(0,1) = {pierce_operation(0, 1)}",
        "└── x = 1",
        f"    ├── y = 0 -> f(1,0) = {pierce_operation(1, 0)}",
        f"    └── y = 1 -> f(1,1) = {pierce_operation(1, 1)}",
    ]
    return "\n".join(lines)


def save_pierce_results():
    print("\n[5/6] Побудова результатів для операції Пірса...")

    truth_table = build_pierce_truth_table()
    truth_table_path = RESULTS_DIR / "pierce_truth_table.csv"
    truth_table.to_csv(truth_table_path, index=False, encoding="utf-8-sig")

    tree_text = build_pierce_tree_text()
    tree_text_path = RESULTS_DIR / "pierce_tree.txt"
    with open(tree_text_path, "w", encoding="utf-8") as f:
        f.write(tree_text)

    # Короткий звіт
    report_path = RESULTS_DIR / "pierce_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Лабораторна №4\n")
        f.write("Частина 1. Операція Пірса (АБО-НЕ)\n\n")
        f.write("Формула:\n")
        f.write("f(x, y) = NOT(x OR y)\n\n")
        f.write("Таблиця істинності:\n")
        f.write(truth_table.to_string(index=False))
        f.write("\n\n")
        f.write(tree_text)
        f.write("\n\n")
        f.write("Висновок:\n")
        f.write("Операція Пірса набуває значення 1 лише для набору x=0, y=0.\n")

    print(f"Збережено: {truth_table_path}")
    print(f"Збережено: {tree_text_path}")
    print(f"Збережено: {report_path}")


# =========================
# ЧАСТИНА 3. TITANIC ML
# =========================
def load_titanic_data():
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Не знайдено train.csv або test.csv у папці data.\n"
            "Спочатку треба завантажити датасет."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    return train_df, test_df


def preprocess_titanic(df: pd.DataFrame, is_train: bool = True):
    """
    Мінімальна і зрозуміла обробка для лаби:
    - беремо найкорисніші ознаки;
    - Age -> median
    - Fare -> median
    - Embarked -> mode
    - Sex male/female -> 0/1
    - Embarked C/Q/S -> 0/1/2
    """
    selected_features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

    work_df = df.copy()

    # Заповнення пропусків
    if "Age" in work_df.columns:
        work_df["Age"] = work_df["Age"].fillna(work_df["Age"].median())

    if "Fare" in work_df.columns:
        work_df["Fare"] = work_df["Fare"].fillna(work_df["Fare"].median())

    if "Embarked" in work_df.columns:
        mode_embarked = work_df["Embarked"].mode()
        fill_value = mode_embarked.iloc[0] if not mode_embarked.empty else "S"
        work_df["Embarked"] = work_df["Embarked"].fillna(fill_value)

    # Кодування категоріальних ознак
    work_df["Sex"] = work_df["Sex"].map({"male": 0, "female": 1})
    work_df["Embarked"] = work_df["Embarked"].map({"C": 0, "Q": 1, "S": 2})

    X = work_df[selected_features]

    if is_train:
        y = work_df["Survived"]
        return X, y
    return X


def train_decision_tree(X_train, y_train):
    """
    Обмежуємо глибину, щоб дерево було:
    - зрозумілим,
    - не надто великим,
    - зручним для лаби.
    """
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def save_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Did not survive", "Survived"])

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Titanic Confusion Matrix")
    plt.tight_layout()

    output_path = RESULTS_DIR / "titanic_confusion_matrix.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    return output_path, cm


def save_tree_visualization(model, feature_names):
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )
    plt.title("Decision Tree - Titanic Survival")
    plt.tight_layout()

    output_path = RESULTS_DIR / "titanic_decision_tree.png"
    plt.savefig(output_path, dpi=200)
    plt.close()

    return output_path


def save_feature_importance(model, feature_names):
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    csv_path = RESULTS_DIR / "titanic_feature_importance.csv"
    importance_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Барчарт
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(importance_df["Feature"], importance_df["Importance"])
    ax.set_title("Feature Importance")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Importance")
    plt.tight_layout()

    chart_path = RESULTS_DIR / "titanic_feature_importance.png"
    plt.savefig(chart_path, dpi=200)
    plt.close()

    return csv_path, chart_path, importance_df


def save_model_report(
    model,
    X_train, X_test, y_train, y_test, y_pred,
    accuracy, cm, feature_importance_df
):
    report_txt = RESULTS_DIR / "titanic_report.txt"

    tree_rules = export_text(model, feature_names=list(X_train.columns))
    class_report = classification_report(y_test, y_pred)

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("Лабораторна №4\n")
        f.write("Частина 2. Дерево рішень для Titanic\n\n")

        f.write("Використані ознаки:\n")
        f.write(", ".join(X_train.columns) + "\n\n")

        f.write(f"Кількість об'єктів у train після split: {len(X_train)}\n")
        f.write(f"Кількість об'єктів у test після split: {len(X_test)}\n\n")

        f.write(f"Accuracy: {accuracy:.4f}\n\n")

        f.write("Confusion Matrix:\n")
        f.write(str(cm))
        f.write("\n\n")

        f.write("Classification Report:\n")
        f.write(class_report)
        f.write("\n")

        f.write("Важливість ознак:\n")
        f.write(feature_importance_df.to_string(index=False))
        f.write("\n\n")

        f.write("Текстове представлення дерева:\n")
        f.write(tree_rules)
        f.write("\n")

    return report_txt


def create_submission(model, test_df):
    X_kaggle_test = preprocess_titanic(test_df, is_train=False)
    predictions = model.predict(X_kaggle_test)

    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": predictions
    })

    submission_path = RESULTS_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False, encoding="utf-8-sig")
    return submission_path


def run_titanic_pipeline():
    print("\n[6/6] Навчання дерева рішень для Titanic...")

    train_df, test_df = load_titanic_data()
    X, y = preprocess_titanic(train_df, is_train=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = train_decision_tree(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")

    cm_path, cm = save_confusion_matrix(y_test, y_pred)
    tree_path = save_tree_visualization(model, list(X.columns))
    fi_csv_path, fi_chart_path, fi_df = save_feature_importance(model, list(X.columns))
    report_path = save_model_report(model, X_train, X_test, y_train, y_test, y_pred, accuracy, cm, fi_df)
    submission_path = create_submission(model, test_df)

    print(f"Збережено: {cm_path}")
    print(f"Збережено: {tree_path}")
    print(f"Збережено: {fi_csv_path}")
    print(f"Збережено: {fi_chart_path}")
    print(f"Збережено: {report_path}")
    print(f"Збережено: {submission_path}")


# =========================
# MAIN
# =========================
def main():
    print("=== Лабораторна №4 ===")
    print("Варіант 1")
    print("1) Операція Пірса (АБО-НЕ)")
    print("2) Titanic - дерево рішень\n")

    download_titanic_dataset()
    save_pierce_results()
    run_titanic_pipeline()

    print("\nГотово. Усі результати дивіться в папці results/")


if __name__ == "__main__":
    main()