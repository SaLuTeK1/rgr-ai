import os
import json
import requests
import zipfile

# 1. Шлях до kaggle.json (лежить поруч зі скриптом)
KAGGLE_JSON_PATH = "kaggle.json"

# 2. Читаємо логін та ключ з kaggle.json
with open(KAGGLE_JSON_PATH, "r", encoding="utf-8") as f:
    creds = json.load(f)

KAGGLE_USERNAME = creds["username"]
KAGGLE_KEY = creds["key"]

# 3. Власник та слаг датасету на Kaggle
OWNER_SLUG = "meowmeowmeowmeowmeow"
DATASET_SLUG = "gtsrb-german-traffic-sign"

# 4. URL для завантаження всього датасету як ZIP
BASE_URL = "https://www.kaggle.com/api/v1"
DOWNLOAD_URL = f"{BASE_URL}/datasets/download/{OWNER_SLUG}/{DATASET_SLUG}"

# 5. Куди зберігати
ZIP_PATH = "gtsrb_dataset.zip"
EXTRACT_DIR = os.path.join("data", "gtsrb")

os.makedirs(EXTRACT_DIR, exist_ok=True)


def download_dataset():
    print(f"Завантажую датасет {OWNER_SLUG}/{DATASET_SLUG} з Kaggle...")

    with requests.get(
        DOWNLOAD_URL,
        auth=(KAGGLE_USERNAME, KAGGLE_KEY),
        stream=True,
    ) as r:
        r.raise_for_status()
        total = 0
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_early_hints(8192) if hasattr(r, "iter_early_hints") else r.iter_content(8192):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
        print(f"Завантажено {total / (1024 * 1024):.2f} MB до {ZIP_PATH}")


def extract_dataset():
    print(f"Розпаковую {ZIP_PATH} в {EXTRACT_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Розпакування завершене.")


if __name__ == "__main__":
    if not os.path.exists(KAGGLE_JSON_PATH):
        raise FileNotFoundError(
            f"Файл {KAGGLE_JSON_PATH} не знайдено. "
            f"Поклади сюди kaggle.json з Kaggle API токеном."
        )

    download_dataset()
    extract_dataset()

    print("\n✅ Датасет успішно завантажено та розпаковано.")
    print(f"Подивись в папку: {EXTRACT_DIR}")
