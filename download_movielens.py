import os
import zipfile
import requests

DATA_DIR = "data"
ZIP_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)

    movies_path = os.path.join(DATA_DIR, "movies.csv")
    ratings_path = os.path.join(DATA_DIR, "ratings.csv")

    # Якщо файли вже є – нічого не робимо
    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        print("movies.csv і ratings.csv вже існують у папці data/")
        return

    zip_path = os.path.join(DATA_DIR, "ml-latest-small.zip")

    if not os.path.exists(zip_path):
        print("Завантажую MovieLens ml-latest-small...")
        resp = requests.get(ZIP_URL)
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(resp.content)
        print("Завантаження завершено.")

    print("Розпаковую архів...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # всередині архіву файли лежать у папці ml-latest-small/
        zf.extract("ml-latest-small/movies.csv", DATA_DIR)
        zf.extract("ml-latest-small/ratings.csv", DATA_DIR)

    # переносимо в корінь data/
    os.replace(
        os.path.join(DATA_DIR, "ml-latest-small", "movies.csv"),
        movies_path,
    )
    os.replace(
        os.path.join(DATA_DIR, "ml-latest-small", "ratings.csv"),
        ratings_path,
    )

    # можна прибрати внутрішню папку
    inner_dir = os.path.join(DATA_DIR, "ml-latest-small")
    if os.path.isdir(inner_dir):
        os.rmdir(inner_dir)

    print("Готово: data/movies.csv та data/ratings.csv створені.")


if __name__ == "__main__":
    download_and_extract()
