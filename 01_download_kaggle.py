from pathlib import Path
import zipfile

DATA_DIR = Path("data")
DATASET_SLUG = "anthonytherrien/website-traffic"


def download_and_extract():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading: {DATASET_SLUG}")
    api.dataset_download_files(DATASET_SLUG, path=str(DATA_DIR), unzip=False)

    # Kaggle typically names zip after dataset slug's last part
    zip_name = DATASET_SLUG.split("/")[-1] + ".zip"
    zip_path = DATA_DIR / zip_name

    if not zip_path.exists():
        # fallback: find any zip in /data
        zips = list(DATA_DIR.glob("*.zip"))
        if not zips:
            raise FileNotFoundError("No zip downloaded. Check kaggle.json and dataset slug.")
        zip_path = zips[0]

    print(f"Extracting: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    print("Done. Files in /data:")
    for f in DATA_DIR.iterdir():
        print(" -", f.name)


if __name__ == "__main__":
    download_and_extract()