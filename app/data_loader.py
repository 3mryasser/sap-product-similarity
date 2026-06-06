from pathlib import Path
import zipfile

import pandas as pd


DATA_DIR = Path("data")
ARCHIVE_FILE = DATA_DIR / "archive.zip"
LDJSON_FILE = DATA_DIR / (
    "marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson"
)


def ensure_data_file() -> Path:
    """
    Ensure the dataset file exists.

    The repository contains archive.zip. If the ldjson file is not present,
    this function extracts archive.zip into the data directory.
    """
    if LDJSON_FILE.exists():
        return LDJSON_FILE

    if ARCHIVE_FILE.exists():
        with zipfile.ZipFile(ARCHIVE_FILE, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

    if not LDJSON_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found. Expected either {LDJSON_FILE} or {ARCHIVE_FILE}."
        )

    return LDJSON_FILE


def load_products() -> pd.DataFrame:
    """
    Load the Amazon fashion products dataset.

    Returns:
        A pandas DataFrame containing product records.
    """
    data_path = ensure_data_file()
    df = pd.read_json(data_path, lines=True)

    if "uniq_id" not in df.columns:
        raise ValueError("Dataset must contain a 'uniq_id' column.")

    df = df.drop_duplicates(subset=["uniq_id"]).reset_index(drop=True)

    return df