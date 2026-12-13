
import hashlib
import urllib.request
from pathlib import Path
import pandas as pd

LPMC_URL = "http://transp-or.epfl.ch/data/lpmc.dat"
LPMC_SHA256 = "033b9eda6742ffa40716bcc4c32bf05cf3a9787058fb8335b65468ac48455338"
DEFAULT_PATH = Path("data/raw/lpmc.dat")
REQUIRED_COLUMNS = ("trip_id", "household_id", "travel_mode", "survey_year")


def sha256_of(path: Path) -> str:
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def download_lpmc(
    dest: Path,
    url: str = LPMC_URL,
    expected_sha256: str = LPMC_SHA256
) -> Path:

    if dest.exists() and sha256_of(dest) == expected_sha256:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)

    part = dest.with_name(dest.name + ".part")

    urllib.request.urlretrieve(url, part)

    actual_sha256 = sha256_of(part)

    if actual_sha256 != expected_sha256:
        part.unlink()
        raise ValueError(
            f"SHA-256 mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )

    part.replace(dest)

    return dest

def load_lpmc(path: Path = DEFAULT_PATH) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please run download_lpmc() first."
        )

    return pd.read_csv(path, sep="\t")

def validate_lpmc(df):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_columns)}"
        )
    if df.isna().any().any():
        raise ValueError("DataFrame contains NaN values")
    if not df["travel_mode"].isin([1, 2, 3, 4]).all():
        raise ValueError("travel_mode column contains invalid values")