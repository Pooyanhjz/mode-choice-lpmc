from pathlib import Path
import hashlib

LPMC_URL = "http://transp-or.epfl.ch/data/lpmc.dat"
LPMC_SHA256 = "033b9eda6742ffa40716bcc4c32bf05cf3a9787058fb8335b65468ac48455338"

def sha256_of(path: Path) -> str:
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()
