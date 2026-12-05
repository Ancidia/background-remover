"""Download a pinned file and keep only fully verified copies."""
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


def download_file(url, path, digest, expected_size=None):
    path = Path(path)
    if path.is_file():
        if expected_size is None or path.stat().st_size == expected_size:
            with path.open("rb") as current:
                if file_digest(current, "sha256").hexdigest() == digest:
                    return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        checksum, size = sha256(), 0
        print(f"Downloading {path.name}", flush=True)
        with requests.get(url, stream=True, timeout=(15, 90)) as response, temp.open("wb") as output:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                output.write(chunk)
                checksum.update(chunk)
                size += len(chunk)
        if (expected_size is not None and size != expected_size) or checksum.hexdigest() != digest:
            raise ValueError(f"Downloaded {path.name} failed its integrity check.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path
