# =============================================================================
# kaggle_search.py — Kaggle dataset discovery + download
#
# Uses Kaggle's REST API directly via a bearer token (KAGGLE_API_TOKEN) -
# simpler than the official kaggle package's username+key file-based auth,
# and confirmed working against /api/v1/datasets/{list,view,download}.
# File downloads come back as a zip (even for a single file) - unzipped
# in memory, not written to disk compressed.
# =============================================================================
import io
import logging
import os
import zipfile

import requests

from config import KAGGLE_API_TOKEN, ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES

log = logging.getLogger("harvest.kaggle")

API_BASE = "https://www.kaggle.com/api/v1"
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024   # 500MB compressed cap per file
KAGGLE_KEYWORDS = [
    "urdu", "urdu text", "urdu news", "urdu corpus", "urdu nlp",
    "roman urdu", "urdu poetry", "urdu speech transcript",
]


def _headers():
    return {"Authorization": f"Bearer {KAGGLE_API_TOKEN}"}


def search_datasets(keyword: str, max_results: int = 50):
    r = requests.get(f"{API_BASE}/datasets/list", headers=_headers(),
                      params={"search": keyword}, timeout=30)
    r.raise_for_status()
    return r.json()[:max_results]


def list_files(owner_ref: str, dataset_slug: str):
    """Returns [(name, size_bytes), ...] for allowed-extension files."""
    r = requests.get(f"{API_BASE}/datasets/list/{owner_ref}/{dataset_slug}",
                      headers=_headers(), timeout=30)
    r.raise_for_status()
    files = []
    for f in r.json().get("datasetFiles", []):
        name = f.get("name", "")
        _, ext = os.path.splitext(name)
        if ext.lower() not in ALLOWED_EXTENSIONS:
            continue
        size = f.get("totalBytes", 0) or 0
        if size and size > MAX_FILE_SIZE_BYTES:
            continue
        files.append((name, size))
    return files


def fetch_file_text(owner_ref: str, dataset_slug: str, filename: str) -> str:
    """Downloads one file. Kaggle's download endpoint sometimes wraps the
    result in a zip (observed for larger files) and sometimes returns the
    raw file directly (observed for smaller ones) - detected by magic
    bytes rather than assumed, since neither Content-Type nor file size
    reliably predicts which. Never writes anything to disk."""
    url = f"{API_BASE}/datasets/download/{owner_ref}/{dataset_slug}/{filename}"
    r = requests.get(url, headers=_headers(), timeout=60, stream=True)
    r.raise_for_status()

    buf = io.BytesIO()
    total = 0
    for chunk in r.iter_content(chunk_size=1 << 16):
        total += len(chunk)
        if total > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"exceeded {MAX_DOWNLOAD_BYTES} byte download cap")
        buf.write(chunk)
    buf.seek(0)

    if buf.getvalue()[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(buf) as zf:
            names = zf.namelist()
            target = filename if filename in names else names[0]
            with zf.open(target) as f:
                return f.read().decode("utf-8", errors="replace")

    return buf.getvalue().decode("utf-8", errors="replace")
