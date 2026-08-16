# =============================================================================
# module2_prescreen.py — Language pre-screening via djvu.txt byte sampling
# Input : m1_books_raw.csv
# Output: m2_books_filtered.csv
#
# NO images are downloaded here.
# Samples 3 byte windows across the djvu.txt and scores Urdu confidence.
# =============================================================================
 
import csv
import os
import time
import logging
import requests
import fasttext
 
from config import (
    FASTTEXT_MODEL, OUTPUT_DIR, RAW_CSV, FILTERED_CSV, LOG_FILE,
    IA_TIMEOUT, IA_RETRIES, IA_CHUNK_BYTES,
    BOOK_URDU_MIN, BOOK_REVIEW_MIN, FT_URDU_LABEL,
)
 
# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [M2] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(),   # shows progress in terminal
    ]
)
log = logging.getLogger(__name__)
 
 
# ── FastText singleton ────────────────────────────────────────────────────────
_ft_model = None
 
def get_ft_model():
    global _ft_model
    if _ft_model is None:
        if not os.path.exists(FASTTEXT_MODEL):
            raise FileNotFoundError(
                f"FastText model not found at {FASTTEXT_MODEL}.\n"
                "Download with:\n"
                "  wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin\n"
                "Then rename to urdu_english_lid_v1.bin"
            )
        log.info(f"Loading FastText model from {FASTTEXT_MODEL}...")
        _ft_model = fasttext.load_model(FASTTEXT_MODEL)
        log.info("FastText model loaded.")
    return _ft_model
 
 
# ── Language scoring ──────────────────────────────────────────────────────────
def score_language(text: str) -> dict:
    """
    Returns Urdu confidence [0.0, 1.0].
    Arabic and Persian score high on __label__ur because they share the
    same script — this is intentional behaviour for our Urdu pipeline.
    """
    model = get_ft_model()
    clean = " ".join(text.split())
    if len(clean) < 20:
        return {"urdu": 0.0, "non_urdu": 1.0}
 
    labels, scores = model.predict(clean, k=2)
    lang_map = {lbl: float(sc) for lbl, sc in zip(labels, scores)}
    urdu_conf = round(lang_map.get(FT_URDU_LABEL, 0.0), 4)
    return {"urdu": urdu_conf, "non_urdu": round(1.0 - urdu_conf, 4)}
 
 
# ── djvu.txt fetcher ──────────────────────────────────────────────────────────
def get_djvu_filename(identifier: str) -> str:
    """Find the exact djvu.txt filename from IA metadata."""
    try:
        r = requests.get(
            f"https://archive.org/metadata/{identifier}/files",
            timeout=(10, 30)
        )
        if r.status_code == 200:
            for f in r.json().get("result", []):
                if f.get("name", "").endswith("_djvu.txt"):
                    return f["name"]
    except Exception:
        pass
    return f"{identifier}_djvu.txt"  # fallback guess
 
 
def fetch_chunk(identifier: str, start: int, end: int, filename: str) -> str:
    """Fetch a byte range from the djvu.txt file."""
    url     = f"https://archive.org/download/{identifier}/{filename}"
    headers = {"Range": f"bytes={start}-{end}"}
 
    for attempt in range(IA_RETRIES):
        try:
            r = requests.get(url, headers=headers, timeout=(10, 30))
            if r.status_code == 206:
                return r.text
            elif r.status_code == 200:
                return r.text[: (end - start)]
        except requests.RequestException as e:
            log.warning(f"Chunk attempt {attempt+1} failed for {identifier}: {e}")
            time.sleep(1.5 ** attempt)
    return ""
 
 
def classify_book(identifier: str, filesize: int) -> dict:
    """
    Sample 3 windows across the djvu.txt and return status + urdu score.
    Windows at 5%, 45%, 80% of the file give a spread across the book.
    """
    chunk     = IA_CHUNK_BYTES
    positions = [
        max(1000, int(filesize * 0.05)),
        int(filesize * 0.45),
        int(filesize * 0.80),
    ]
 
    ur_scores     = []
    exact_filename = get_djvu_filename(identifier)
 
    for pos in positions:
        text = fetch_chunk(identifier, pos, pos + chunk, exact_filename)
        if not text:
            continue
        s = score_language(text)
        ur_scores.append(s["urdu"])
 
    if not ur_scores:
        return {"status": "Fetch_Failed", "urdu": 0.0}
 
    ur = round(sum(ur_scores) / len(ur_scores), 4)
 
    if ur >= BOOK_URDU_MIN:
        status = "Ready_For_OCR"
    elif ur >= BOOK_REVIEW_MIN:
        status = "Mixed_Review"
    elif ur == 0.0:
        # No score at all — keep for review rather than silently skip
        status = "Mixed_Review"
    else:
        status = "Skip"
 
    return {"status": status, "urdu": ur}
 
 
# ── Resume checkpoint ─────────────────────────────────────────────────────────
def load_done_ids(filtered_csv: str) -> set:
    """
    On restart, read already-processed identifiers from the filtered CSV
    so we don't re-fetch the same books from IA.
    """
    done = set()
    if os.path.exists(filtered_csv):
        try:
            with open(filtered_csv, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    ident = row.get("Identifier", "").strip()
                    if ident:
                        done.add(ident)
        except Exception:
            pass
    return done
 
 
# ── Main ──────────────────────────────────────────────────────────────────────
def run_prescreen(max_books: int = None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
 
    # Load raw book list
    with open(RAW_CSV, encoding="utf-8") as f:
        reader     = csv.DictReader(f)
        fieldnames = reader.fieldnames   # captured after DictReader init
        books      = list(reader)
 
    if max_books:
        books = books[:max_books]
 
    # Resume support — skip books already in filtered CSV
    done_ids = load_done_ids(FILTERED_CSV)
    if done_ids:
        log.info(f"Resuming: {len(done_ids):,} books already screened, skipping them.")
 
    out_fields = list(fieldnames) + ["Status", "Urdu_Score"]
 
    # Append mode if resuming, write mode if starting fresh
    csv_mode     = "a" if done_ids else "w"
    write_header = not done_ids
 
    counts = {
        "Ready_For_OCR": 0, "Mixed_Review": 0,
        "Skip": 0, "Fetch_Failed": 0,
    }
 
    with open(FILTERED_CSV, csv_mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        if write_header:
            writer.writeheader()
 
        for i, row in enumerate(books):
            identifier = row.get("Identifier", "").strip()
            if not identifier:
                continue
 
            # Skip already processed
            if identifier in done_ids:
                continue
 
            filesize = int(row.get("Filesize_Bytes") or 500_000)
            result   = classify_book(identifier, filesize)
 
            row["Status"]     = result["status"]
            row["Urdu_Score"] = result["urdu"]
            writer.writerow(row)
            f.flush()  # write immediately — safe to restart anytime
 
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            done_ids.add(identifier)
 
            log.info(
                f"[{i+1:>6}/{len(books)}] {identifier:<45} "
                f"{result['status']:<15} ur={result['urdu']:.2f}"
            )
 
            time.sleep(0.3)  # polite delay — IA rate limit
 
    log.info("\n=== Pre-screen Summary ===")
    for status, count in counts.items():
        log.info(f"  {status:<20}: {count:>6,}")
    log.info(f"Output: {FILTERED_CSV}")
 
 
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None, help="Maximum books to pre-screen (default: all)")
    args = parser.parse_args()
    run_prescreen(max_books=args.max)
 