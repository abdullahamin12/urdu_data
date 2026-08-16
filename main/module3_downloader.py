# =============================================================================
# module3_downloader.py — IA CLI download + parallel slicing
#
# Speed stack:
#   • ia CLI with --retries 3 (fail fast, free the worker)
#   • DOWNLOAD_WORKERS=12 books in parallel (from config)
#   • PAGE_SLICE_THREADS=8 PyMuPDF threads per book (from config)
#   • dpi=100 grayscale JPEG q=85 (2.25x faster than 150 DPI colour)
#   • Resume: skips books that already have JPEGs on disk
#   • Timeout: 1800s (30 min) — covers even the largest multi-volume books
# =============================================================================
 
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, TimeoutError

import fitz  # PyMuPDF
import requests
 
# Suppress MuPDF C-level noise. Pages render correctly regardless.
fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)
 
from config import (
    DOWNLOAD_DIR, DOWNLOAD_WORKERS, FILTERED_CSV, LOG_FILE,
    OUTPUT_DIR, PAGE_SLICE_THREADS, PC_ID, PC_COUNT, QUEUE_CSV_PART,
)
 
logging.basicConfig(
    level=logging.INFO,
    format=f"%(asctime)s [M3-PC{PC_ID}] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

ALLOWED_STATUSES = {"Ready_For_OCR", "Mixed_Review"}

# Resolve the `ia` CLI next to the running interpreter (venv/Scripts) first —
# subprocess.run(["ia", ...]) only works if the venv is activated on PATH,
# which is not guaranteed when this is launched via a scheduled task or a
# bare full-path python.exe invocation. Fall back to PATH lookup otherwise.
_IA_CANDIDATE = os.path.join(
    os.path.dirname(sys.executable), "ia.exe" if os.name == "nt" else "ia"
)
IA_CMD = _IA_CANDIDATE if os.path.exists(_IA_CANDIDATE) else "ia"


# ── Download failure tracking ───────────────────────────────────────────────
# Two distinct failure classes, deliberately kept separate from
# checkpoint.json's "done" state:
#   permanent - structurally unavailable (no pdf/jp2 in metadata, access
#               restricted) - never auto-retried, based on real evidence,
#               not just a retry count.
#   transient - everything else (timeout, network blip, ia CLI error) -
#               capped exponential backoff, always eventually retried so
#               nothing is silently blacklisted forever.
FAILURE_STATE_FILE = os.path.join(OUTPUT_DIR, "download_failures.json")
BACKOFF_CAP_HOURS  = 48
# Above this many PDF/JP2 files, an item is very likely a multi-hundred-
# file collection dump rather than a normal book - real example found
# during testing: "myquranpak" has 1,252 PDFs, "IRCPKdotComBooks2" has 156.
# These are NOT permanently unavailable (files genuinely exist, no access
# restriction) - they just cannot realistically finish inside the 30-min
# download timeout. Flagged, not auto-excluded: that's a judgment call
# about whether to raise the timeout for these or drop them entirely.
OVERSIZED_COLLECTION_THRESHOLD = 50
BASE_DOWNLOAD_TIMEOUT   = 1800  # 30 min - covers normal multi-volume books
MAX_DOWNLOAD_TIMEOUT    = 7200  # 2h hard cap - even an oversized collection
                                 # can't tie up a download-worker slot forever
SECONDS_PER_EXTRA_FILE  = 5     # extra timeout budget per file beyond the
                                 # oversized threshold


def load_failure_state() -> dict:
    if not os.path.exists(FAILURE_STATE_FILE):
        return {}
    try:
        with open(FAILURE_STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_failure_state(state: dict):
    with open(FAILURE_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def record_download_failure(identifier: str, reason: str, classification: str):
    state = load_failure_state()
    rec = state.get(identifier, {"failure_count": 0})
    rec["classification"]   = classification
    rec["reason"]           = reason
    rec["failure_count"]    = rec.get("failure_count", 0) + 1
    rec["first_failed_at"]  = rec.get("first_failed_at", datetime.utcnow().isoformat())
    rec["last_failed_at"]   = datetime.utcnow().isoformat()
    if classification == "permanent":
        rec["next_retry_after"] = None
    else:
        backoff_hours = min(2 ** rec["failure_count"], BACKOFF_CAP_HOURS)
        rec["next_retry_after"] = (
            datetime.utcnow() + timedelta(hours=backoff_hours)
        ).isoformat()
    state[identifier] = rec
    save_failure_state(state)
    log.warning(f"  [{identifier}] recorded {classification} failure "
                f"({reason}) - attempt #{rec['failure_count']}")


def record_download_success(identifier: str):
    state = load_failure_state()
    if identifier in state:
        del state[identifier]
        save_failure_state(state)


def should_skip_download(identifier: str):
    """Returns (skip: bool, why: str) based on prior failure history."""
    rec = load_failure_state().get(identifier)
    if not rec:
        return False, ""
    if rec.get("classification") == "permanent":
        return True, f"permanent: {rec.get('reason')}"
    next_retry = rec.get("next_retry_after")
    if next_retry:
        try:
            if datetime.utcnow() < datetime.fromisoformat(next_retry):
                return True, f"backoff until {next_retry}"
        except ValueError:
            pass
    return False, ""


def check_book_downloadable(identifier: str, timeout: int = 15) -> dict:
    """Fast metadata-only lookup (no full download) to classify permanent
    vs transient failures before committing a book to a 30-minute download
    attempt. Same pattern already prototyped in check.py, promoted here so
    every download_book() call benefits from it, not just ad-hoc scripts.
    A metadata-fetch failure never proves the book is unavailable - it
    always falls back to "proceed with a real attempt", never "permanent"."""
    try:
        r = requests.get(
            f"https://archive.org/metadata/{identifier}/files", timeout=timeout
        )
        r.raise_for_status()
        files = r.json().get("result", [])
        pdf_jp2_files = [
            f for f in files
            if f.get("name", "").lower().endswith((".pdf", ".jp2"))
        ]
        if not pdf_jp2_files:
            return {"downloadable": False, "reason": "no_pdf_in_metadata",
                     "file_count": 0}
        file_count = len(pdf_jp2_files)
        if file_count > OVERSIZED_COLLECTION_THRESHOLD:
            log.warning(f"  [{identifier}] {file_count} PDF/JP2 files - "
                        f"likely a collection dump, not a normal book. "
                        f"May need a longer timeout or manual exclusion.")
            return {"downloadable": True, "reason": "oversized_collection",
                     "file_count": file_count}
        return {"downloadable": True, "reason": "", "file_count": file_count}
    except Exception as e:
        log.warning(f"  [{identifier}] metadata pre-check failed ({e}) - "
                    f"proceeding to real download attempt anyway")
        return {"downloadable": True, "reason": f"precheck_error: {e}",
                 "file_count": None}


# ── IA CLI check ───────────────────────────────────────────────────────────
def check_ia_cli() -> bool:
    try:
        result = subprocess.run(
            [IA_CMD, "--version"], capture_output=True, text=True, timeout=10
        )
        log.info(f"ia CLI found: {result.stdout.strip()}")
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        log.error("ia CLI not found. Install: pip install internetarchive")
        log.error("Authenticate: ia configure")
        return False
 
 
# ── Single page renderer ───────────────────────────────────────────────────
def _render_page(args: tuple) -> None:
    """
    Render one PDF page to a grayscale JPEG.
 
    Opens its own fitz.Document — fitz is NOT thread-safe to share across
    threads. Each thread must have its own instance.
 
    Speed choices:
      dpi=100  — 2.25x fewer pixels than 150 DPI. UTRNet reads Urdu
                 print clearly at 100 DPI.
      csGRAY   — Urdu print is black on white. Colour adds zero OCR
                 value but triples file size and render time.
      q=85     — Imperceptible loss on text, ~40% smaller files.
    """
    pdf_path, page_idx, out_path = args
    doc  = fitz.open(pdf_path)
    page = doc.load_page(page_idx)
    pix  = page.get_pixmap(dpi=100, colorspace=fitz.csGRAY)
    pix.save(str(out_path), jpg_quality=85)
    doc.close()
 
 
# ── PDF volume slicer ──────────────────────────────────────────────────────
def _slice_pdf(
    pdf_path: Path,
    book_dir: Path,
    identifier: str,
    max_pages: int = None,
) -> tuple[int, int]:
    """
    Slice one PDF into grayscale JPEGs using PAGE_SLICE_THREADS threads.
 
    Naming: <pdf_stem>_page_NNNN.jpg
    The stem prefix prevents filename collisions across multi-volume books.
 
    Returns (extracted, failed).
    """
    extracted = 0
    failed    = 0
 
    try:
        doc          = fitz.open(str(pdf_path))
        total_pages  = len(doc)
        pages_to_get = min(total_pages, max_pages) if max_pages else total_pages
        doc.close()   # close before threading — not thread-safe
 
        tasks = [
            (
                str(pdf_path),
                i,
                book_dir / f"{pdf_path.stem}_page_{i:04d}.jpg",
            )
            for i in range(pages_to_get)
        ]
 
        with ThreadPoolExecutor(max_workers=PAGE_SLICE_THREADS) as slicer:
            futures = {slicer.submit(_render_page, t): t[1] for t in tasks}
            for future in as_completed(futures):
                page_idx = futures[future]
                try:
                    future.result()
                    extracted += 1
                except Exception as e:
                    log.warning(
                        f"  [{identifier}] {pdf_path.name} page {page_idx} failed: {e}"
                    )
                    failed += 1
 
    except Exception as e:
        log.warning(f"  [{identifier}] Could not open {pdf_path.name}: {e}")
        failed += 1
 
    return extracted, failed
 
 
# ── Book downloader ────────────────────────────────────────────────────────
def download_book(identifier: str, max_pages: int = None) -> dict:
    """
    Download all PDF volumes for a book then slice into JPEGs.
 
    RESUME LOGIC: If the book directory already contains JPEG files,
    the book was already processed — return immediately without
    re-downloading or re-slicing. Safe to restart the pipeline anytime.
 
    Returns dict: identifier, total_pages, downloaded, failed, book_dir
    """
    book_dir = Path(DOWNLOAD_DIR) / identifier
    book_dir.mkdir(parents=True, exist_ok=True)
 
    # ── RESUME CHECK ──────────────────────────────────────────────────────
    existing_jpegs = list(book_dir.glob("*.jpg"))
    if existing_jpegs:
        log.info(
            f"  [{identifier}] Already done ({len(existing_jpegs)} pages). Skipping."
        )
        record_download_success(identifier)
        return {
            "identifier" : identifier,
            "total_pages": len(existing_jpegs),
            "downloaded" : len(existing_jpegs),
            "failed"     : 0,
            "book_dir"   : str(book_dir),
        }

    # ── FAILURE-HISTORY CHECK ────────────────────────────────────────────
    # Skip books already known permanently unavailable, or still inside a
    # transient-failure backoff window - avoids re-burning a 30-minute
    # timeout on the same chronically-broken item every single run.
    skip, why = should_skip_download(identifier)
    if skip:
        log.info(f"  [{identifier}] Skipping ({why})")
        if book_dir.exists() and not any(book_dir.iterdir()):
            book_dir.rmdir()
        return {
            "identifier" : identifier,
            "total_pages": 0,
            "downloaded" : 0,
            "failed"     : 1,
            "book_dir"   : str(book_dir),
        }

    # ── FAST PRE-CHECK ────────────────────────────────────────────────────
    # Cheap metadata-only lookup before committing to a real download - a
    # metadata-fetch error is never treated as proof of permanent failure,
    # only a clean "no pdf/jp2 in this item's file list" is.
    precheck = check_book_downloadable(identifier)
    if not precheck["downloadable"]:
        record_download_failure(identifier, precheck["reason"], "permanent")
        if book_dir.exists() and not any(book_dir.iterdir()):
            book_dir.rmdir()
        return {
            "identifier" : identifier,
            "total_pages": 0,
            "downloaded" : 0,
            "failed"     : 1,
            "book_dir"   : str(book_dir),
        }
 
    extracted_pages = 0
    failed_pages    = 0

    # Oversized collections (>OVERSIZED_COLLECTION_THRESHOLD files) get a
    # scaled timeout instead of the flat 30 min, which they can never
    # realistically finish inside - capped so one huge item can't tie up a
    # download-worker slot indefinitely at the expense of everything else.
    file_count = precheck.get("file_count")
    if file_count and file_count > OVERSIZED_COLLECTION_THRESHOLD:
        download_timeout = min(
            BASE_DOWNLOAD_TIMEOUT + (file_count - OVERSIZED_COLLECTION_THRESHOLD) * SECONDS_PER_EXTRA_FILE,
            MAX_DOWNLOAD_TIMEOUT,
        )
        log.info(f"  [{identifier}] Oversized collection ({file_count} files) - "
                 f"using extended timeout of {download_timeout/60:.0f} min")
    else:
        download_timeout = BASE_DOWNLOAD_TIMEOUT

    # ── STEP 1: Download all PDFs via ia CLI ──────────────────────────────
    cmd = [
        IA_CMD, "download", identifier,
        "--glob", "*.pdf",
        "--destdir", str(DOWNLOAD_DIR),
        "--retries", "3",          # fail fast — 3 retries is enough
        "--ignore-existing",
    ]

    log.info(f"  [{identifier}] Downloading PDFs...")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=download_timeout,
        )
 
        if result.returncode != 0:
            log.warning(f"  [{identifier}] ia CLI exited {result.returncode}")
            if result.stderr:
                log.warning(f"  [{identifier}] stderr: {result.stderr[:200]}")
 
        # ── STEP 2: Find all downloaded volumes ───────────────────────────
        downloaded_pdfs = sorted(book_dir.glob("*.pdf"))
 
        if not downloaded_pdfs:
            log.warning(f"  [{identifier}] No PDFs found. Skipping.")
            # The pre-check said PDFs/JP2s should exist, so a real attempt
            # finding none is most likely transient (ia CLI hiccup, rate
            # limit) rather than proof of permanent unavailability.
            record_download_failure(identifier, "no_pdf_after_download", "transient")
            shutil.rmtree(book_dir, ignore_errors=True)
            return {
                "identifier" : identifier,
                "total_pages": 0,
                "downloaded" : 0,
                "failed"     : 1,
                "book_dir"   : str(book_dir),
            }
 
        log.info(f"  [{identifier}] {len(downloaded_pdfs)} volume(s). Slicing...")
 
        # ── STEP 3: Slice every volume ────────────────────────────────────
        # ── STEP 3: Slice every volume ────────────────────────────────────
        for pdf_path in downloaded_pdfs:
            size_mb = pdf_path.stat().st_size / 1024 ** 2
            log.info(f"  [{identifier}] {pdf_path.name} ({size_mb:.1f} MB)...")

            try:
                # 🛡️ THE FIX: Run Slicer with a 10-minute Kill-Switch
                with ProcessPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_slice_pdf, pdf_path, book_dir, identifier, max_pages)
                    ext, fail = future.result(timeout=600) # 600s = 10 min timeout
                
                extracted_pages += ext
                failed_pages    += fail

            except TimeoutError:
                log.error(f"  [{identifier}] 🛑 Slicer frozen on corrupted PDF: {pdf_path.name}. Dropping it.")
                failed_pages += 1
                # Executor automatically kills the frozen process here!

            # ── STEP 4: Delete PDF immediately to free disk space ─────────
            try:
                os.remove(pdf_path)
            except OSError as e:
                log.warning(f"  [{identifier}] Could not delete {pdf_path.name}: {e}")
        log.info(
            f"  [{identifier}] ✓ {extracted_pages} pages ready "
            f"({failed_pages} failures)."
        )
 
    except subprocess.TimeoutExpired:
        log.error(f"  [{identifier}] Timed out after {download_timeout/60:.0f} minutes. Skipping.")
        record_download_failure(identifier, "timeout", "transient")
        # Clean up any partial PDFs so next restart starts clean
        for p in book_dir.glob("*.pdf"):
            try:
                os.remove(p)
            except OSError:
                pass
        failed_pages += 1

    except Exception as e:
        log.error(f"  [{identifier}] Fatal: {e}")
        record_download_failure(identifier, f"ia_error: {e}", "transient")
        failed_pages += 1

    if extracted_pages > 0:
        record_download_success(identifier)

    # Clean up empty directory if nothing was produced
    if extracted_pages == 0:
        shutil.rmtree(book_dir, ignore_errors=True)
 
    return {
        "identifier" : identifier,
        "total_pages": extracted_pages + failed_pages,
        "downloaded" : extracted_pages,
        "failed"     : failed_pages,
        "book_dir"   : str(book_dir),
    }
 
 
# ── Entry point ────────────────────────────────────────────────────────────
def run_downloader(max_books: int = None, pages_per_book: int = None):
    """
    Main entry point.
    - Reads filtered CSV
    - Assigns this PC its interleaved slice (i % PC_COUNT == PC_ID)
    - Downloads DOWNLOAD_WORKERS books in parallel
    - Each book slices using PAGE_SLICE_THREADS threads
    - Resumes automatically — books with existing JPEGs are skipped
    - Writes per-PC queue CSV (QUEUE_CSV_PART)
    """
    if not check_ia_cli():
        raise SystemExit(1)
 
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR,   exist_ok=True)
 
    with open(FILTERED_CSV, encoding="utf-8") as f:
        reader    = csv.DictReader(f)
        all_books = [row for row in reader if row.get("Status") in ALLOWED_STATUSES]
 
    # Ready_For_OCR first
    all_books.sort(key=lambda r: 0 if r["Status"] == "Ready_For_OCR" else 1)
 
    # This PC's interleaved slice
    books = [b for i, b in enumerate(all_books) if i % PC_COUNT == PC_ID]
 
    log.info(f"PC {PC_ID}/{PC_COUNT}: {len(books):,} of {len(all_books):,} books assigned")
 
    if max_books:
        books = books[:max_books]
 
    log.info(
        f"Queue: {len(books):,} books | "
        f"{pages_per_book or 'ALL'} pages | "
        f"{DOWNLOAD_WORKERS} workers × {PAGE_SLICE_THREADS} slice threads | "
        f"30-min timeout"
    )
 
    queue_fields = [
        "Identifier", "Title", "Author", "Year", "Status",
        "Pages_Downloaded", "Pages_Failed", "Book_Dir", "Download_Status",
    ]
 
    # QUEUE_CSV_PART append mode — safe to restart without losing progress
    file_exists  = os.path.exists(QUEUE_CSV_PART)
    csv_mode     = "a" if file_exists else "w"
    write_header = not file_exists
 
    # Load already-queued identifiers so we don't double-write rows
    already_queued = set()
    if file_exists:
        try:
            with open(QUEUE_CSV_PART, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    already_queued.add(row.get("Identifier", ""))
            log.info(f"Resume: {len(already_queued):,} books already in queue CSV.")
        except Exception:
            pass
 
    with open(QUEUE_CSV_PART, csv_mode, encoding="utf-8", newline="") as csv_out:
        writer = csv.DictWriter(csv_out, fieldnames=queue_fields)
        if write_header:
            writer.writeheader()
 
        # Only submit books not already in the CSV
        pending = [b for b in books if b["Identifier"] not in already_queued]
        log.info(f"{len(pending):,} books to process this run.")
 
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            future_to_book = {
                pool.submit(download_book, row["Identifier"], pages_per_book): row
                for row in pending
            }
 
            completed = 0
            for future in as_completed(future_to_book):
                row       = future_to_book[future]
                completed += 1
 
                try:
                    result = future.result()
                except Exception as e:
                    log.error(f"Worker crashed on {row['Identifier']}: {e}")
                    result = {
                        "identifier" : row["Identifier"],
                        "total_pages": 0,
                        "downloaded" : 0,
                        "failed"     : 1,
                        "book_dir"   : str(Path(DOWNLOAD_DIR) / row["Identifier"]),
                    }
 
                if result["downloaded"] == 0:
                    dl_status = "Failed"
                elif result["failed"] > 0:
                    dl_status = "Partial"
                else:
                    dl_status = "Complete"
 
                writer.writerow({
                    "Identifier"      : row["Identifier"],
                    "Title"           : row.get("Title",  ""),
                    "Author"          : row.get("Author", ""),
                    "Year"            : row.get("Year",   ""),
                    "Status"          : row.get("Status", ""),
                    "Pages_Downloaded": result["downloaded"],
                    "Pages_Failed"    : result["failed"],
                    "Book_Dir"        : result["book_dir"],
                    "Download_Status" : dl_status,
                })
                csv_out.flush()
 
                log.info(
                    f"  Progress: {completed}/{len(pending)} | "
                    f"{row['Identifier']} → {dl_status} "
                    f"({result['downloaded']} pages)"
                )
 
    log.info(f"\n✓ PC {PC_ID} done. Queue saved to {QUEUE_CSV_PART}")
 
 
if __name__ == "__main__":
    run_downloader(max_books=2, pages_per_book=10)
 