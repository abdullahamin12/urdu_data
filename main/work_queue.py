# =============================================================================
# work_queue.py — filesystem-state producer/consumer queue for Phase 3
#
# Deliberately NOT an in-memory multiprocessing.Queue. This pipeline's
# entire resilience model is disk-state-based (resume from checkpoint,
# resume from existing JPEGs, launcher auto-restart on crash) - an
# in-memory queue would silently lose in-flight work on any crash,
# breaking that invariant. A marker file per book, moved between
# directories via atomic rename, composes with the existing design
# instead of fighting it.
#
# Layout under OUTPUT_DIR/work_queue/:
#   ready/                    - books downloaded and waiting for OCR
#   claimed/worker_<id>/      - books a specific worker has picked up
#
# A book is represented on disk as one JSON file named "<identifier>.json"
# containing the book's metadata dict (Identifier, Book_Dir, etc).
# =============================================================================

import json
import os
import uuid

from config import OUTPUT_DIR

QUEUE_ROOT   = os.path.join(OUTPUT_DIR, "work_queue")
READY_DIR    = os.path.join(QUEUE_ROOT, "ready")
CLAIMED_ROOT = os.path.join(QUEUE_ROOT, "claimed")


def _worker_dir(worker_id: int) -> str:
    return os.path.join(CLAIMED_ROOT, f"worker_{worker_id}")


def init_dirs():
    os.makedirs(READY_DIR, exist_ok=True)
    os.makedirs(CLAIMED_ROOT, exist_ok=True)


def _marker_name(book: dict) -> str:
    ident = book.get("Identifier", "")
    if not ident:
        raise ValueError("book dict must have an 'Identifier'")
    return f"{ident}.json"


def enqueue_ready(book: dict):
    """Write a marker file for a downloaded book, ready for OCR. Writes to
    a temp file first and renames into place, so a worker polling ready/
    never sees a partially-written file."""
    init_dirs()
    fname = _marker_name(book)
    dest  = os.path.join(READY_DIR, fname)
    tmp   = os.path.join(READY_DIR, f".tmp-{uuid.uuid4().hex}-{fname}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(book, f)
    os.replace(tmp, dest)


def claim_next(worker_id: int):
    """Try to atomically claim one ready book for this worker. Returns the
    book dict, or None if nothing is currently available. Race-safe: if
    another worker claims the same file first, os.replace's rename target
    already exists on Windows raises, and we simply try the next file -
    no book can ever be claimed twice."""
    init_dirs()
    worker_dir = _worker_dir(worker_id)
    os.makedirs(worker_dir, exist_ok=True)

    try:
        candidates = sorted(
            f for f in os.listdir(READY_DIR)
            if f.endswith(".json") and not f.startswith(".tmp-")
        )
    except FileNotFoundError:
        return None

    for fname in candidates:
        src = os.path.join(READY_DIR, fname)
        dst = os.path.join(worker_dir, fname)
        try:
            os.rename(src, dst)  # atomic on same volume; fails if dst exists
        except (FileNotFoundError, FileExistsError, PermissionError):
            continue  # another worker got it first, or it vanished
        try:
            with open(dst, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            # Corrupt marker - drop it rather than handing out garbage
            os.remove(dst)
            continue
    return None


def mark_complete(worker_id: int, book: dict):
    """Remove a claimed marker once its book is fully processed."""
    path = os.path.join(_worker_dir(worker_id), _marker_name(book))
    if os.path.exists(path):
        os.remove(path)


def requeue_claimed(worker_id: int) -> list:
    """For the main-process supervisor: move everything a (presumed dead)
    worker still had claimed back into ready/ so another worker picks it
    up. Returns the list of requeued book dicts."""
    worker_dir = _worker_dir(worker_id)
    if not os.path.isdir(worker_dir):
        return []

    requeued = []
    for fname in os.listdir(worker_dir):
        if not fname.endswith(".json"):
            continue
        src = os.path.join(worker_dir, fname)
        try:
            with open(src, encoding="utf-8") as f:
                book = json.load(f)
        except Exception:
            os.remove(src)
            continue
        dst = os.path.join(READY_DIR, fname)
        os.replace(src, dst)
        requeued.append(book)
    return requeued


def ready_count() -> int:
    init_dirs()
    return len([f for f in os.listdir(READY_DIR) if f.endswith(".json")])


def remove_from_ready(book: dict):
    """Used by the supervisor to drop a book that just got quarantined
    (after requeue_claimed already put it back in ready/) so it stops
    being handed out to workers."""
    path = os.path.join(READY_DIR, _marker_name(book))
    if os.path.exists(path):
        os.remove(path)
