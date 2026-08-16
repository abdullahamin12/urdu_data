import csv
import gc
import glob
import json
import logging
import os
import shutil
import sys
import time
import io
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import Process

import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from config import (
    DOWNLOAD_DIR, FILTERED_CSV, GPU_COUNT, JSONL_OUTPUT, LOG_FILE,
    NETWORK_DEST, OUTPUT_DIR, QUEUE_CSV, QUEUE_CSV_PART,
    TOTAL_WORKERS, WORKERS_PER_GPU, DOWNLOAD_WORKERS,
    MAX_PAGES_PER_BATCH, MAX_BOOKS_PER_BATCH, DEFAULT_PAGES_EST,
    USE_BATCHED_OCR, USE_STREAMING_PIPELINE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MAIN] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

CHECKPOINT_FILE  = os.path.join(OUTPUT_DIR, "checkpoint.json")
ALLOWED_STATUSES = {"Ready_For_OCR", "Mixed_Review"}


# ── Checkpoint ─────────────────────────────────────────────────
def load_checkpoint():
    """Returns (done_set, next_batch_num). next_batch_num is the last batch
    counter value used before the pipeline last stopped, so restarts keep
    numbering network-share filenames monotonically instead of colliding."""
    if not os.path.exists(CHECKPOINT_FILE):
        return set(), 0
    try:
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            data = json.load(f)
            return set(data.get("done", [])), int(data.get("next_batch_num", 0))
    except Exception:
        return set(), 0


def save_checkpoint(done: set, next_batch_num: int):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump({"done": list(done), "next_batch_num": next_batch_num}, f)


# ── OCR-crash quarantine (Phase 3 streaming mode only) ──────────
# Deliberately written ONLY by the single main-process supervisor, never
# by worker processes, so there's no concurrent read-modify-write race on
# this file across processes. Tracks how many times a book has been
# orphaned by a persistent worker dying mid-OCR (not per-book exceptions,
# which workers already handle themselves without needing this).
OCR_FAILURE_FILE        = os.path.join(OUTPUT_DIR, "ocr_failures.json")
MAX_OCR_ORPHAN_ATTEMPTS = 3


def load_ocr_failures() -> dict:
    if not os.path.exists(OCR_FAILURE_FILE):
        return {}
    try:
        with open(OCR_FAILURE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_ocr_failures(state: dict):
    with open(OCR_FAILURE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def record_ocr_orphan(identifier: str) -> bool:
    """Supervisor-only. Returns True once this book should be quarantined
    (never re-enqueued) instead of retried again."""
    state = load_ocr_failures()
    rec = state.get(identifier, {"orphan_count": 0})
    rec["orphan_count"]    = rec.get("orphan_count", 0) + 1
    rec["last_orphaned_at"] = datetime.now().isoformat()
    quarantined = rec["orphan_count"] >= MAX_OCR_ORPHAN_ATTEMPTS
    rec["quarantined"] = quarantined
    state[identifier] = rec
    save_ocr_failures(state)
    return quarantined


# ── Network check ──────────────────────────────────────────────
def verify_network() -> bool:
    try:
        os.makedirs(NETWORK_DEST, exist_ok=True)
        test = os.path.join(NETWORK_DEST, "_test.txt")
        with open(test, "w") as f:
            f.write("ok")
        os.remove(test)
        log.info(f"Network OK: {NETWORK_DEST}")
        return True
    except Exception as e:
        log.error(f"Network FAILED: {e}")
        return False


# ── GPU worker ─────────────────────────────────────────────────
def gpu_worker(gpu_id: int, books: list, jsonl_path: str,
               done_ids: set, worker_id: int):
    worker_log = logging.getLogger(f"W{worker_id}")
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter(
        f"%(asctime)s [W{worker_id}|GPU{gpu_id}] %(message)s"))
    worker_log.addHandler(h)
    worker_log.setLevel(logging.INFO)

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from module4_utrnet_ocr import UTRNetEngine
        from module5_filter import process_book

        device    = f"cuda:{gpu_id}"
        part_file = jsonl_path.replace(".jsonl", f"_part_{worker_id}.jsonl")

        engine        = UTRNetEngine()
        engine.device = device
        engine.load()
        worker_log.info(f"UTRNet on {device} — {len(books)} books")

        local_done = set(done_ids)
        books_done = 0

        with open(part_file, "a", encoding="utf-8") as jf:
            for i, book in enumerate(books):
                ident    = book.get("Identifier", "")
                book_dir = book.get("Book_Dir", "")

                if ident in local_done:
                    continue
                if not os.path.isdir(book_dir):
                    worker_log.warning(f"[{i+1}/{len(books)}] Dir missing: {ident}")
                    continue

                worker_log.info(f"[{i+1}/{len(books)}] OCR: {ident}")
                try:
                    if USE_BATCHED_OCR:
                        ocr_results = engine.ocr_book_batched(book_dir)
                    else:
                        ocr_results = engine.ocr_book(book_dir)
                    process_book(book, ocr_results, jf)
                    local_done.add(ident)
                    books_done += 1
                except Exception:
                    worker_log.error(f"Failed {ident}\n{traceback.format_exc()}")

                gc.collect()
                torch.cuda.empty_cache()

        engine.unload()
        worker_log.info(f"Done — {books_done} books processed")

        # Report exactly which books THIS worker actually completed, so the
        # parent process can checkpoint only real successes instead of
        # trusting that every book handed to a worker got OCR'd - a crashed
        # or partially-failed worker must not silently count as done.
        newly_done = sorted(local_done - set(done_ids))
        sidecar = part_file.replace(".jsonl", "_done_ids.json")
        with open(sidecar, "w", encoding="utf-8") as sf:
            json.dump(newly_done, sf)
    except Exception:
        worker_log.error(
            f"WORKER {worker_id} (GPU{gpu_id}) CRASHED\n{traceback.format_exc()}"
        )
        raise


# ── Merge worker JSONL parts ───────────────────────────────────
def merge_parts(jsonl_path: str, n_workers: int) -> int:
    total = 0
    with open(jsonl_path, "w", encoding="utf-8") as out:
        for i in range(n_workers):
            part = jsonl_path.replace(".jsonl", f"_part_{i}.jsonl")
            if os.path.exists(part):
                with open(part, encoding="utf-8") as f:
                    lines = f.readlines()
                    out.writelines(lines)
                    total += len(lines)
                os.remove(part)
    return total


# ── Save batch JSONL to network ────────────────────────────────
def save_to_network(batch_num: int) -> bool:
    if not os.path.exists(JSONL_OUTPUT):
        log.warning(f"No JSONL for batch {batch_num} — nothing to save")
        return True  # no data is not a failure

    size_mb = os.path.getsize(JSONL_OUTPUT) / 1024 / 1024
    if size_mb < 0.001:
        log.warning(f"Batch {batch_num} JSONL empty — skipping")
        os.remove(JSONL_OUTPUT)
        return True

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest      = os.path.join(
        NETWORK_DEST,
        f"urdu_batch_{batch_num:04d}_{timestamp}.jsonl"
    )
    try:
        shutil.copy2(JSONL_OUTPUT, dest)
        saved_mb = os.path.getsize(dest) / 1024 / 1024
        if abs(saved_mb - size_mb) < 0.05:
            os.remove(JSONL_OUTPUT)
            log.info(f"  Saved {saved_mb:.1f}MB -> {os.path.basename(dest)}")
            return True
        else:
            log.error(f"  Size mismatch local={size_mb:.1f}MB "
                      f"network={saved_mb:.1f}MB")
            return False
    except Exception as e:
        log.error(f"  Network save FAILED: {e}")
        return False


# ── Purge local pages ──────────────────────────────────────────
def purge_pages(books: list):
    purged = 0
    for book in books:
        book_dir = book.get("Book_Dir", "")
        if book_dir and os.path.isdir(book_dir):
            shutil.rmtree(book_dir, ignore_errors=True)
            purged += 1
    log.info(f"  Purged {purged} book image folders")


# ── OCR one batch on all 3 GPUs ────────────────────────────────
def run_ocr_batch(books: list, done: set, batch_num: int):
    """Returns (saved: bool, actually_done: set) - actually_done is built
    from each worker's own sidecar report, not assumed from the input list,
    so a crashed/partially-failed worker can never silently count as done."""
    if not books:
        return True, set()

    if os.path.exists(JSONL_OUTPUT):
        os.remove(JSONL_OUTPUT)

    # Clean up any part/sidecar files left behind by a prior crashed run.
    # gpu_worker opens part files in append mode, so leftovers would
    # silently duplicate rows from a dead run into this batch's merge.
    stale_parts = glob.glob(JSONL_OUTPUT.replace(".jsonl", "_part_*.jsonl"))
    stale_parts += glob.glob(JSONL_OUTPUT.replace(".jsonl", "_part_*_done_ids.json"))
    for stale in stale_parts:
        log.warning(f"  Removing stale leftover file from a prior run: {stale}")
        try:
            os.remove(stale)
        except OSError as e:
            log.warning(f"  Could not remove stale file {stale} ({e}) - "
                        f"leaving it, will retry next batch")

    chunk     = (len(books) + TOTAL_WORKERS - 1) // TOTAL_WORKERS
    processes = []

    for w_id in range(TOTAL_WORKERS):
        subset = books[w_id * chunk: (w_id + 1) * chunk]
        if not subset:
            continue
        gpu_id = w_id // WORKERS_PER_GPU
        p = Process(
            target=gpu_worker,
            args=(gpu_id, subset, JSONL_OUTPUT, done, w_id)
        )
        p.start()
        processes.append(p)
        log.info(f"  Worker {w_id} (GPU{gpu_id}) — {len(subset)} books")

    for p in processes:
        p.join()
        if p.exitcode != 0:
            log.error(f"  Worker PID {p.pid} exited with code {p.exitcode} "
                      f"— see its traceback above in this log")

    actually_done = set()
    for w_id in range(TOTAL_WORKERS):
        part_file = JSONL_OUTPUT.replace(".jsonl", f"_part_{w_id}.jsonl")
        sidecar   = part_file.replace(".jsonl", "_done_ids.json")
        if os.path.exists(sidecar):
            try:
                with open(sidecar, encoding="utf-8") as sf:
                    actually_done.update(json.load(sf))
            except Exception:
                log.error(f"  Could not read {sidecar} — its books stay unmarked")
            os.remove(sidecar)

    records = merge_parts(JSONL_OUTPUT, TOTAL_WORKERS)
    log.info(f"  OCR complete — {records} JSONL records, "
             f"{len(actually_done)}/{len(books)} books confirmed done")

    saved = save_to_network(batch_num)
    return saved, actually_done


# ── Page-aware batch builder ───────────────────────────────────
def build_batches(books: list) -> list:
    batches       = []
    current_batch = []
    current_pages = 0

    for book in books:
        pages = int(book.get("Pages_Downloaded") or DEFAULT_PAGES_EST)
        if pages == 0:
            pages = DEFAULT_PAGES_EST
        over_page_cap  = current_pages + pages > MAX_PAGES_PER_BATCH
        over_book_cap  = len(current_batch) >= MAX_BOOKS_PER_BATCH
        if (over_page_cap or over_book_cap) and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_pages = 0
        current_batch.append(book)
        current_pages += pages

    if current_batch:
        batches.append(current_batch)

    return batches


# ── Persistent GPU worker (Phase 3 streaming mode) ──────────────
def gpu_worker_persistent(gpu_id: int, worker_id: int, done_ids: set,
                           downloads_done_flag: str):
    """
    Unlike gpu_worker() (respawned fresh per batch), this worker loads its
    models ONCE and loops, pulling books from work_queue as downloads
    finish - so OCR keeps running while other books in the same batch are
    still downloading, instead of waiting for the whole batch. Exits once
    downloads_done_flag exists AND the queue has been empty for a while.
    """
    worker_log = logging.getLogger(f"PW{worker_id}")
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter(
        f"%(asctime)s [PW{worker_id}|GPU{gpu_id}] %(message)s"))
    worker_log.addHandler(h)
    worker_log.setLevel(logging.INFO)

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import work_queue as wq
        from module4_utrnet_ocr import UTRNetEngine
        from module5_filter import process_book

        device = f"cuda:{gpu_id}"
        engine        = UTRNetEngine()
        engine.device = device
        engine.load()
        worker_log.info(f"Persistent worker up on {device}")

        local_done  = set(done_ids)
        part_file   = os.path.join(OUTPUT_DIR, f"stream_part_{worker_id}.jsonl")
        sidecar     = part_file.replace(".jsonl", "_done_ids.json")
        books_done  = 0
        idle_cycles = 0
        IDLE_LIMIT  = 15  # ~30s of an empty queue after downloads finished

        with open(part_file, "a", encoding="utf-8") as jf:
            while True:
                book = wq.claim_next(worker_id)
                if book is None:
                    if os.path.exists(downloads_done_flag):
                        idle_cycles += 1
                        if idle_cycles >= IDLE_LIMIT:
                            worker_log.info("No more work, downloads finished - exiting")
                            break
                    time.sleep(2)
                    continue
                idle_cycles = 0

                ident    = book.get("Identifier", "")
                book_dir = book.get("Book_Dir", "")

                if ident in local_done or not os.path.isdir(book_dir):
                    wq.mark_complete(worker_id, book)
                    continue

                worker_log.info(f"OCR: {ident}")
                try:
                    if USE_BATCHED_OCR:
                        ocr_results = engine.ocr_book_batched(book_dir)
                    else:
                        ocr_results = engine.ocr_book(book_dir)
                    process_book(book, ocr_results, jf)
                    jf.flush()
                    local_done.add(ident)
                    books_done += 1
                    with open(sidecar, "w", encoding="utf-8") as sf:
                        json.dump(sorted(local_done - set(done_ids)), sf)
                except Exception:
                    worker_log.error(f"Failed {ident}\n{traceback.format_exc()}")
                finally:
                    # Always release the claim, success or failure - a
                    # per-book failure here is handled the same way the
                    # original gpu_worker() handles it (log, move on, stay
                    # unmarked so checkpoint honesty retries it next full
                    # pipeline run). Only a worker PROCESS DEATH (not
                    # reaching this finally block at all) triggers the
                    # supervisor's requeue/quarantine path.
                    wq.mark_complete(worker_id, book)

                gc.collect()
                torch.cuda.empty_cache()

        engine.unload()
        worker_log.info(f"Persistent worker exiting - {books_done} books processed")
    except Exception:
        worker_log.error(
            f"PERSISTENT WORKER {worker_id} (GPU{gpu_id}) CRASHED\n{traceback.format_exc()}"
        )
        raise


# ── Concurrent download+OCR for one batch (Phase 3 streaming mode) ──
def run_pipeline_streaming_batch(batch: list, done: set, batch_num: int):
    """
    Drop-in alternative to (download loop + run_ocr_batch) for one batch:
    persistent GPU workers pull each book from a filesystem work queue as
    soon as IT finishes downloading, instead of every book in the batch
    having to finish downloading (including any 30-min timeouts) before
    any GPU starts work. Same (saved, actually_done) contract as
    run_ocr_batch, so it's a same-shape swap in the batch loop.
    """
    import work_queue as wq
    from module3_downloader import download_book

    wq.init_dirs()
    downloads_done_flag = os.path.join(wq.QUEUE_ROOT, "downloads_done.flag")
    if os.path.exists(downloads_done_flag):
        os.remove(downloads_done_flag)

    # Clean up leftovers from a prior crashed streaming batch before
    # starting fresh workers - same rationale as run_ocr_batch's cleanup.
    # A file can transiently stay locked for a few seconds after its
    # owning process is killed (observed live on this machine, cause not
    # fully identified - a lingering handle from a force-killed worker or
    # an external process like AV/indexing briefly scanning it) - this
    # must never crash the whole batch. Worst case a stale file survives
    # one extra batch and gets picked up on the next cleanup pass; Phase
    # 0's sidecar-based checkpoint honesty still prevents any false "done"
    # marking regardless.
    for pattern in ("stream_part_*.jsonl", "stream_part_*_done_ids.json"):
        for stale in glob.glob(os.path.join(OUTPUT_DIR, pattern)):
            try:
                os.remove(stale)
            except OSError as e:
                log.warning(f"  Could not remove stale file {stale} ({e}) - "
                            f"leaving it, will retry next batch")
    if os.path.isdir(wq.CLAIMED_ROOT):
        shutil.rmtree(wq.CLAIMED_ROOT, ignore_errors=True)
    if os.path.isdir(wq.READY_DIR):
        shutil.rmtree(wq.READY_DIR, ignore_errors=True)
    wq.init_dirs()

    processes = {}
    for w_id in range(TOTAL_WORKERS):
        gpu_id = w_id // WORKERS_PER_GPU
        p = Process(target=gpu_worker_persistent,
                    args=(gpu_id, w_id, done, downloads_done_flag))
        p.start()
        processes[w_id] = p
        log.info(f"  Persistent worker {w_id} (GPU{gpu_id}) started")

    downloaded_ok   = []
    download_failed = 0

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = {pool.submit(download_book, b["Identifier"]): b for b in batch}
        completed = 0
        for future in as_completed(futures):
            book = futures[future]
            try:
                result = future.result()
            except Exception as e:
                log.error(f"Download crashed {book['Identifier']}: {e}")
                result = {"downloaded": 0, "failed": 1,
                          "book_dir": os.path.join(DOWNLOAD_DIR, book["Identifier"])}

            completed += 1
            if int(result.get("downloaded", 0)) > 0:
                enriched = {**book, "Pages_Downloaded": result["downloaded"],
                            "Book_Dir": result["book_dir"]}
                wq.enqueue_ready(enriched)
                downloaded_ok.append(enriched)
                log.info(f"  [{completed}/{len(batch)}] {book['Identifier'][:45]:<45} "
                         f"enqueued for OCR ({result['downloaded']} pages)")
            else:
                download_failed += 1
                log.info(f"  [{completed}/{len(batch)}] {book['Identifier'][:45]:<45} "
                         f"download failed")

    log.info(f"  Downloads done: {len(downloaded_ok)} enqueued, "
             f"{download_failed} failed. Signaling workers to wind down.")
    with open(downloads_done_flag, "w") as f:
        f.write("done")

    # ── Supervisor: monitor workers, requeue+quarantine on death ──
    # Bounded wait: a worker can vanish from is_alive()'s view without ever
    # registering exit (observed live - GPU contention from an unrelated
    # process on the same machine most likely cause) which would otherwise
    # hang this loop, and the whole pipeline, forever with zero CPU usage
    # and no further log output. SUPERVISOR_TIMEOUT_SEC bounds the wait;
    # anything still unaccounted for past it is force-terminated and
    # treated exactly like a death (requeued/quarantined), not silently
    # dropped.
    SUPERVISOR_TIMEOUT_SEC = 30 * 60
    supervisor_start = time.time()

    while processes:
        if time.time() - supervisor_start > SUPERVISOR_TIMEOUT_SEC:
            log.error(f"  Supervisor timeout ({SUPERVISOR_TIMEOUT_SEC/60:.0f} min) - "
                      f"{len(processes)} worker(s) never confirmed exit "
                      f"(workers {sorted(processes.keys())}). Force-terminating.")
            for w_id, p in list(processes.items()):
                try:
                    p.terminate()
                    p.join(timeout=10)
                except Exception as e:
                    log.error(f"  Could not terminate worker {w_id}: {e}")
                del processes[w_id]
                log.error(f"  Worker {w_id} force-terminated after timeout - "
                          f"requeuing its claimed book, if any")
                orphaned = wq.requeue_claimed(w_id)
                for orphan_book in orphaned:
                    ident = orphan_book.get("Identifier", "")
                    quarantined = record_ocr_orphan(ident)
                    if quarantined:
                        log.error(f"  [{ident}] orphaned {MAX_OCR_ORPHAN_ATTEMPTS}x - "
                                  f"quarantining, will not retry this run")
                        wq.remove_from_ready(orphan_book)
                    else:
                        log.warning(f"  [{ident}] requeued after forced termination, "
                                    f"another worker will retry it")
            break

        time.sleep(5)
        for w_id in list(processes.keys()):
            p = processes[w_id]
            if p.is_alive():
                continue
            del processes[w_id]
            if p.exitcode == 0:
                log.info(f"  Worker {w_id} exited cleanly")
                continue

            log.error(f"  Worker {w_id} died (exitcode {p.exitcode}) - "
                      f"requeuing its claimed book, if any")
            orphaned = wq.requeue_claimed(w_id)
            for orphan_book in orphaned:
                ident = orphan_book.get("Identifier", "")
                quarantined = record_ocr_orphan(ident)
                if quarantined:
                    log.error(f"  [{ident}] orphaned by a dying worker "
                              f"{MAX_OCR_ORPHAN_ATTEMPTS}x - quarantining, "
                              f"will not retry this run")
                    wq.remove_from_ready(orphan_book)
                else:
                    log.warning(f"  [{ident}] requeued after worker death, "
                                f"another worker will retry it")

            # Respawn a replacement so the rest of the batch keeps its
            # parallelism, but only if there's still work coming/pending.
            if not os.path.exists(downloads_done_flag) or wq.ready_count() > 0:
                gpu_id = w_id // WORKERS_PER_GPU
                log.info(f"  Respawning worker {w_id} (GPU{gpu_id})")
                p2 = Process(target=gpu_worker_persistent,
                             args=(gpu_id, w_id, done, downloads_done_flag))
                p2.start()
                processes[w_id] = p2

    # ── Aggregate every persistent worker's confirmed-done sidecar ──
    actually_done = set()
    for w_id in range(TOTAL_WORKERS):
        sidecar = os.path.join(OUTPUT_DIR, f"stream_part_{w_id}_done_ids.json")
        if os.path.exists(sidecar):
            try:
                with open(sidecar, encoding="utf-8") as sf:
                    actually_done.update(json.load(sf))
            except Exception:
                log.error(f"  Could not read {sidecar} — its books stay unmarked")
            os.remove(sidecar)

    if os.path.exists(JSONL_OUTPUT):
        os.remove(JSONL_OUTPUT)
    records = 0
    with open(JSONL_OUTPUT, "w", encoding="utf-8") as out:
        for w_id in range(TOTAL_WORKERS):
            part = os.path.join(OUTPUT_DIR, f"stream_part_{w_id}.jsonl")
            if os.path.exists(part):
                with open(part, encoding="utf-8") as f:
                    lines = f.readlines()
                    out.writelines(lines)
                    records += len(lines)
                os.remove(part)

    log.info(f"  Streaming batch complete - {records} JSONL records, "
             f"{len(actually_done)}/{len(batch)} books confirmed done")

    saved = save_to_network(batch_num)
    if saved:
        purge_pages(downloaded_ok)
    else:
        log.error("  Network save failed - not purging local images, "
                   "they'll be reused on retry")
    return saved, actually_done


# ══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════
def run_pipeline():
    log.info("=" * 65)
    log.info("URDU OCR PIPELINE — Rolling page-aware batches")
    log.info(f"Max pages/batch : {MAX_PAGES_PER_BATCH:,}")
    log.info(f"Workers         : {TOTAL_WORKERS} ({WORKERS_PER_GPU}/GPU x {GPU_COUNT} GPUs)")
    log.info(f"Network         : {NETWORK_DEST}")
    log.info("=" * 65)

    if not verify_network():
        log.error("Fix network and retry.")
        return

    done, batch_num = load_checkpoint()

    # ══ PHASE 1: OCR books already on disk ═══════════════════
    # Reads m3_queue_pc0.csv — your 149 already-downloaded books
    # ══ PHASE 1: OCR books already on disk ═══════════════════
    already_on_disk = []
    if os.path.exists(QUEUE_CSV_PART):
        with open(QUEUE_CSV_PART, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        already_on_disk = [
            r for r in rows
            if int(r.get("Pages_Downloaded", 0)) > 0
            and r.get("Identifier", "") not in done
            and os.path.isdir(r.get("Book_Dir", ""))  # ← ONLY if dir EXISTS
        ]
        log.info(f"Phase 1: {len(already_on_disk)} books actually on disk")
    if already_on_disk:
        batches = build_batches(already_on_disk)
        log.info(f"  -> {len(batches)} OCR batches")

        for batch in batches:
            batch_num += 1
            total_pages = sum(int(b.get("Pages_Downloaded", 0)) for b in batch)
            log.info(f"\n--- BATCH {batch_num} | "
                     f"{len(batch)} books | {total_pages:,} pages ---")

            t = time.time()
            saved, actually_done = run_ocr_batch(batch, done, batch_num)

            if not saved:
                log.error("Network save failed — stopping")
                log.error("Fix network and rerun — these books will retry")
                done.update(actually_done)
                save_checkpoint(done, batch_num)
                return

            purge_pages(batch)

            skipped = len(batch) - len(actually_done)
            if skipped:
                log.warning(f"  {skipped} book(s) in this batch did not "
                            f"complete OCR — left unmarked, will retry next run")
            done.update(actually_done)
            save_checkpoint(done, batch_num)

            log.info(f"Batch {batch_num} done in "
                     f"{(time.time()-t)/60:.1f} min | "
                     f"Total done: {len(done)}")

    # ══ PHASE 2: Download + OCR remaining books ═══════════════
    if not os.path.exists(FILTERED_CSV):
        log.info("No filtered CSV — Phase 2 skipped")
        return

    with open(FILTERED_CSV, encoding="utf-8") as f:
        remaining = [
            r for r in csv.DictReader(f)
            if r.get("Status") in ALLOWED_STATUSES
            and r.get("Identifier", "") not in done
        ]

    log.info(f"\nPhase 2: {len(remaining)} books still to download + OCR")

    if not remaining:
        log.info("All books done.")
        return

    # Estimate pages for batching before download
    for book in remaining:
        if not book.get("Pages_Downloaded"):
            book["Pages_Downloaded"] = str(DEFAULT_PAGES_EST)

    batches    = build_batches(remaining)
    t_pipeline = time.time()
    log.info(f"Split into {len(batches)} download batches")

    for i, batch in enumerate(batches):
        batch_num += 1
        log.info(f"\n{'='*65}")
        log.info(f"BATCH {batch_num} | {len(batch)} books to download")
        log.info(f"Progress: {len(done)} total done")
        log.info(f"{'='*65}")

        t_batch = time.time()

        if USE_STREAMING_PIPELINE:
            # Phase 3: download and OCR run concurrently within this batch
            # via persistent workers pulling from a filesystem queue - see
            # run_pipeline_streaming_batch for the full download/OCR/
            # checkpoint/purge sequence (same contract as the else branch).
            log.info(f"[1-2/4] Streaming download+OCR for {len(batch)} books "
                      f"({TOTAL_WORKERS} persistent workers)...")
            saved, actually_done = run_pipeline_streaming_batch(batch, done, batch_num)

            if not saved:
                log.error(f"Batch {batch_num} network save failed — stopping")
                log.error("Fix network and rerun — these books will retry")
                done.update(actually_done)
                save_checkpoint(done, batch_num)
                break

            skipped = len(batch) - len(actually_done)
            if skipped:
                log.warning(f"  {skipped} book(s) did not complete this batch "
                            f"(download failed, OCR failed, or quarantined) — "
                            f"left unmarked, will retry next run unless quarantined")
            done.update(actually_done)
            save_checkpoint(done, batch_num)

        else:
            # Step 1 — Download
            log.info(f"[1/4] Downloading {len(batch)} books...")
            from module3_downloader import download_book

            queue_rows = []
            with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
                futures = {
                    pool.submit(download_book, b["Identifier"]): b
                    for b in batch
                }
                for future in as_completed(futures):
                    book = futures[future]
                    try:
                        result = future.result()
                    except Exception as e:
                        log.error(f"Download crashed {book['Identifier']}: {e}")
                        result = {
                            "identifier" : book["Identifier"],
                            "downloaded" : 0,
                            "failed"     : 1,
                            "book_dir"   : os.path.join(
                                DOWNLOAD_DIR, book["Identifier"]),
                        }

                    dl_status = (
                        "Complete" if result["failed"] == 0
                                      and result["downloaded"] > 0
                        else "Partial" if result["downloaded"] > 0
                        else "Failed"
                    )
                    queue_rows.append({
                        **book,
                        "Pages_Downloaded": result["downloaded"],
                        "Pages_Failed"    : result.get("failed", 0),
                        "Book_Dir"        : result["book_dir"],
                        "Download_Status" : dl_status,
                    })
                    log.info(f"  {book['Identifier'][:45]:<45} "
                             f"{dl_status} ({result['downloaded']} pages)")

            books_with_pages = [
                r for r in queue_rows
                if int(r.get("Pages_Downloaded", 0)) > 0
            ]
            log.info(f"  {len(books_with_pages)}/{len(batch)} books have pages")

            if not books_with_pages:
                log.warning(f"Batch {batch_num}: no pages — skipping OCR, "
                            f"leaving books unmarked so they retry next run")
                save_checkpoint(done, batch_num)
                continue

            # Step 2 — OCR
            log.info(f"[2/4] OCR on {len(books_with_pages)} books...")
            saved, actually_done = run_ocr_batch(books_with_pages, done, batch_num)

            if not saved:
                log.error(f"Batch {batch_num} network save failed — stopping")
                log.error("Fix network and rerun — these books will retry")
                done.update(actually_done)
                save_checkpoint(done, batch_num)
                break

            # Step 3 — Purge
            log.info(f"[3/4] Purging local images...")
            purge_pages(books_with_pages)

            # Step 4 — Checkpoint
            # Only mark books that both downloaded AND were confirmed OCR'd
            # (via each worker's sidecar report) as done. Books that failed to
            # download, or whose worker crashed/failed mid-OCR, are left
            # unmarked so they retry on the next run instead of being silently
            # blacklisted forever.
            never_downloaded = len(batch) - len(books_with_pages)
            ocr_failed = len(books_with_pages) - len(actually_done)
            if never_downloaded:
                log.warning(f"  {never_downloaded} book(s) failed download this "
                            f"batch — left unmarked, will retry next run")
            if ocr_failed:
                log.warning(f"  {ocr_failed} book(s) failed OCR this batch — "
                            f"left unmarked, will retry next run")
            done.update(actually_done)
            save_checkpoint(done, batch_num)

        elapsed   = (time.time() - t_batch) / 60
        remaining_batches = len(batches) - i - 1
        eta       = (elapsed * remaining_batches) / 60
        log.info(f"Batch {batch_num} done in {elapsed:.1f} min | "
                 f"Done: {len(done)} | ETA: {eta:.1f}h")

    total_h = (time.time() - t_pipeline) / 3600
    log.info(f"\nPipeline complete — {len(done)} books in {total_h:.2f}h")
    log.info(f"Data at: {NETWORK_DEST}")


# ── Module runners ─────────────────────────────────────────────
def run_module1(max_books=None):
    from module1_harvest import run_harvest
    log.info("MODULE 1: Metadata Harvest")
    run_harvest(max_books=max_books)


def run_module2(max_books=None):
    from module2_prescreen import run_prescreen
    log.info("MODULE 2: Language Pre-Screen")
    run_prescreen(max_books=max_books)


# ── Entry point ────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prototype", "full"], default="full")
    parser.add_argument(
        "--start-from",
        choices=["module1", "module2", "ocr"],
        default="ocr",
        help="ocr = skip to OCR using already-downloaded books"
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.mode == "prototype":
        log.info("=== PROTOTYPE MODE ===")
    else:
        log.info("=== FULL MODE: all books ===")

    t0    = time.time()
    start = args.start_from

    if start == "module1":
        max_books = None if args.mode == "full" else 20
        run_module1(max_books=max_books)

    if start in ("module1", "module2"):
        max_books = None if args.mode == "full" else 20
        run_module2(max_books=max_books)

    run_pipeline()

    log.info(f"Total time: {(time.time()-t0)/3600:.2f} hours")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.error("Pipeline stopped manually (Ctrl+C / KeyboardInterrupt).")
        raise
    except SystemExit:
        raise
    except Exception:
        log.error(f"FATAL — pipeline crashed with an uncaught exception\n"
                   f"{traceback.format_exc()}")
        raise