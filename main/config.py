import os
import torch

# ── PC Identity ────────────────────────────────────────────────
PC_ID    = int(os.environ.get("PIPELINE_PC_ID",    "0"))
PC_COUNT = int(os.environ.get("PIPELINE_PC_COUNT", "1"))

# ── Hardware ───────────────────────────────────────────────────
DEVICE            = "cuda:0"
USE_FP16          = True
WORKERS_PER_GPU   = 6
GPU_COUNT         = torch.cuda.device_count()
TOTAL_WORKERS     = WORKERS_PER_GPU * GPU_COUNT
YOLO_BATCH_SIZE   = 16
UTRNET_BATCH_SIZE = 64
NUM_WORKERS       = 8

# Batched OCR inference (UTRNetEngine.ocr_book_batched) vs the original
# one-image/one-crop-at-a-time path (UTRNetEngine.ocr_book). Measured on a
# real 150-page sample: ~3.4x faster (153s vs ~520s), but batched YOLO
# detection is not perfectly batch-invariant (floating-point/kernel-
# selection differences under CUDA batching, not a bug) - about 2-3
# percentage points more output divergence than the model's own existing
# per-call noise floor (its recognition dropout never checks .eval() and
# was already non-deterministic before this). Defaulting to on since the
# corpus already goes through language-confidence filtering downstream
# and tolerates OCR noise; set False to use the original path if accuracy
# matters more than throughput for a given run.
USE_BATCHED_OCR = True

# Phase 3: run download and OCR concurrently within each batch (persistent
# GPU workers pulling from a filesystem work queue as each book finishes
# downloading) instead of waiting for the WHOLE batch to finish
# downloading before any OCR starts. Higher-risk than the flags above -
# touches worker lifecycle and crash recovery, not just OCR internals -
# so it defaults to OFF. The download backoff/pre-check (Phase 1) and the
# MAX_BOOKS_PER_BATCH cap already recover most GPU idle time on their own;
# enable this only if idle time is still a problem after those land on a
# real restart. See main/work_queue.py and run_pipeline_streaming_batch().
USE_STREAMING_PIPELINE = True

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
FASTTEXT_MODEL = os.path.join(BASE_DIR, "urdu_english_lid_v1.bin")
OUTPUT_DIR     = os.path.join(BASE_DIR, "pipeline_output")
LOG_FILE       = os.path.join(BASE_DIR, "pipeline.log")
DOWNLOAD_DIR   = os.path.join(BASE_DIR, "downloaded_pages")
JSONL_OUTPUT   = os.path.join(OUTPUT_DIR, "urdu_dataset.jsonl")

# CSVs
RAW_CSV        = os.path.join(OUTPUT_DIR, "m1_books_raw.csv")
FILTERED_CSV   = os.path.join(OUTPUT_DIR, "m2_books_filtered.csv")
QUEUE_CSV_PART = os.path.join(OUTPUT_DIR, f"m3_queue_pc{PC_ID}.csv")
QUEUE_CSV      = os.path.join(OUTPUT_DIR, "m3_download_queue.csv")

# ── Network Share ──────────────────────────────────────────────
NETWORK_DEST = r"\\10.3.16.100\abdullahamin\Urdu_Dataset_Chunks"

# ── Internet Archive ───────────────────────────────────────────
IA_SEARCH_URL    = "https://archive.org/advancedsearch.php"
IA_SEARCH_QUERY  = "(subject:urdu OR language:urdu) AND mediatype:texts"
IA_MAX_BOOKS     = 100_000
IA_ROWS_PER_PAGE = 200
IA_TIMEOUT       = (10, 30)
IA_RETRIES       = 3
IA_CHUNK_BYTES   = 100_000

# ── Language Thresholds ────────────────────────────────────────
BOOK_URDU_MIN   = 0.40
BOOK_REVIEW_MIN = 0.05
BLOCK_URDU_MIN  = 0.45
BLOCK_MIN_CHARS = 10
FT_URDU_LABEL   = "__label__ur"

# ── UTRNet ─────────────────────────────────────────────────────
UTRNET_DETECT_CONF = 0.25
UTRNET_IMG_H       = 64

# ── Downloader ─────────────────────────────────────────────────
DOWNLOAD_WORKERS   = int(os.environ.get("DOWNLOAD_WORKERS",  "10"))
PAGE_SLICE_THREADS = int(os.environ.get("PAGE_SLICE_THREADS", "6"))

# ── Batch settings (NEW) ───────────────────────────────────────
MAX_PAGES_PER_BATCH = 50_000
DEFAULT_PAGES_EST   = 300
# Caps how many books a single download-then-OCR batch can contain,
# independent of the page cap above. Without this, one batch can end up
# with dozens of books whose downloads must ALL finish (including any
# stuck in a 30-min timeout) before OCR starts on any of them, leaving
# every GPU idle for the whole stall. TOTAL_WORKERS is computed below
# this line, so it's applied where used (run.py's build_batches call).
MAX_BOOKS_PER_BATCH = 3 * WORKERS_PER_GPU * GPU_COUNT

# ── Derived ────────────────────────────────────────────────────
BOOKS_PER_GPU = IA_MAX_BOOKS // max(GPU_COUNT, 1)