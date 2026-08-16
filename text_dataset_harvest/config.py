import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

GITHUB_TOKEN      = os.environ.get("GITHUB_TOKEN", "")
HF_TOKEN          = os.environ.get("HF_TOKEN", "")
KAGGLE_API_TOKEN  = os.environ.get("KAGGLE_API_TOKEN", "")

# ── Paths ─────────────────────────────────────────────────────
STATE_DIR       = os.path.join(BASE_DIR, "state")
STAGING_DIR     = os.path.join(BASE_DIR, "staging")
MANIFEST_FILE   = os.path.join(BASE_DIR, "sources_manifest.md")
ERROR_LOG_FILE  = os.path.join(BASE_DIR, "error_log.txt")
LOG_FILE        = os.path.join(BASE_DIR, "harvest.log")
CHECKPOINT_FILE = os.path.join(STATE_DIR, "checkpoint.json")

NETWORK_DEST = r"\\10.3.16.100\abdullahamin\Urdu_Text_Datasets"

# ── Search targets ────────────────────────────────────────────
GITHUB_KEYWORDS = [
    "Urdu corpus", "Urdu dataset", "Urdu poetry", "Urdu news", "Urdu text",
    "Urdu NLP", "Urdu language dataset", "Urdu speech corpus",
]
HF_LANGUAGE_CODE = "ur"
# The generic language:ur search caps at HF_MAX_DATASETS_PER_SWEEP results
# with no relevance/size ranking, so it can bury the handful of massive
# web-crawl mega-corpora among thousands of tiny "ur"-tagged datasets.
# Confirmed missing from a real sweep despite being properly tagged -
# force-target these explicitly so they're never skipped by search luck.
HF_PRIORITY_DATASETS = [
    "uonlp/CulturaX",
    "allenai/MADLAD-400",
    "cc100",
    "statmt/cc100",
    "oscar-corpus/OSCAR-2301",
    "oscar-corpus/OSCAR-2201",
    "HuggingFaceFW/fineweb-2",
    "facebook/flores",
    "csebuetnlp/xlsum",
    "allenai/c4",
]
HF_PRIORITY_MAX_ROWS = 20_000_000   # these are the whole point - don't cap
                                     # them at the small default row limit

ALLOWED_EXTENSIONS = {".txt", ".csv", ".json", ".md", ".jsonl", ".tsv"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024   # skip individual files bigger than this
MAX_FILES_PER_REPO  = 300                # cap per repo so one huge monorepo can't stall everything else

GITHUB_MAX_REPOS_PER_KEYWORD = 100       # per keyword per sweep
HF_MAX_DATASETS_PER_SWEEP    = 500

SWEEP_INTERVAL_SECONDS = 6 * 3600        # re-sweep every 6h to catch newly published datasets

# ── Text filtering ────────────────────────────────────────────
# Keep only Urdu-script characters (+ whitespace); strip everything else
# (HTML, markdown syntax, English text, structural noise).
URDU_CHAR_RANGES = r'\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF'
MIN_URDU_RATIO   = 0.3    # a line must be at least this Urdu-script-dense (of ORIGINAL chars) to be worth keeping
MIN_LINE_CHARS   = 3      # after stripping, drop fragments shorter than this

# ── Backoff ───────────────────────────────────────────────────
MAX_RETRIES        = 6
BASE_BACKOFF_SEC    = 5
MAX_BACKOFF_SEC     = 900

os.makedirs(STATE_DIR, exist_ok=True)
os.makedirs(STAGING_DIR, exist_ok=True)
