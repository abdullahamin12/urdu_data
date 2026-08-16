import argparse
import csv
import json
import logging
import os
import time
import requests
 
from config import (
    OUTPUT_DIR, RAW_CSV, LOG_FILE,
    IA_SEARCH_URL, IA_TIMEOUT, IA_RETRIES, IA_ROWS_PER_PAGE
)
 
# ── Harvest config ────────────────────────────────────────────────────────────
CHECKPOINT   = os.path.join(OUTPUT_DIR, "m1_checkpoint.json")
POLITE_DELAY = 0.3   # seconds between page requests — polite to IA
 
# Multiple queries to maximise book discovery across different metadata fields.
# Duplicates are deduped by identifier so overlap is fine.
SEARCH_QUERIES = [
    '(language:"urdu" OR language:"Urdu" OR language:"ur") AND mediatype:texts',
    '(subject:"urdu" OR subject:"Urdu literature" OR subject:"اردو" OR subject:"Urdu poetry") AND mediatype:texts',
    '(creator:"Maktaba" OR creator:"Sang-e-Meel" OR publisher:"Ferozesons" OR publisher:"Nawal Kishore") AND mediatype:texts',
    '(subject:"Urdu novel" OR subject:"Urdu fiction" OR subject:"Urdu drama" OR subject:"Urdu afsana") AND mediatype:texts',
    '(subject:"Iqbal" OR subject:"Ghalib" OR subject:"Mir Taqi Mir" OR subject:"Faiz") AND (language:"urdu" OR language:"Urdu") AND mediatype:texts',
    '(subject:"Tareekh" OR subject:"Urdu History" OR subject:"Tafseer" OR subject:"Hadith Urdu") AND mediatype:texts',
]
 
CSV_HEADERS = [
    "Identifier", "Title", "Author", "Year", "Language", "Subject",
    "Publisher", "Description", "Filesize_Bytes", "Has_DJVU",
    "IA_URL", "Query_Source",
]
 
# ── Logging ───────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [M1] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)
 
 
# ── Checkpoint ────────────────────────────────────────────────────────────────
def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT):
        try:
            with open(CHECKPOINT, encoding="utf-8") as f:
                data = json.load(f)
                data["seen_ids"] = set(data.get("seen_ids", []))
                return data
        except Exception:
            pass
    return {"seen_ids": set(), "query_progress": {}}
 
 
def save_checkpoint(state: dict):
    with open(CHECKPOINT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seen_ids"      : list(state["seen_ids"]),
                "query_progress": state["query_progress"],
            },
            f, ensure_ascii=False, indent=2
        )
 
 
# ── IA API helpers ────────────────────────────────────────────────────────────
def fetch_search_page(query: str, start: int, rows: int) -> list:
    fields = [
        "identifier", "title", "creator", "date", "language",
        "subject", "publisher", "description", "item_size",
    ]
    params = (
        [("q", query), ("rows", rows), ("start", start),
         ("output", "json"), ("sort[]", "downloads desc")]
        + [("fl[]", f) for f in fields]
    )
    for attempt in range(IA_RETRIES):
        try:
            r = requests.get(IA_SEARCH_URL, params=params, timeout=IA_TIMEOUT)
            r.raise_for_status()
            return r.json().get("response", {}).get("docs", [])
        except Exception as e:
            log.warning(f"Page fetch attempt {attempt+1} failed: {e}")
            time.sleep(2 ** attempt)
    return []
 
 
def get_total_results(query: str) -> int:
    try:
        r = requests.get(
            IA_SEARCH_URL,
            params=[("q", query), ("rows", 0), ("output", "json")],
            timeout=IA_TIMEOUT,
        )
        return r.json().get("response", {}).get("numFound", 0)
    except Exception:
        return 0
 
 
def parse_doc(doc: dict, query_label: str) -> dict:
    def get(key: str, fallback: str = "Unknown") -> str:
        val = doc.get(key, fallback)
        if not val:
            return fallback
        if isinstance(val, list):
            val = " | ".join(str(v).strip() for v in val if v)
        return str(val).strip()[:400]
 
    ident = get("identifier", "")
    return {
        "Identifier"    : ident,
        "Title"         : get("title"),
        "Author"        : get("creator"),
        "Year"          : get("date", ""),
        "Language"      : get("language"),
        "Subject"       : get("subject", ""),
        "Publisher"     : get("publisher", ""),
        "Description"   : get("description", "")[:300],
        "Filesize_Bytes": get("item_size", "500000"),
        # Has_DJVU is checked properly in Module 2 via byte-range fetch.
        # Setting Y here avoids a slow per-book HTTP call in Module 1.
        "Has_DJVU"      : "Y",
        "IA_URL"        : f"https://archive.org/details/{ident}",
        "Query_Source"  : query_label,
    }
 
 
# ── Main Harvest ──────────────────────────────────────────────────────────────
def run_harvest(max_books: int = None, resume: bool = True):
    target_display = f"{max_books:,}" if max_books is not None else "All Available"
 
    log.info("=" * 60)
    log.info(f"MODULE 1 — Metadata Harvest — Target: {target_display}")
    log.info("=" * 60)
 
    state          = load_checkpoint() if resume else {"seen_ids": set(), "query_progress": {}}
    seen_ids       = state["seen_ids"]
    query_progress = state["query_progress"]
    total_written  = len(seen_ids)
 
    log.info(f"Checkpoint: {total_written:,} books already harvested")
 
    csv_mode     = "a" if resume and os.path.exists(RAW_CSV) else "w"
    write_header = csv_mode == "w"
 
    with open(RAW_CSV, csv_mode, encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_HEADERS)
        if write_header:
            writer.writeheader()
 
        for q_idx, query in enumerate(SEARCH_QUERIES):
            q_label = f"query_{q_idx}"
            q_start = query_progress.get(q_label, 0)
            q_total = get_total_results(query)
 
            log.info(f"\nQuery {q_idx+1}/{len(SEARCH_QUERIES)}: {q_total:,} results")
            log.info(f"  Resuming from position {q_start:,}")
 
            start             = q_start
            consecutive_empty = 0
 
            while max_books is None or total_written < max_books:
                docs = fetch_search_page(query, start, IA_ROWS_PER_PAGE)
 
                if not docs:
                    consecutive_empty += 1
                    if consecutive_empty >= 3:
                        break
                    time.sleep(2)
                    continue
 
                consecutive_empty = 0
                new_this_page     = 0
 
                for doc in docs:
                    if max_books is not None and total_written >= max_books:
                        break
 
                    ident = doc.get("identifier", "").strip()
                    if not ident or ident in seen_ids:
                        continue
 
                    row = parse_doc(doc, q_label)
                    writer.writerow(row)
                    csv_file.flush()
 
                    seen_ids.add(ident)
                    total_written += 1
                    new_this_page += 1
 
                start += len(docs)
                query_progress[q_label] = start
                state["seen_ids"]       = seen_ids
                state["query_progress"] = query_progress
                save_checkpoint(state)
 
                max_str = f"{max_books:,}" if max_books is not None else "∞"
                log.info(
                    f"  [{q_label}] pos={start:<7,} new={new_this_page:<4} "
                    f"total={total_written:>7,} / {max_str}"
                )
                time.sleep(POLITE_DELAY)
 
            if max_books is not None and total_written >= max_books:
                log.info(f"Target of {max_books:,} reached.")
                break
 
    log.info("\n" + "=" * 60)
    log.info(f"Harvest complete — {total_written:,} unique books")
    log.info(f"Output: {RAW_CSV}")
    log.info("=" * 60)
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()
    run_harvest(max_books=args.max, resume=args.resume)
 