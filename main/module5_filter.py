from typing import Optional, List, Dict, Set,Tuple
# =============================================================================
# module5_filter_and_write.py — Block-level language filter + JSONL writer
# Input : OCR results (dict from Module 4) + book metadata
# Output: urdu_dataset.jsonl
#
# This is the KEY module that solves the mixed-language problem.
# Language detection happens at the TEXT BLOCK level AFTER OCR —
# not at the book level. This preserves Urdu+Arabic content while
# dropping English headers, captions, footnotes cleanly.
# =============================================================================

import os
import json
import logging
import fasttext
from config import (
    FASTTEXT_MODEL, JSONL_OUTPUT, OUTPUT_DIR, LOG_FILE,
    BLOCK_URDU_MIN, BLOCK_MIN_CHARS, FT_URDU_LABEL
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [M5] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a",encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ── FastText singleton ────────────────────────────────────────────────────────
_ft_model = None

def get_ft_model():
    global _ft_model
    if _ft_model is None:
        _ft_model = fasttext.load_model(FASTTEXT_MODEL)
    return _ft_model


# ── Block-level language scoring ──────────────────────────────────────────────
def score_block(text: str) -> dict:
    """
    Binary classifier: __label__ur vs __label__en.
    Short fragments (numbers, dates, page numbers) are kept without scoring —
    they carry no language signal but are needed for coherent text.
    Arabic/Persian score high on __label__ur by design (shared script).
    """
    if len(text.strip()) < BLOCK_MIN_CHARS:
        return {"urdu": 1.0, "keep": True, "reason": "too_short_skip_check"}

    model  = get_ft_model()
    clean  = " ".join(text.split())
    labels, scores = model.predict(clean, k=2)
    lang_map = {lbl: float(sc) for lbl, sc in zip(labels, scores)}

    ur = round(lang_map.get(FT_URDU_LABEL, 0.0), 4)

    if ur >= BLOCK_URDU_MIN:
        return {"urdu": ur, "keep": True,  "reason": "urdu_confident"}
    else:
        return {"urdu": ur, "keep": False, "reason": "non_urdu_english"}

def filter_blocks(blocks: List[str]) -> Tuple[List[str], dict]:
    """
    Filter a list of text blocks, keeping only clean Urdu/Arabic content.

    Returns:
        kept_blocks: list of filtered text strings
        stats: {kept, dropped, avg_urdu_conf}
    """
    kept, dropped, ur_confs = [], 0, []

    for block in blocks:
        # STEP 1: Clean invisible characters first
        cleaned_block = clean_text(block)
        
        # STEP 2: Check for garbled AI hallucinations
        if is_garbled(cleaned_block):
            dropped += 1
            log.debug(f"  Dropped [garbled_noise]: {cleaned_block[:50]}")
            continue
            
        # STEP 3: Check Language (English vs Urdu)
        result = score_block(cleaned_block)
        if result["keep"]:
            kept.append(cleaned_block)
            ur_confs.append(result["urdu"])
        else:
            dropped += 1
            log.debug(f"  Dropped [{result['reason']}]: {cleaned_block[:50]}")

    avg_urdu = round(sum(ur_confs) / len(ur_confs), 4) if ur_confs else 0.0
    return kept, {"kept": len(kept), "dropped": dropped, "avg_urdu_conf": avg_urdu}


# ── JSONL writer ──────────────────────────────────────────────────────────────
def write_jsonl_record(
    book_meta : dict,
    page_num  : int,
    blocks    : List[str],
    stats     : dict,
    file_handle
) -> bool:
    """
    Write one page record to the JSONL file.
    Returns True if written, False if page was empty after filtering.
    """
    full_text = "\n".join(blocks).strip()
    if not full_text:
        return False

    record = {
        "book_id"    : book_meta.get("Identifier", ""),
        "title"      : book_meta.get("Title", ""),
        "author"     : book_meta.get("Author", ""),
        "year"       : book_meta.get("Year", ""),
        "page_num"   : page_num,
        "text"       : full_text,
        "urdu_conf"  : stats.get("avg_urdu_conf", 0.0),
        "blocks_kept": stats.get("kept", 0),
        "blocks_dropped": stats.get("dropped", 0),
    }
    file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


# ── Per-book processor ────────────────────────────────────────────────────────
def process_book(
    book_meta   : dict,
    ocr_results : dict,   # { page_num → list of text blocks }
    jsonl_handle
) -> dict:
    """
    Filter and write all pages for one book.

    Args:
        book_meta   : row from m3 CSV (has Identifier, Title, Author, Year)
        ocr_results : output from Module 4's ocr_book()
        jsonl_handle: open file handle to write JSONL records

    Returns:
        summary dict
    """
    book_id    = book_meta.get("Identifier", "unknown")
    pages_written = 0
    pages_empty   = 0
    total_kept    = 0
    total_dropped = 0

    for page_num, raw_blocks in sorted(ocr_results.items()):
        if not raw_blocks:
            pages_empty += 1
            continue

        kept_blocks, stats = filter_blocks(raw_blocks)
        total_kept    += stats["kept"]
        total_dropped += stats["dropped"]

        written = write_jsonl_record(
            book_meta, page_num, kept_blocks, stats, jsonl_handle
        )
        if written:
            pages_written += 1
        else:
            pages_empty += 1

    log.info(
        f"  {book_id:<45} pages={pages_written} "
        f"blocks kept={total_kept} dropped={total_dropped}"
    )

    return {
        "book_id"      : book_id,
        "pages_written": pages_written,
        "pages_empty"  : pages_empty,
        "blocks_kept"  : total_kept,
        "blocks_dropped": total_dropped,
    }


# ── Text quality checks ───────────────────────────────────────────────────────
def is_garbled(text: str) -> bool:
    """
    Heuristic check for obviously garbled OCR output.
    Returns True if the text looks like noise (too many special chars, etc.)
    """
    if len(text) < 5:
        return False

    # Count non-Arabic-script characters relative to total
    arabic_script_ranges = (
        ('\u0600', '\u06FF'),   # Arabic
        ('\u0750', '\u077F'),   # Arabic Supplement
        ('\uFB50', '\uFDFF'),   # Arabic Pres. Forms A
        ('\uFE70', '\uFEFF'),   # Arabic Pres. Forms B
    )
    arabic_count = sum(
        1 for ch in text
        if any(lo <= ch <= hi for lo, hi in arabic_script_ranges)
    )
    ratio = arabic_count / len(text)

    # If less than 20% of chars are Arabic script, likely garbled
    return ratio < 0.15   # was 0.20


def clean_text(text: str) -> str:
    """
    Light cleaning of OCR output — remove control characters,
    normalize spaces, but DO NOT remove Arabic diacritics (harakat).
    """
    import unicodedata
    # Remove control characters except newlines
    cleaned = "".join(
        ch for ch in text
        if not unicodedata.category(ch).startswith("C") or ch == "\n"
    )
    # Normalize multiple spaces
    lines = [" ".join(line.split()) for line in cleaned.split("\n")]
    return "\n".join(line for line in lines if line)


# ── Standalone usage ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Quick test with dummy data
    test_blocks = [
        "یہ ایک اردو جملہ ہے جو ٹیسٹ کے لیے ہے",          # Urdu → keep
        "This is an English caption that should be dropped.",  # English → drop
        "بسم اللہ الرحمن الرحیم",                             # Arabic → keep (combined)
        "Chapter 3: Introduction to the Text",                # English → drop
        "اردو ادب کی تاریخ بہت پرانی ہے",                   # Urdu → keep
    ]

    kept, stats = filter_blocks(test_blocks)
    print(f"Kept {stats['kept']}/{len(test_blocks)} blocks")
    for b in kept:
        print(f"  ✓ {b[:60]}")