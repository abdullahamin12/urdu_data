# =============================================================================
# text_filter.py — Urdu-script extraction and cleaning
#
# Per-line strategy: a line must already be Urdu-dense (checked against the
# ORIGINAL text) to be worth keeping at all - this avoids keeping stray
# fragments from lines that were 99% English with one incidental Urdu word.
# Lines that pass then have every non-Urdu, non-whitespace character
# stripped (HTML tags, markdown syntax, English text, punctuation noise).
# =============================================================================
import re

from config import URDU_CHAR_RANGES, MIN_URDU_RATIO, MIN_LINE_CHARS

_URDU_CHAR_RE   = re.compile(f'[{URDU_CHAR_RANGES}]')
_KEEP_RE        = re.compile(f'[^{URDU_CHAR_RANGES}\\s]')
_HTML_TAG_RE    = re.compile(r'<[^>]+>')
_WHITESPACE_RE  = re.compile(r'\s+')


def urdu_ratio(text: str) -> float:
    if not text:
        return 0.0
    urdu_chars = len(_URDU_CHAR_RE.findall(text))
    return urdu_chars / max(len(text), 1)


def strip_non_urdu(text: str) -> str:
    text = _HTML_TAG_RE.sub(' ', text)
    text = _KEEP_RE.sub('', text)
    text = _WHITESPACE_RE.sub(' ', text).strip()
    return text


def extract_urdu_lines(raw_text: str) -> list:
    """Returns a list of cleaned, Urdu-only lines extracted from raw_text."""
    kept = []
    for line in raw_text.splitlines():
        if urdu_ratio(line) < MIN_URDU_RATIO:
            continue
        cleaned = strip_non_urdu(line)
        if len(cleaned) < MIN_LINE_CHARS:
            continue
        kept.append(cleaned)
    return kept
