# =============================================================================
# roman_urdu_filter.py — Roman (Latin-script) Urdu line extraction
#
# Roman Urdu can't be identified by Unicode script range (text_filter.py's
# approach) since it uses the same Latin alphabet as English. Instead this
# scores lines by density of distinctive Roman Urdu function words/markers
# - closed-class words (pronouns, common verbs, particles) that are
# frequent in Urdu speech but rare in general English prose. Imperfect
# (some false positives/negatives are inherent to this approach for any
# romanized language), but a well-established practical technique.
# =============================================================================
import re

# Common, distinctive Roman Urdu function words and high-frequency verbs/
# particles - deliberately closed-class/grammatical words rather than
# content words, since those are far less likely to coincidentally appear
# in genuine English prose.
ROMAN_URDU_MARKERS = {
    # NOTE: "the" (Roman Urdu "were") deliberately excluded - it collides
    # with English's single most common word and would false-positive on
    # nearly every English sentence with 2+ "the"s.
    "hai", "hain", "hoon", "hun", "ho", "tha", "thi", "thay",
    "nahi", "nahin", "nai", "kya", "kyun", "kyu", "kaisay", "kaise",
    "kahan", "kahaan", "kab", "kaun", "kis", "kisi", "kuch", "sab",
    "acha", "accha", "achha", "theek", "thik", "bohat", "bahut", "bhot",
    "zyada", "kam", "mein", "main", "hum", "tum", "aap", "unka",
    "uska", "iska", "unko", "usko", "isko", "mera", "mere", "meri",
    "tera", "tere", "teri", "hamara", "hamari", "apna", "apni",
    "kar", "karo", "karna", "karta", "karti", "karte", "kiya", "kia",
    "hoga", "hogi", "honge", "raha", "rahi", "rahe", "wala", "wali",
    "wale", "liye", "lye", "sath", "saath", "bhai", "yaar", "dost",
    "shukriya", "meherbani", "mehrbani", "khuda", "allah", "inshallah",
    "mashallah", "pyar", "pyaar", "muhabbat", "zindagi", "waqt",
    "jana", "jaana", "aana", "dena", "lena", "milna", "khana", "pani",
    "ghar", "log", "banda", "larki", "larka", "ladki", "ladka",
    "matlab", "lekin", "magar", "phir", "abhi", "ab", "yahan", "wahan",
    "koi", "kuchh", "sirf", "bas", "bilkul", "zaroor", "shayad",
    "agar", "warna", "chahiye", "chahta", "chahti", "milega", "milegi",
}

_WORD_RE = re.compile(r"[A-Za-z']+")

MIN_MARKER_HITS = 2
MIN_MARKER_RATIO = 0.12
MIN_WORDS = 4
MIN_LINE_CHARS = 8


def roman_urdu_score(line: str):
    """Returns (marker_hits, total_words). A line qualifies if it has at
    least MIN_MARKER_HITS marker words AND marker density >= MIN_MARKER_RATIO."""
    words = _WORD_RE.findall(line.lower())
    if len(words) < MIN_WORDS:
        return 0, len(words)
    hits = sum(1 for w in words if w in ROMAN_URDU_MARKERS)
    return hits, len(words)


def is_roman_urdu_line(line: str) -> bool:
    hits, total = roman_urdu_score(line)
    if total == 0:
        return False
    return hits >= MIN_MARKER_HITS and (hits / total) >= MIN_MARKER_RATIO


def extract_roman_urdu_lines(raw_text: str) -> list:
    kept = []
    for line in raw_text.splitlines():
        line = line.strip()
        if len(line) < MIN_LINE_CHARS:
            continue
        if is_roman_urdu_line(line):
            kept.append(re.sub(r"\s+", " ", line))
    return kept
