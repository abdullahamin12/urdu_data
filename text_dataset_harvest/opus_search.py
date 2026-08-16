# =============================================================================
# opus_search.py — OPUS (opus.nlpl.eu) monolingual Urdu corpus discovery
#
# OPUS aggregates parallel/monolingual corpora from many sources (web
# crawls, subtitles, UN docs, software localization, etc). Public REST
# API, no auth needed, corpora are plain gzip-compressed text served
# directly - no rate limit games required, just be a reasonable citizen
# about download size per corpus.
# =============================================================================
import gzip
import io
import logging

import requests

log = logging.getLogger("harvest.opus")

OPUS_API = "https://opus.nlpl.eu/opusapi/"
MAX_DECOMPRESSED_BYTES_PER_CORPUS = 2 * 1024 * 1024 * 1024  # 2GB cap/corpus


def list_urdu_corpora():
    """Returns one entry per distinct monolingual Urdu corpus (the plain
    .txt.gz variant only - each corpus is also listed as .tok.gz, which
    we skip since it's a tokenized duplicate of the same content)."""
    r = requests.get(OPUS_API, params={
        "source": "ur", "preprocessing": "mono", "version": "latest",
    }, timeout=30)
    r.raise_for_status()
    data = r.json().get("corpora", [])

    seen = set()
    out = []
    for entry in data:
        url = entry.get("url", "")
        if not url.endswith(".txt.gz"):
            continue
        key = (entry.get("corpus"), entry.get("version"))
        if key in seen:
            continue
        seen.add(key)
        out.append(entry)
    return out


def stream_corpus_lines(entry: dict):
    """Streams + decompresses an OPUS corpus without ever writing the
    compressed file to disk, yielding decoded text lines. Capped at
    MAX_DECOMPRESSED_BYTES_PER_CORPUS so one huge web-crawl corpus can't
    consume unbounded time/memory."""
    url = entry["url"]
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()

    total_bytes = 0
    with gzip.GzipFile(fileobj=r.raw) as gz:
        wrapper = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
        for line in wrapper:
            total_bytes += len(line)
            yield line
            if total_bytes > MAX_DECOMPRESSED_BYTES_PER_CORPUS:
                log.warning(
                    f"  [{entry.get('corpus')}] hit "
                    f"{MAX_DECOMPRESSED_BYTES_PER_CORPUS/1e9:.1f}GB cap, "
                    f"stopping this corpus early"
                )
                break
