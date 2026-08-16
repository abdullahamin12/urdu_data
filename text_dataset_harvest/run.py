# =============================================================================
# run.py — Urdu text dataset harvest orchestrator
#
# Sweeps GitHub + Hugging Face for Urdu text sources, extracts/cleans Urdu
# text, and ships one .txt file per source to the network destination.
# Runs continuously: after a full sweep, sleeps then re-sweeps to pick up
# newly published datasets/repos, skipping sources already completed
# (checkpointed) unless their content actually changed.
# =============================================================================
import json
import logging
import os
import re
import shutil
import sys
import time
import traceback
from datetime import datetime

from config import (
    STATE_DIR, STAGING_DIR, MANIFEST_FILE, ERROR_LOG_FILE, LOG_FILE,
    CHECKPOINT_FILE, NETWORK_DEST, GITHUB_KEYWORDS, SWEEP_INTERVAL_SECONDS,
)

sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1, errors='replace')
sys.stderr = open(sys.stderr.fileno(), mode='w', encoding='utf-8', buffering=1, errors='replace')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("harvest.main")


DEFAULT_STATE = {"github_done": [], "hf_done": [], "opus_done": [], "kaggle_done": []}


# ── Checkpoint ────────────────────────────────────────────────
def load_checkpoint() -> dict:
    if not os.path.exists(CHECKPOINT_FILE):
        return dict(DEFAULT_STATE)
    try:
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            data = json.load(f)
            for k, v in DEFAULT_STATE.items():
                data.setdefault(k, list(v))
            return data
    except Exception:
        return dict(DEFAULT_STATE)


def save_checkpoint(state: dict):
    tmp = CHECKPOINT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, CHECKPOINT_FILE)


# ── Logging helpers ───────────────────────────────────────────
def log_error(source: str, err) -> None:
    line = f"{datetime.now().isoformat()}  {source}  {err}\n"
    with open(ERROR_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)
    log.error(f"{source}: {err}")


def log_manifest(source: str, kind: str, status: str, lines: int = 0, note: str = ""):
    if not os.path.exists(MANIFEST_FILE):
        with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
            f.write("# Urdu Dataset Harvest — Source Manifest\n\n")
            f.write("| Timestamp | Kind | Source | Status | Lines | Note |\n")
            f.write("|---|---|---|---|---|---|\n")
    with open(MANIFEST_FILE, "a", encoding="utf-8") as f:
        f.write(f"| {datetime.now().isoformat()} | {kind} | {source} | {status} | {lines} | {note} |\n")


_SANITIZE_RE = re.compile(r'[^A-Za-z0-9_.\-]+')


def sanitize_filename(name: str) -> str:
    return _SANITIZE_RE.sub('_', name).strip('_')[:150]


# ── Network shipping (local staging, then verified copy) ──────
def ship_to_network(local_path: str, dest_name: str) -> bool:
    os.makedirs(NETWORK_DEST, exist_ok=True)
    dest = os.path.join(NETWORK_DEST, dest_name)
    try:
        shutil.copy2(local_path, dest)
        local_size = os.path.getsize(local_path)
        dest_size = os.path.getsize(dest)
        if local_size != dest_size:
            log.error(f"Size mismatch shipping {dest_name}: local={local_size} dest={dest_size}")
            return False
        return True
    except Exception as e:
        log.error(f"Network ship failed for {dest_name}: {e}")
        return False


def write_roman_track(source_label: str, roman_lines: list, base_out_name: str,
                       kind: str, key: str) -> bool:
    """Writes the Roman-Urdu (Latin-script) companion file for a source
    that already had its Arabic-script extraction handled. Returns False
    only on an actual ship failure (so the caller can decide whether to
    retry the whole source next sweep) - "no roman content" is not a
    failure, most sources won't have any."""
    if not roman_lines:
        return True
    roman_name = base_out_name.replace(".txt", "_roman.txt")
    n = write_dataset_file(source_label, roman_lines, roman_name)
    if n > 0:
        log_manifest(f"{key} [roman]", kind, "done", n, note="roman script")
        log.info(f"  [{key}] {n} Roman Urdu lines -> {roman_name}")
        return True
    log_manifest(f"{key} [roman]", kind, "ship_failed", 0, note="roman script")
    return False


def write_dataset_file(source_label: str, lines: list, out_name: str) -> int:
    """Writes the mandatory-header .txt file locally, ships it to the
    network, and returns the number of lines written (0 if nothing to
    write, in which case nothing is created)."""
    if not lines:
        return 0
    local_path = os.path.join(STAGING_DIR, out_name)
    with open(local_path, "w", encoding="utf-8") as f:
        f.write("=" * 41 + "\n")
        f.write(f"DATASET SOURCE: {source_label}\n")
        f.write(f"TOTAL EXTRACTED LINES: {len(lines)}\n")
        f.write(f"EXTRACTION DATE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 41 + "\n")
        for line in lines:
            f.write(line + "\n")

    ok = ship_to_network(local_path, out_name)
    os.remove(local_path)
    return len(lines) if ok else -1


# ── GitHub phase ──────────────────────────────────────────────
def run_github_phase(state: dict):
    import github_search as gh
    from text_filter import extract_urdu_lines
    from roman_urdu_filter import extract_roman_urdu_lines

    done = set(state["github_done"])

    for keyword in GITHUB_KEYWORDS:
        log.info(f"[GitHub] searching: {keyword!r}")
        try:
            repos = list(gh.search_repos(keyword))
        except Exception as e:
            log_error(f"github-search:{keyword}", f"{e}\n{traceback.format_exc()}")
            continue

        for repo in repos:
            if repo.full_name in done:
                continue
            try:
                files = gh.list_text_files(repo)
                if not files:
                    done.add(repo.full_name)
                    state["github_done"] = sorted(done)
                    save_checkpoint(state)
                    continue
                if not gh.is_repo_relevant(repo, files):
                    log_manifest(repo.full_name, "GitHub", "not_relevant", 0)
                    done.add(repo.full_name)
                    state["github_done"] = sorted(done)
                    save_checkpoint(state)
                    continue

                collected = []
                collected_roman = []
                for path, _size in files:
                    try:
                        raw = gh.fetch_raw_file(repo, path)
                    except Exception as e:
                        log_error(f"github-file:{repo.full_name}/{path}", e)
                        continue
                    collected.extend(extract_urdu_lines(raw))
                    collected_roman.extend(extract_roman_urdu_lines(raw))

                source_url = f"https://github.com/{repo.full_name}"
                out_name = sanitize_filename(f"github_{repo.full_name}") + ".txt"
                n = write_dataset_file(source_url, collected, out_name)
                roman_ok = write_roman_track(
                    source_url, collected_roman, out_name, "GitHub", repo.full_name
                )
                if n > 0:
                    log_manifest(repo.full_name, "GitHub", "done", n)
                    log.info(f"  [{repo.full_name}] {n} Urdu lines -> {out_name}")
                elif n == 0:
                    log_manifest(repo.full_name, "GitHub", "no_urdu_content", 0)
                else:
                    log_manifest(repo.full_name, "GitHub", "ship_failed", 0)
                    continue  # don't mark done - retry next sweep
                if not roman_ok:
                    continue  # retry next sweep - roman ship failed

                done.add(repo.full_name)
                state["github_done"] = sorted(done)
                save_checkpoint(state)
            except Exception as e:
                log_error(f"github-repo:{repo.full_name}", f"{e}\n{traceback.format_exc()}")


# ── Hugging Face phase ────────────────────────────────────────
def _process_hf_dataset(ds_id: str, done: set, state: dict, max_rows: int = None):
    import hf_search as hf
    from text_filter import extract_urdu_lines
    from roman_urdu_filter import extract_roman_urdu_lines

    kwargs = {"max_rows": max_rows} if max_rows else {}
    collected = []
    collected_roman = []
    for text in hf.stream_dataset_text(ds_id, **kwargs):
        collected.extend(extract_urdu_lines(text))
        collected_roman.extend(extract_roman_urdu_lines(text))

    source_url = f"https://huggingface.co/datasets/{ds_id}"
    out_name = sanitize_filename(f"hf_{ds_id}") + ".txt"
    n = write_dataset_file(source_url, collected, out_name)
    roman_ok = write_roman_track(source_url, collected_roman, out_name, "HuggingFace", ds_id)
    if n > 0:
        log_manifest(ds_id, "HuggingFace", "done", n)
        log.info(f"  [{ds_id}] {n} Urdu lines -> {out_name}")
    elif n == 0:
        log_manifest(ds_id, "HuggingFace", "no_urdu_content", 0)
    else:
        log_manifest(ds_id, "HuggingFace", "ship_failed", 0)
        return  # don't mark done - retry next sweep
    if not roman_ok:
        return

    done.add(ds_id)
    state["hf_done"] = sorted(done)
    save_checkpoint(state)


def run_hf_phase(state: dict):
    from config import HF_PRIORITY_DATASETS, HF_PRIORITY_MAX_ROWS
    import hf_search as hf

    done = set(state["hf_done"])

    # Priority mega-corpora first, with a much higher row cap - these are
    # the actual "whole web Urdu" sources, and the generic search below
    # reliably buries them among thousands of smaller ur-tagged datasets.
    log.info(f"[HuggingFace] {len(HF_PRIORITY_DATASETS)} priority mega-corpora to check")
    for ds_id in HF_PRIORITY_DATASETS:
        if ds_id in done:
            continue
        try:
            _process_hf_dataset(ds_id, done, state, max_rows=HF_PRIORITY_MAX_ROWS)
        except Exception as e:
            log_error(f"hf-priority:{ds_id}", f"{e}\n{traceback.format_exc()}")

    log.info("[HuggingFace] searching datasets tagged language:ur")
    try:
        datasets_found = list(hf.search_datasets())
    except Exception as e:
        log_error("hf-search", f"{e}\n{traceback.format_exc()}")
        return

    log.info(f"[HuggingFace] {len(datasets_found)} datasets found")

    for ds_info in datasets_found:
        ds_id = ds_info.id
        if ds_id in done:
            continue
        try:
            _process_hf_dataset(ds_id, done, state)
        except Exception as e:
            log_error(f"hf-dataset:{ds_id}", f"{e}\n{traceback.format_exc()}")


# ── OPUS phase ────────────────────────────────────────────────
def run_opus_phase(state: dict):
    import opus_search as op
    from text_filter import extract_urdu_lines
    from roman_urdu_filter import extract_roman_urdu_lines

    done = set(state["opus_done"])

    log.info("[OPUS] listing monolingual Urdu corpora")
    try:
        corpora = op.list_urdu_corpora()
    except Exception as e:
        log_error("opus-list", f"{e}\n{traceback.format_exc()}")
        return

    log.info(f"[OPUS] {len(corpora)} corpora found")

    for entry in corpora:
        key = f"{entry.get('corpus')}_{entry.get('version', '')}"
        if key in done:
            continue
        try:
            collected = []
            collected_roman = []
            buf = []

            def _flush(buf):
                text = "".join(buf)
                collected.extend(extract_urdu_lines(text))
                collected_roman.extend(extract_roman_urdu_lines(text))

            for line in op.stream_corpus_lines(entry):
                buf.append(line)
                if len(buf) >= 5000:
                    _flush(buf)
                    buf = []
            if buf:
                _flush(buf)

            source_url = entry.get("url", key)
            out_name = sanitize_filename(f"opus_{key}") + ".txt"
            n = write_dataset_file(source_url, collected, out_name)
            roman_ok = write_roman_track(source_url, collected_roman, out_name, "OPUS", key)
            if n > 0:
                log_manifest(key, "OPUS", "done", n)
                log.info(f"  [{key}] {n} Urdu lines -> {out_name}")
            elif n == 0:
                log_manifest(key, "OPUS", "no_urdu_content", 0)
            else:
                log_manifest(key, "OPUS", "ship_failed", 0)
                continue
            if not roman_ok:
                continue

            done.add(key)
            state["opus_done"] = sorted(done)
            save_checkpoint(state)
        except Exception as e:
            log_error(f"opus-corpus:{key}", f"{e}\n{traceback.format_exc()}")


# ── Kaggle phase ──────────────────────────────────────────────
def run_kaggle_phase(state: dict):
    import kaggle_search as kg
    from text_filter import extract_urdu_lines
    from roman_urdu_filter import extract_roman_urdu_lines

    if not kg.KAGGLE_API_TOKEN:
        log.info("[Kaggle] no KAGGLE_API_TOKEN set - skipping this phase")
        return

    done = set(state["kaggle_done"])

    for keyword in kg.KAGGLE_KEYWORDS:
        log.info(f"[Kaggle] searching: {keyword!r}")
        try:
            results = kg.search_datasets(keyword)
        except Exception as e:
            log_error(f"kaggle-search:{keyword}", f"{e}\n{traceback.format_exc()}")
            continue

        for ds in results:
            owner = ds.get("ownerRefNullable") or ds.get("ownerRef")
            url = ds.get("urlNullable") or ""
            slug = url.rstrip("/").split("/")[-1] if url else ds.get("ref", "")
            if not owner or not slug:
                continue
            ref = f"{owner}/{slug}"
            if ref in done:
                continue
            try:
                files = kg.list_files(owner, slug)
                collected = []
                collected_roman = []
                for fname, _size in files:
                    try:
                        text = kg.fetch_file_text(owner, slug, fname)
                    except Exception as e:
                        log_error(f"kaggle-file:{ref}/{fname}", e)
                        continue
                    collected.extend(extract_urdu_lines(text))
                    collected_roman.extend(extract_roman_urdu_lines(text))

                source_url = f"https://www.kaggle.com/datasets/{ref}"
                out_name = sanitize_filename(f"kaggle_{ref}") + ".txt"
                n = write_dataset_file(source_url, collected, out_name)
                roman_ok = write_roman_track(source_url, collected_roman, out_name, "Kaggle", ref)
                if n > 0:
                    log_manifest(ref, "Kaggle", "done", n)
                    log.info(f"  [{ref}] {n} Urdu lines -> {out_name}")
                elif n == 0:
                    log_manifest(ref, "Kaggle", "no_urdu_content", 0)
                else:
                    log_manifest(ref, "Kaggle", "ship_failed", 0)
                    continue
                if not roman_ok:
                    continue

                done.add(ref)
                state["kaggle_done"] = sorted(done)
                save_checkpoint(state)
            except Exception as e:
                log_error(f"kaggle-dataset:{ref}", f"{e}\n{traceback.format_exc()}")


# ── Main loop ─────────────────────────────────────────────────
def main():
    log.info("=" * 65)
    log.info("URDU TEXT DATASET HARVEST — GitHub + Hugging Face + OPUS + Kaggle")
    log.info(f"Network destination: {NETWORK_DEST}")
    log.info("=" * 65)

    sweep_num = 0
    while True:
        sweep_num += 1
        state = load_checkpoint()
        log.info(f"\n{'='*65}\nSWEEP {sweep_num} starting "
                 f"({len(state['github_done'])} GitHub repos, "
                 f"{len(state['hf_done'])} HF datasets, "
                 f"{len(state['opus_done'])} OPUS corpora, "
                 f"{len(state['kaggle_done'])} Kaggle datasets already done)\n{'='*65}")
        t0 = time.time()

        run_github_phase(state)
        run_hf_phase(state)
        run_opus_phase(state)
        run_kaggle_phase(state)

        elapsed = (time.time() - t0) / 60
        log.info(f"SWEEP {sweep_num} complete in {elapsed:.1f} min. "
                 f"Totals: {len(state['github_done'])} GitHub repos, "
                 f"{len(state['hf_done'])} HF datasets, "
                 f"{len(state['opus_done'])} OPUS corpora, "
                 f"{len(state['kaggle_done'])} Kaggle datasets.")
        log.info(f"Sleeping {SWEEP_INTERVAL_SECONDS/3600:.1f}h before next sweep "
                 f"(catches newly published sources)...")
        time.sleep(SWEEP_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.error("Harvest stopped manually (Ctrl+C).")
        raise
    except Exception:
        log.error(f"FATAL — harvest crashed with an uncaught exception\n"
                  f"{traceback.format_exc()}")
        raise
