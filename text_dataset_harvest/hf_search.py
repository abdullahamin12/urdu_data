# =============================================================================
# hf_search.py — Hugging Face dataset discovery + streamed text extraction
#
# Uses streaming=True so we never have to download a whole (possibly huge)
# dataset to disk before extracting text - rows are pulled and filtered
# incrementally, matching the "iteratively so no data is overwritten" spirit.
# =============================================================================
import logging

from huggingface_hub import HfApi
from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names

from config import HF_TOKEN, HF_LANGUAGE_CODE, HF_MAX_DATASETS_PER_SWEEP

log = logging.getLogger("harvest.hf")

_api = HfApi(token=HF_TOKEN or None)

# Columns likely to hold free text, checked in this priority order.
TEXT_COLUMN_CANDIDATES = [
    "text", "sentence", "content", "body", "article", "story",
    "translation", "target", "sentence_ur", "urdu", "caption",
]


def search_datasets(max_results: int = HF_MAX_DATASETS_PER_SWEEP):
    """Yields DatasetInfo objects tagged with the Urdu language code."""
    results = _api.list_datasets(language=HF_LANGUAGE_CODE, limit=max_results)
    for ds in results:
        yield ds


def _find_text_column(features) -> str:
    if not features:
        return None
    names = list(features.keys())
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in names:
            return candidate
    # Fall back to the first string-typed feature
    for name, feat in features.items():
        if getattr(feat, "dtype", None) == "string":
            return name
    return None


import re

# Matches "ur" or "urd" (ISO 639-1 / 639-3 codes for Urdu) as a whole
# token bounded by string start/end or a _.- separator, e.g. "ur",
# "20231101.ur", "urd_Arab", "ur-IN". Deliberately NOT a bare substring
# check: "kurd_Arab" (Kurdish) contains "urd" but is not preceded by a
# boundary, so it correctly does NOT match; "turkish"/"urban" don't match
# "ur" for the same reason.
_URDU_CODE_RE = re.compile(r'(?:^|[_.\-])(ur|urd)(?:[_.\-]|$)', re.IGNORECASE)


def _urdu_affinity(name) -> int:
    """Higher = more likely this config/split name specifically denotes
    Urdu, for datasets that bundle many languages (e.g. Wikipedia's
    "20231101.ur", HPLT's "urd_Arab", a split literally named "Urdu")."""
    if not name:
        return 0
    n = str(name).lower()
    if n in ("ur", "urd"):
        return 100
    if _URDU_CODE_RE.search(n):
        return 90
    if "urdu" in n:
        return 80
    return 0


def _ordered_configs(dataset_id: str) -> list:
    try:
        configs = get_dataset_config_names(dataset_id, token=HF_TOKEN or None)
    except Exception:
        return [None]
    if not configs:
        return [None]
    if len(configs) == 1:
        return configs

    scored = sorted(configs, key=lambda c: -_urdu_affinity(c))
    matched = [c for c in scored if _urdu_affinity(c) > 0]
    if matched:
        # Only try configs that actually look like Urdu - a mega corpus
        # with 100+ language configs has no business trying all of them.
        return matched
    # No config name gave any Urdu signal - likely a naming scheme we
    # don't recognize, or genuinely no Urdu split. Try a small capped
    # sample rather than burning hours on every language in a mega corpus.
    return scored[:3]


def _ordered_splits(dataset_id: str, config) -> list:
    try:
        splits = get_dataset_split_names(dataset_id, config, token=HF_TOKEN or None)
    except Exception:
        return ["train"]
    if not splits:
        return ["train"]

    matched = sorted((s for s in splits if _urdu_affinity(s) > 0),
                      key=lambda s: -_urdu_affinity(s))
    if matched:
        ordered = matched + (["train"] if "train" in splits and "train" not in matched else [])
    elif "train" in splits:
        ordered = ["train"]  # plain single-language dataset - right ~95% of the time
    else:
        ordered = sorted(splits, key=lambda s: -_urdu_affinity(s))
    return ordered


def stream_dataset_text(dataset_id: str, max_rows: int = 200_000):
    """
    Yields raw text strings from a HF dataset's likely text column, via
    streaming (no full download). For multi-config/multi-split datasets,
    tries the Urdu-specific config/split FIRST (see _urdu_affinity) rather
    than whatever happens to be first/default, so a mega-corpus like
    Wikipedia or an Indic-languages benchmark actually yields Urdu text
    instead of silently streaming some other language's rows.
    """
    configs = _ordered_configs(dataset_id)
    last_error = None
    MAX_ATTEMPTS = 12   # hard cap on (config, split) combos tried, regardless
                         # of how many a mega multilingual corpus might offer
    attempts = 0

    for config in configs:
        splits = _ordered_splits(dataset_id, config)
        for split in splits:
            attempts += 1
            if attempts > MAX_ATTEMPTS:
                log.warning(f"  [{dataset_id}] hit {MAX_ATTEMPTS}-attempt cap "
                            f"trying config/split combos - giving up on this dataset")
                if last_error:
                    raise last_error
                return
            try:
                ds = load_dataset(
                    dataset_id, config, split=split,
                    streaming=True, token=HF_TOKEN or None,
                )
            except Exception as e:
                last_error = e
                continue

            text_col = _find_text_column(getattr(ds, "features", None))
            yielded = 0
            try:
                for row in ds:
                    if text_col:
                        val = row.get(text_col)
                    else:
                        val = next((v for v in row.values() if isinstance(v, str)), None)
                    if isinstance(val, str) and val.strip():
                        yield val
                        yielded += 1
                    if yielded >= max_rows:
                        break
            except Exception as e:
                last_error = e
                if yielded == 0:
                    continue
            if yielded > 0:
                return  # got usable data, stop trying other configs/splits
            # Only bother trying more than one split if this config was
            # actually the Urdu-flagged one and still yielded nothing.
            if _urdu_affinity(str(config)) == 0 and _urdu_affinity(split) == 0:
                break

    if last_error:
        raise last_error
