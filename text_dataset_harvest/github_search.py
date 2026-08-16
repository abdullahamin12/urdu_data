# =============================================================================
# github_search.py — GitHub repo discovery + raw file download
#
# Search/tree-listing goes through the GitHub REST API (rate-limited:
# 5000/hr authenticated core, 30/min search). Actual FILE CONTENT is
# fetched from raw.githubusercontent.com via plain requests - that does
# NOT count against the GitHub API rate limit, so it's the cheap part.
# =============================================================================
import logging
import os
import time

import requests
from github import Github, Auth, GithubException, RateLimitExceededException

from config import (
    GITHUB_TOKEN, ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES,
    MAX_FILES_PER_REPO, GITHUB_MAX_REPOS_PER_KEYWORD,
    MAX_RETRIES, BASE_BACKOFF_SEC, MAX_BACKOFF_SEC,
)

log = logging.getLogger("harvest.github")

_client = None


def get_client():
    global _client
    if _client is None:
        _client = Github(auth=Auth.Token(GITHUB_TOKEN), per_page=50)
    return _client


def with_backoff(func, *args, **kwargs):
    """Runs func with exponential backoff on rate limit / transient errors."""
    delay = BASE_BACKOFF_SEC
    for attempt in range(MAX_RETRIES):
        try:
            return func(*args, **kwargs)
        except RateLimitExceededException as e:
            reset = getattr(e, "headers", {}).get("x-ratelimit-reset")
            if reset:
                wait = max(int(reset) - int(time.time()) + 5, delay)
            else:
                wait = delay
            wait = min(wait, MAX_BACKOFF_SEC)
            log.warning(f"Rate limited, sleeping {wait}s (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(wait)
            delay = min(delay * 2, MAX_BACKOFF_SEC)
        except GithubException as e:
            if e.status in (403, 429, 502, 503):
                log.warning(f"GitHub {e.status}, backing off {delay}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)
                delay = min(delay * 2, MAX_BACKOFF_SEC)
            else:
                raise
    raise RuntimeError(f"Exceeded max retries ({MAX_RETRIES}) calling {func}")


def search_repos(keyword: str, max_results: int = GITHUB_MAX_REPOS_PER_KEYWORD):
    """Yields repos matching the keyword as an exact quoted phrase (not a
    loose AND of individual words - "Urdu poetry" would otherwise also
    match repos that separately mention "Urdu" and "poetry" anywhere)."""
    g = get_client()
    query = f'"{keyword}" in:name,description,readme'
    results = with_backoff(g.search_repositories, query=query, sort="stars", order="desc")
    count = 0
    for repo in results:
        if count >= max_results:
            break
        yield repo
        count += 1


def is_repo_relevant(repo, sample_files, min_files_with_urdu: int = 1) -> bool:
    """Cheap relevance pre-check before committing to fetching every file
    in a repo: sample a few candidate files and require at least one to
    contain meaningfully Urdu-dense content. Avoids spending fetch/filter
    time on repos that only mention "Urdu" incidentally (e.g. a language-
    detection library listing every language it supports)."""
    from text_filter import urdu_ratio
    hits = 0
    for path, _size in sample_files[:5]:
        try:
            raw = fetch_raw_file(repo, path)
        except Exception:
            continue
        if any(urdu_ratio(line) > 0.3 for line in raw.splitlines()[:200]):
            hits += 1
        if hits >= min_files_with_urdu:
            return True
    return hits >= min_files_with_urdu


def list_text_files(repo):
    """Returns a list of (path, size) for allowed-extension files in repo,
    via the git trees API (one call, recursive) instead of walking dirs."""
    try:
        default_branch = repo.default_branch
        tree = with_backoff(repo.get_git_tree, default_branch, recursive=True)
    except GithubException as e:
        log.warning(f"  [{repo.full_name}] could not list tree: {e}")
        return []

    _BOILERPLATE_NAMES = {
        "readme.md", "license", "license.txt", "license.md", "changelog.md",
        "contributing.md", "code_of_conduct.md", "bug_report.md",
        "feature_request.md", "pull_request_template.md",
    }

    files = []
    for item in tree.tree:
        if item.type != "blob":
            continue
        _, ext = os.path.splitext(item.path)
        if ext.lower() not in ALLOWED_EXTENSIONS:
            continue
        if item.size and item.size > MAX_FILE_SIZE_BYTES:
            continue
        files.append((item.path, item.size or 0))

    # Biggest, non-boilerplate files first - a corpus/data file is far more
    # likely to be substantial than a README/LICENSE, and this ordering is
    # what the relevance pre-check samples from (see is_repo_relevant).
    files.sort(
        key=lambda f: (os.path.basename(f[0]).lower() in _BOILERPLATE_NAMES, -f[1])
    )
    return files[:MAX_FILES_PER_REPO]


def fetch_raw_file(repo, path: str, timeout: int = 30):
    """Fetches file content directly from raw.githubusercontent.com - does
    NOT consume GitHub API rate limit."""
    branch = repo.default_branch
    url = f"https://raw.githubusercontent.com/{repo.full_name}/{branch}/{path}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text
