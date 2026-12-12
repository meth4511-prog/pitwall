"""OpenF1 API client: rate limiting, retries, and an on-disk cache.

- Historical data (2023 onwards) is free and needs no account.
- Real-time data during a session needs a paid OpenF1 account; pass username/password
  (or the env vars OPENF1_USERNAME / OPENF1_PASSWORD) and the client fetches a token.
- Free tier: about 3 requests/second and 30/minute. The limiter below stays inside that,
  so the first load of a race takes a minute or two; after that it comes from the cache.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

API_BASE = "https://api.openf1.org/v1"
TOKEN_URL = "https://api.openf1.org/token"
DEFAULT_CACHE = Path(os.environ.get("PITWALL_CACHE", Path.home() / ".pitwall_cache"))


class RateLimiter:
    """Sliding-window limiter: at most `limit` calls in any `window` seconds, for each rule."""

    def __init__(self, rules: list[tuple[float, int]]):
        self.rules = rules
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                longest = max(w for w, _ in self.rules)
                while self.calls and now - self.calls[0] > longest:
                    self.calls.popleft()
                sleep_for = 0.0
                for window, limit in self.rules:
                    recent = [t for t in self.calls if now - t < window]
                    if len(recent) >= limit:
                        sleep_for = max(sleep_for, window - (now - recent[0]) + 0.01)
                if sleep_for <= 0:
                    self.calls.append(now)
                    return
                time.sleep(sleep_for)


def build_query(params: dict[str, Any]) -> str:
    """OpenF1 filters use operators in the key ('date>', 'lap_number>='), which must NOT be
    percent-encoded. Values are encoded except for ':' (timestamps)."""
    parts = []
    for key, value in params.items():
        if value is None:
            continue
        op = ""
        for candidate in (">=", "<=", ">", "<"):
            if key.endswith(candidate):
                key, op = key[: -len(candidate)], candidate
                break
        if isinstance(value, pd.Timestamp):
            value = value.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f") if value.tzinfo else value.isoformat()
        parts.append(f"{key}{op or '='}{quote(str(value), safe=':-.T')}")
    return "&".join(parts)


class OpenF1:
    def __init__(self, cache_dir: Path | str | None = DEFAULT_CACHE, username: str | None = None,
                 password: str | None = None, per_second: int = 3, per_minute: int = 30,
                 timeout: float = 180.0, max_retries: int = 6):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.username = username or os.environ.get("OPENF1_USERNAME")
        self.password = password or os.environ.get("OPENF1_PASSWORD")
        self._token: str | None = None
        self._token_expiry = 0.0
        self.limiter = RateLimiter([(1.0, per_second), (60.0, per_minute)])
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "pitwall-lab/0.1 (personal analysis)"
        self.requests_made = 0

    # ---- authentication (only for paid real-time access) ----
    @property
    def authenticated(self) -> bool:
        return bool(self.username and self.password)

    def _auth_headers(self) -> dict[str, str]:
        if not self.authenticated:
            return {}
        if self._token is None or time.time() > self._token_expiry - 120:
            r = self.session.post(TOKEN_URL, data={"username": self.username, "password": self.password},
                                  headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
            r.raise_for_status()
            body = r.json()
            self._token = body["access_token"]
            self._token_expiry = time.time() + float(body.get("expires_in", 3600))
        return {"Authorization": f"Bearer {self._token}"}

    # ---- cache ----
    def _cache_path(self, endpoint: str, query: str) -> Path | None:
        if not self.cache_dir:
            return None
        h = hashlib.sha1(f"{endpoint}?{query}".encode()).hexdigest()[:20]
        return self.cache_dir / endpoint / f"{h}.json.gz"

    # ---- requests ----
    def get(self, endpoint: str, cache: bool = True, **params: Any) -> list[dict]:
        """GET /v1/<endpoint>. Returns a list of records ([] when OpenF1 has no results)."""
        query = build_query(params)
        path = self._cache_path(endpoint, query) if cache else None
        if path and path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)

        url = f"{API_BASE}/{endpoint}?{query}"
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            try:
                r = self.session.get(url, headers=self._auth_headers(), timeout=self.timeout)
            except requests.RequestException:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay); delay *= 2
                continue
            self.requests_made += 1
            if r.status_code == 404:
                data: list[dict] = []          # OpenF1 answers 404 + "No results found."
                break
            if r.status_code in (429, 500, 502, 503, 504):
                if attempt == self.max_retries:
                    r.raise_for_status()
                wait = float(r.headers.get("Retry-After", delay))
                time.sleep(wait); delay = min(delay * 2, 60)
                continue
            if r.status_code == 401:
                raise PermissionError(
                    "OpenF1 refused the request (401). Live data during a session needs a paid "
                    "OpenF1 account; historical data is free once the session is over.")
            r.raise_for_status()
            data = r.json()
            break
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(data, f)
        return data

    def df(self, endpoint: str, cache: bool = True, **params: Any) -> pd.DataFrame:
        return to_frame(self.get(endpoint, cache=cache, **params))


def to_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in df.columns:
        if col == "date" or col.startswith("date_"):
            df[col] = pd.to_datetime(df[col], format="ISO8601", utc=True).dt.as_unit("ns")
    return df
