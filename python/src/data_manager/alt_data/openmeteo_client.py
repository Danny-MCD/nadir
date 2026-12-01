"""
Shared, rate-limit-aware GET wrapper for every Open-Meteo call in this
pipeline (weather_fetcher.py, europe_weather_fetcher.py,
europe_weather_forecast_surprise_fetcher.py -- three separate fetchers,
each looping over 4 regions against the same free, no-key API).

Built after a real failure, 2026-08-20: running the full
run_alt_data_refresh.py in one process sends 12+ back-to-back requests
across archive-api and previous-runs-api with zero delay between them,
which tripped Open-Meteo's free-tier rate limit (HTTP 429) partway
through -- the "sustained" and "forecast-surprise" fetchers failed two
runs in a row because of it, including on the scheduled daily task. Free
doesn't mean unlimited; this wrapper is the fix, not "call it less often."

Two things, both standard practice for a free rate-limited API:
- A small fixed delay before every request, so a multi-region loop
  never fires as a true burst even when nothing has been rate-limited yet.
- Exponential backoff + retry specifically on 429, honoring the
  Retry-After response header when the API sends one, capped at a
  handful of attempts so a genuinely broken endpoint still fails loudly
  rather than hanging forever.
"""
import time

import requests

REQUEST_DELAY_SECONDS = 1.5   # between every call, rate-limited or not
MAX_RETRIES = 4
BASE_BACKOFF_SECONDS = 5.0


def get_with_retry(url, params, timeout=60):
    """Drop-in replacement for requests.get(...).raise_for_status() that
    waits a beat before every call and retries on 429 with exponential
    backoff. Raises the same requests.exceptions.HTTPError as a plain
    failed call would, after MAX_RETRIES is exhausted -- callers don't
    need to change their own error handling."""
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        time.sleep(REQUEST_DELAY_SECONDS)
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp

        retry_after = resp.headers.get("Retry-After")
        wait = float(retry_after) if retry_after else BASE_BACKOFF_SECONDS * (2 ** attempt)
        last_exc = requests.exceptions.HTTPError(
            f"429 Too Many Requests for url: {resp.url}", response=resp
        )
        if attempt < MAX_RETRIES:
            print(f"    [i] Rate-limited by Open-Meteo (attempt {attempt + 1}/{MAX_RETRIES + 1}) -- "
                  f"waiting {wait:.0f}s before retrying...")
            time.sleep(wait)

    raise last_exc
