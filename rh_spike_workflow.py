#!/usr/bin/env python3
"""LLM-based relative-humidity spike detection for ARM ``nsametC1.b1``.

Workflow:
  1. Read the day's datastream file from /data/archive/<site>/<datastream>/
     (ARM Live download via ``act`` is only a fallback if it's not there).
  2. Split the day's ``rh_mean`` series into overlapping chunks and ask the LLM
     to flag anomalous spikes, each with an exact start/end timestamp.
  3. Validate the timestamps against the data, merge overlaps across chunks, and
     print/save the flagged windows.
  4. Score against ground-truth labels (labels.csv) if available.

Usage:
    python rh_spike_workflow.py 2016-01-19
    python rh_spike_workflow.py 2016-01-19 --json out.json

Environment:
    ARM_ARCHIVE_DIR   archive root, default /data/archive
    ARM_USERNAME / ARM_PASSWORD   only for the ARM Live fallback
    LLM_BASE_URL   default https://127.0.0.1:8443/v1 (OpenAI-compatible root)
    LLM_MODEL      default atlas-forerunner-gemma-4-31b
    LLM_API_KEY    optional bearer token
    LLM_PINNED_SHA256  trust only the server cert with this SHA-256 fingerprint
    LLM_CA_BUNDLE  optional CA file; loopback hosts skip TLS verification
                   by default (self-signed cert), others verify.
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

DATASTREAM = "nsametC1.b1"
VARIABLE = "rh_mean"
ARCHIVE_DIR = Path(os.getenv("ARM_ARCHIVE_DIR", "/data/archive"))  # <root>/<site>/<datastream>/
CACHE_DIR = Path(os.getenv("ARM_DATA_DIR", ".nepho_cache/arm_data"))
LABELS_CSV = Path(os.getenv(
    "DQ_LABELS_CSV",
    "/Users/rjackson/dqoml/dqoml/dqoml_driver/configuration/labels.csv",
))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://127.0.0.1:8443/v1").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "atlas-forerunner-gemma-4-31b")
CHUNK_MIN, OVERLAP_MIN = 120, 20
FMT = "%Y-%m-%d %H:%M:%S"

PROMPT = """You are a data quality analyst for ARM surface meteorology data.
Below is 1-minute relative humidity (%) from {datastream} for {start} to {end} UTC,
one 'timestamp,value' per line.

Find anomalous SPIKES: short-lived (typically 1-5 minutes) excursions that jump
away from the surrounding trend by far more than normal minute-to-minute
variability and then return. Ignore slow, smooth trends and sustained shifts.
For each spike give the exact first and last timestamps (copied verbatim from the
data) of the anomalous samples. If there are none, return an empty list.

Respond with ONLY JSON, no markdown:
{{"spikes": [{{"start": "YYYY-MM-DD HH:MM:SS", "end": "YYYY-MM-DD HH:MM:SS", "reason": "short"}}]}}

DATA:
{data}
"""


# --- 1. data pull -----------------------------------------------------------
def find_archive_files(day: date) -> list:
    """Files for ``day`` in <ARCHIVE_DIR>/<site>/<datastream>/ (site = first 3 letters)."""
    d = ARCHIVE_DIR / DATASTREAM[:3] / DATASTREAM
    return sorted(p for ext in ("cdf", "nc") for p in d.glob(f"{DATASTREAM}.{day:%Y%m%d}.*.{ext}"))


def download_day(day: date) -> list:
    """Fallback: download from ARM Live into the local cache (or reuse the cache)."""
    import act

    out = CACHE_DIR / DATASTREAM
    files = sorted(p for ext in ("cdf", "nc") for p in out.glob(f"{DATASTREAM}.{day:%Y%m%d}.*.{ext}"))
    if not files:
        user, token = os.getenv("ARM_USERNAME"), os.getenv("ARM_PASSWORD")
        if not (user and token):
            sys.exit(f"No archive file under {ARCHIVE_DIR / DATASTREAM[:3] / DATASTREAM} for {day}, "
                     "and ARM_USERNAME/ARM_PASSWORD are not set for ARM Live download.")
        out.mkdir(parents=True, exist_ok=True)
        files = [Path(f) for f in act.discovery.download_arm_data(
            user, token, DATASTREAM, f"{day:%Y-%m-%d}", f"{day:%Y-%m-%d}", output=str(out)) or []]
    return files


def pull_day(day: date) -> pd.Series:
    """Read nsametC1.b1 for ``day`` straight from the archive; return the rh_mean series."""
    import xarray as xr

    files = find_archive_files(day)
    if files:
        print(f"  reading {files[0]}")
    else:
        print(f"  not in archive ({ARCHIVE_DIR / DATASTREAM[:3] / DATASTREAM}); trying ARM Live")
        files = download_day(day)
    if not files:
        sys.exit(f"No {DATASTREAM} data available for {day}.")
    series = []
    for f in files:  # normally one file per day; tolerate several
        with xr.open_dataset(f) as ds:
            series.append(ds[VARIABLE].to_series())
    s = pd.concat(series).sort_index()
    s = s[~s.index.duplicated()]
    s = s[(s.index >= pd.Timestamp(day)) & (s.index < pd.Timestamp(day) + pd.Timedelta(days=1))]
    return s.dropna()


# --- 2. LLM detection -------------------------------------------------------
def _session() -> requests.Session:
    """HTTP session. If LLM_PINNED_SHA256 is set, trust ONLY the server cert with
    that SHA-256 fingerprint (no CA/hostname check) - for proxies serving a
    default/self-signed cert. The connection fails if the fingerprint differs."""
    from requests.adapters import HTTPAdapter

    sess = requests.Session()
    sess.headers["Content-Type"] = "application/json"
    if os.getenv("LLM_API_KEY"):
        sess.headers["Authorization"] = f"Bearer {os.environ['LLM_API_KEY']}"
    pin = os.getenv("LLM_PINNED_SHA256", "").replace(":", "").strip()
    if pin:
        class PinAdapter(HTTPAdapter):
            def init_poolmanager(self, *a, **kw):
                super().init_poolmanager(*a, assert_fingerprint=pin,
                                         assert_hostname=False, cert_reqs="CERT_NONE", **kw)
        sess.mount("https://", PinAdapter())
        sess.verify = False  # CA check off; urllib3 still enforces the pinned fingerprint
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    else:
        host = urlparse(LLM_BASE_URL).hostname
        ca = os.getenv("LLM_CA_BUNDLE")
        sess.verify = ca if ca else host not in ("127.0.0.1", "localhost", "::1")
        if sess.verify is False:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return sess


def ask_llm(prompt: str) -> str:
    r = _session().post(
        f"{LLM_BASE_URL}/chat/completions", timeout=300,
        json={"model": LLM_MODEL, "temperature": 0, "max_tokens": 1500,
              "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse_spikes(text: str) -> list:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in LLM reply: {text[:200]!r}")
    return json.loads(m.group(0)).get("spikes", [])


def detect_chunk(series: pd.Series) -> list:
    data = "\n".join(f"{t:{FMT}},{v:.1f}" for t, v in series.items())
    prompt = PROMPT.format(datastream=DATASTREAM, start=f"{series.index[0]:{FMT}}",
                           end=f"{series.index[-1]:{FMT}}", data=data)
    spikes = []
    for s in parse_spikes(ask_llm(prompt)):
        try:
            a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
        except (KeyError, ValueError):
            continue
        # Snap to real samples; drop hallucinated times outside the chunk.
        if b < a or a < series.index[0] or b > series.index[-1]:
            continue
        spikes.append({"start": a, "end": b, "reason": str(s.get("reason", ""))})
    return spikes


def detect_day(series: pd.Series) -> list:
    step = timedelta(minutes=CHUNK_MIN - OVERLAP_MIN)
    t0, found, n_chunks, n_failed = series.index[0], [], 0, 0
    while t0 <= series.index[-1]:
        chunk = series[(series.index >= t0) & (series.index < t0 + timedelta(minutes=CHUNK_MIN))]
        if len(chunk) > 2:
            n_chunks += 1
            try:
                found += detect_chunk(chunk)
            except Exception as e:  # keep going; report the failed chunk
                n_failed += 1
                print(f"  chunk {t0:%H:%M} failed: {e}", file=sys.stderr)
        t0 += step
    if n_failed:
        print(f"WARNING: {n_failed}/{n_chunks} chunks failed; results incomplete.", file=sys.stderr)
    if n_failed == n_chunks:
        sys.exit("All LLM requests failed; check LLM_BASE_URL / LLM_MODEL.")
    return merge(found)


def merge(spikes: list, gap=timedelta(minutes=1)) -> list:
    out = []
    for s in sorted(spikes, key=lambda x: x["start"]):
        if out and s["start"] <= out[-1]["end"] + gap:
            out[-1]["end"] = max(out[-1]["end"], s["end"])
            out[-1]["reason"] = out[-1]["reason"] or s["reason"]
        else:
            out.append(dict(s))
    return out


# --- 3/4. scoring -----------------------------------------------------------
def truth_for_day(day: date) -> list:
    if not LABELS_CSV.exists():
        return []
    with open(LABELS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["datastream"] == DATASTREAM]
    w = [(pd.Timestamp(r["start_time"]), pd.Timestamp(r["end_time"])) for r in rows]
    return [(a, b) for a, b in w if a.date() == day]


def score(pred: list, truth: list, tol=timedelta(minutes=2)) -> dict:
    hit = lambda p, t: p["start"] <= t[1] + tol and p["end"] >= t[0] - tol
    tp = sum(any(hit(p, t) for t in truth) for p in pred)
    return {"true_labels": len(truth), "flagged": len(pred), "true_positives": tp,
            "false_positives": len(pred) - tp,
            "missed": sum(not any(hit(p, t) for p in pred) for t in truth)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("day", help="YYYY-MM-DD")
    ap.add_argument("--json", help="write results to this JSON file")
    args = ap.parse_args()
    day = datetime.strptime(args.day, "%Y-%m-%d").date()

    print(f"Pulling {DATASTREAM} for {day} ...")
    series = pull_day(day)
    print(f"  {len(series)} samples of {VARIABLE}; querying {LLM_MODEL} at {LLM_BASE_URL}")
    spikes = detect_day(series)

    print(f"\nFlagged RH spike windows for {day}:")
    for s in spikes:
        peak = series[s["start"]:s["end"]]
        print(f"  {s['start']:{FMT}} -> {s['end']:{FMT}}  "
              f"(max {peak.max():.1f}%, min {peak.min():.1f}%)  {s['reason']}")
    if not spikes:
        print("  none")

    truth = truth_for_day(day)
    result = score(spikes, truth)
    print("\nGround truth windows:", [f"{a:{FMT}} - {b:{FMT}}" for a, b in truth] or "none")
    print("Score:", result)

    if args.json:
        Path(args.json).write_text(json.dumps({
            "datastream": DATASTREAM, "variable": VARIABLE, "day": str(day),
            "model": LLM_MODEL,
            "flagged": [{"start": f"{s['start']:{FMT}}", "end": f"{s['end']:{FMT}}",
                         "reason": s["reason"]} for s in spikes],
            "truth": [{"start": f"{a:{FMT}}", "end": f"{b:{FMT}}"} for a, b in truth],
            "score": result}, indent=2))


if __name__ == "__main__":
    main()
