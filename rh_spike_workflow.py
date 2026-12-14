#!/usr/bin/env python3
"""LLM-based relative-humidity spike detection for ARM ``nsametC1.b1``.

Workflow:
  1. Read the day's datastream file from /data/archive/<site>/<datastream>/
     (ARM Live download via ``act`` is only a fallback if it's not there).
  2. Split the day's ``rh_mean`` series into overlapping chunks and ask the LLM
     to flag anomalous spikes, each with an exact start/end timestamp.
  3. Validate the timestamps against the data, merge overlaps across chunks, and
     print/save the flagged windows.
     With --context / --context-vars, other variables from the same datastream
     (temperature, dew point, wind, ...) are shown to the LLM next to RH, and each
     flagged window is annotated with how strongly those variables moved too.
  4. Score against ground-truth labels (labels.csv) if available.
  5. With --out-dir, write a copy of each met file whose qc_rh_mean has a new
     "Indeterminate" (suspect) bit set over every flagged window. Source files
     are never modified.

Usage:
    python rh_spike_workflow.py 2016-01-19
    python rh_spike_workflow.py 2016-01-19 --json out.json
    python rh_spike_workflow.py 2020-10-01 2020-10-02 --out-dir qc_out
    python rh_spike_workflow.py --start 2020-10-01 --end 2020-10-31 --workers 8
    python rh_spike_workflow.py --labelled --json eval.json
    python rh_spike_workflow.py --label-range --json full_eval.json  # whole label span
    python rh_spike_workflow.py --label-range --json-dir daily_eval  # one file per day
    python rh_spike_workflow.py 2020-10-01 --context     # also show the LLM dew point, specific humidity, wind speed
    python rh_spike_workflow.py 2020-10-01 --context-vars dew_point_mean,specific_humidity,temp_mean
    python rh_spike_workflow.py --label-range --context --json ctx_eval.json  # compare with full_eval.json

Environment:
    ARM_ARCHIVE_DIR   archive root, default /data/archive
    ARM_USERNAME / ARM_PASSWORD   only for the ARM Live fallback
    LLM_BASE_URL   default https://inference-proxy.stg-int.arm.gov/v1 (OpenAI-compatible root;
                   via the local SSH tunnel the working port may be :8443)
    LLM_MODEL      default atlas-gemma-4-31B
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
    "labels.csv",
))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://inference-proxy.stg-int.arm.gov/v1").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "atlas-gemma-4-31B")
CHUNK_MIN, OVERLAP_MIN = 120, 20
# Other nsametC1.b1 variables shown to the LLM with --context. Variables missing from a
# file are skipped. dew_point_mean and specific_humidity are derived from the same T/RH
# probe as rh_mean, so they test whether an RH change is physically consistent (e.g. a
# real moisture change moves them too); wind speed is an independent sensor.
DEFAULT_CONTEXT_VARS = ["dew_point_mean", "specific_humidity", "wspd_arith_mean"]


def specific_humidity(vapor_pressure_kpa, pressure_kpa):
    """Specific humidity (g/kg) from vapor pressure and total pressure (both kPa)."""
    return 1000 * 0.622 * vapor_pressure_kpa / (pressure_kpa - 0.378 * vapor_pressure_kpa)


# Derived context variables: name -> (source variables in the file, function of them).
DERIVED_VARS = {"specific_humidity": (("vapor_pressure_mean", "atmos_pressure"), specific_humidity)}
FMT = "%Y-%m-%d %H:%M:%S"

PROMPT = """You are a data quality analyst for ARM surface meteorology data.
Below is 1-minute relative humidity (%) from {datastream} for {start} to {end} UTC,
one '{header}' row per line.

Find anomalous SPIKES: short-lived (typically 1-5 minutes) excursions that jump
away from the surrounding trend and then return. The typical (median)
minute-to-minute change on this day is {noise:.2f} %RH. Only flag an excursion
if it deviates from the neighbouring samples by at least {thresh:.1f} %RH
(about 10x typical); smaller wiggles are normal noise. Ignore slow, smooth
trends and sustained shifts.
{context_note}For each spike give the exact first and last timestamps (copied verbatim from the
data) of the anomalous samples. If there are none, return an empty list.

Respond with ONLY JSON, no markdown:
{{"spikes": [{{"start": "YYYY-MM-DD HH:MM:SS", "end": "YYYY-MM-DD HH:MM:SS", "reason": "<why, e.g. peak value vs neighbours>"}}]}}

DATA:
{data}
"""


CONTEXT_NOTE = """The other columns ({cols}) are simultaneous measurements from the same
station, given only as context for judging whether an RH excursion is real weather or an
instrument artefact. Dew point and specific humidity are derived from the same probe as RH
(a real moisture change shows up in them too); wind speed is an independent sensor. Still
flag only excursions in RH.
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
            raise RuntimeError(f"No archive file under {ARCHIVE_DIR / DATASTREAM[:3] / DATASTREAM} "
                               f"for {day}, and ARM_USERNAME/ARM_PASSWORD are not set for ARM Live download.")
        out.mkdir(parents=True, exist_ok=True)
        try:
            files = [Path(f) for f in act.discovery.download_arm_data(
                user, token, DATASTREAM, f"{day:%Y-%m-%d}", f"{day:%Y-%m-%d}",
                output=str(out)) or []]
        except Exception as e:
            raise RuntimeError(f"ARM Live download failed for {day}: {e}")
    return files


def pull_day(day: date, context_vars=()) -> tuple:
    """Read nsametC1.b1 for ``day`` from the archive; return (DataFrame, source files).
    The frame has ``rh_mean`` first, then whichever ``context_vars`` exist in the file;
    rows with no ``rh_mean`` are dropped."""
    import xarray as xr

    files = find_archive_files(day)
    if files:
        print(f"  reading {files[0]}")
    else:
        print(f"  not in archive ({ARCHIVE_DIR / DATASTREAM[:3] / DATASTREAM}); trying ARM Live")
        files = download_day(day)
    if not files:
        raise RuntimeError(f"No {DATASTREAM} data available for {day}.")
    frames = []
    for f in files:  # normally one file per day; tolerate several
        with xr.open_dataset(f) as ds:
            data, missing = {VARIABLE: ds[VARIABLE].to_series()}, []
            same_dims = lambda v: v in ds and ds[v].dims == ds[VARIABLE].dims
            for v in context_vars:
                if v == VARIABLE:
                    continue
                if v in DERIVED_VARS and not same_dims(v):
                    srcs, fn = DERIVED_VARS[v]
                    if all(same_dims(x) for x in srcs):
                        data[v] = fn(*(ds[x].to_series() for x in srcs))
                        continue
                if same_dims(v):
                    data[v] = ds[v].to_series()
                else:
                    missing.append(v)
            if missing:
                print(f"  context variable(s) not in {Path(f).name}: {', '.join(missing)}",
                      file=sys.stderr)
            frames.append(pd.DataFrame(data))
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    df = df[(df.index >= pd.Timestamp(day)) & (df.index < pd.Timestamp(day) + pd.Timedelta(days=1))]
    return df.dropna(subset=[VARIABLE]), [Path(f) for f in files]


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
    """Parse the first JSON object in the reply (tolerates fences/extra text)."""
    i = text.find("{")
    if i < 0:
        raise ValueError(f"no JSON in LLM reply: {text[:200]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text[i:])
    return obj.get("spikes", [])


def deviation(series: pd.Series, a, b, context=timedelta(minutes=5)) -> float:
    """Largest |value - median of surrounding samples| inside [a, b]."""
    inside = series[a:b]
    around = pd.concat([series[a - context:a - timedelta(seconds=1)],
                        series[b + timedelta(seconds=1):b + context]])
    if inside.empty or around.empty:
        return 0.0
    return float((inside - around.median()).abs().max())


def format_chunk(chunk: pd.DataFrame) -> tuple:
    """Return (header, data lines) for a chunk: time, RH, then any context columns."""
    cols = list(chunk.columns)
    header = ",".join(["timestamp"] + cols)
    lines = []
    for t, row in chunk.iterrows():
        vals = [f"{row[VARIABLE]:.1f}"] + ["" if pd.isna(row[c]) else f"{row[c]:.2f}" for c in cols[1:]]
        lines.append(",".join([f"{t:{FMT}}"] + vals))
    return header, "\n".join(lines)


def detect_chunk(chunk, noise: float) -> list:
    """``chunk`` is a DataFrame (rh_mean first, optional context columns) or an rh Series."""
    if isinstance(chunk, pd.Series):
        chunk = chunk.to_frame(VARIABLE)
    series = chunk[VARIABLE]
    header, data = format_chunk(chunk)
    ctx = list(chunk.columns[1:])
    prompt = PROMPT.format(datastream=DATASTREAM, start=f"{series.index[0]:{FMT}}",
                           end=f"{series.index[-1]:{FMT}}", data=data, header=header,
                           context_note=CONTEXT_NOTE.format(cols=", ".join(ctx)) if ctx else "",
                           noise=noise, thresh=max(10 * noise, 3.0))
    spikes = []
    for s in parse_spikes(ask_llm(prompt)):
        try:
            a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
        except (KeyError, ValueError):
            continue
        # Snap to real samples; drop hallucinated times outside the chunk.
        if b < a or a < series.index[0] or b > series.index[-1]:
            continue
        # The model's arithmetic is unreliable: verify the claimed deviation.
        if deviation(series, a, b) < max(10 * noise, 3.0):
            continue
        spikes.append({"start": a, "end": b, "reason": str(s.get("reason", ""))})
    return spikes


def detect_day(data, workers: int = 4) -> list:
    """Flag spikes in one day: overlapping chunks are sent to the LLM concurrently.
    ``data`` is a DataFrame (rh_mean + optional context columns) or an rh Series."""
    from concurrent.futures import ThreadPoolExecutor

    if isinstance(data, pd.Series):
        data = data.to_frame(VARIABLE)
    series = data[VARIABLE]
    noise = float(series.diff().abs().median())  # robust per-day noise scale
    step = timedelta(minutes=CHUNK_MIN - OVERLAP_MIN)
    chunks, t0 = [], series.index[0]
    while t0 <= series.index[-1]:
        c = data[(data.index >= t0) & (data.index < t0 + timedelta(minutes=CHUNK_MIN))]
        if len(c) > 2:
            chunks.append(c)
        t0 += step

    def run(c):
        try:
            return detect_chunk(c, noise), None
        except Exception as e:  # keep going; report the failed chunk
            return [], f"chunk {c.index[0]:%H:%M} failed: {e}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(run, chunks))
    errors = [e for _, e in results if e]
    for e in errors:
        print(f"  {e}", file=sys.stderr)
    if errors:
        print(f"WARNING: {len(errors)}/{len(chunks)} chunks failed; results incomplete.", file=sys.stderr)
    if chunks and len(errors) == len(chunks):
        raise RuntimeError(f"All LLM requests failed ({errors[0]})")
    return merge([sp for found, _ in results for sp in found])


def merge(spikes: list, gap=timedelta(minutes=1)) -> list:
    out = []
    for s in sorted(spikes, key=lambda x: x["start"]):
        if out and s["start"] <= out[-1]["end"] + gap:
            out[-1]["end"] = max(out[-1]["end"], s["end"])
            out[-1]["reason"] = out[-1]["reason"] or s["reason"]
        else:
            out.append(dict(s))
    return out


def context_stats(data: pd.DataFrame, spike: dict) -> dict:
    """How far each context variable moved inside a flagged window, as a multiple of its
    own typical minute-to-minute change that day (same 'deviation from surrounding
    median' measure used to validate the RH spike). ~1 means nothing unusual; a large
    value means that variable jumped too, so the RH change may be real weather."""
    out = {}
    for v in data.columns[1:]:
        x = data[v].dropna()
        if x.empty:
            continue
        noise = float(x.diff().abs().median())
        if not noise > 0:  # zero-inflated (e.g. precip rate): fall back to the std
            noise = float(x.std())
        out[v] = round(deviation(x, spike["start"], spike["end"]) / noise, 1) if noise > 0 else 0.0
    return out


# --- 3/4. scoring -----------------------------------------------------------
def truth_for_day(day: date) -> list:
    if not LABELS_CSV.exists():
        return []
    with open(LABELS_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["datastream"] == DATASTREAM]
    w = [(pd.Timestamp(r["start_time"]), pd.Timestamp(r["end_time"])) for r in rows]
    return [(a, b) for a, b in w if a.date() == day]


def label_range():
    """(first, last) day covered by labels.csv for this datastream, or None.
    Inside this span, a day with no label means 'no spikes'; outside it is unknown."""
    if not LABELS_CSV.exists():
        return None
    with open(LABELS_CSV) as f:
        d = [pd.Timestamp(r["start_time"]).date() for r in csv.DictReader(f)
             if r["datastream"] == DATASTREAM]
    return (min(d), max(d)) if d else None


def score(pred: list, truth: list, tol=timedelta(minutes=2)) -> dict:
    hit = lambda p, t: p["start"] <= t[1] + tol and p["end"] >= t[0] - tol
    tp = sum(any(hit(p, t) for t in truth) for p in pred)
    return {"true_labels": len(truth), "flagged": len(pred), "true_positives": tp,
            "false_positives": len(pred) - tp,
            "missed": sum(not any(hit(p, t) for p in pred) for t in truth)}


# --- 5. QC bit output ------------------------------------------------------
QC_VAR = f"qc_{VARIABLE}"
QC_DESC = "Relative humidity spike flagged as suspect by LLM anomaly detection ({model})."


def next_qc_bit(attrs: dict) -> int:
    """First unused bit number in the file's qc_bit_N_description global attributes."""
    used = [int(m.group(1)) for k in attrs if (m := re.fullmatch(r"qc_bit_(\d+)_description", k))]
    return max(used, default=0) + 1


def write_qc_file(src: Path, spikes: list, out_dir: Path) -> tuple:
    """Copy ``src`` to ``out_dir`` with a new 'suspect' bit set in qc_rh_mean over every
    flagged window (OR-ed with existing bits). Returns (path, bit, n_samples_flagged).
    The source file is never modified."""
    import numpy as np
    import xarray as xr

    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / src.name
    if dst.resolve() == src.resolve():
        raise RuntimeError("output directory must differ from the source directory")
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    if QC_VAR not in ds:
        raise RuntimeError(f"{src.name} has no {QC_VAR}")
    bit = next_qc_bit(ds.attrs)
    mask = np.zeros(ds.sizes["time"], dtype=bool)
    for sp in spikes:
        mask |= (ds["time"].values >= np.datetime64(sp["start"])) & \
                (ds["time"].values <= np.datetime64(sp["end"]))
    qc = ds[QC_VAR]
    qc.values = (qc.values.astype("int64") | (mask.astype("int64") << (bit - 1))).astype(qc.dtype)
    ds.attrs[f"qc_bit_{bit}_description"] = QC_DESC.format(model=LLM_MODEL)
    ds.attrs[f"qc_bit_{bit}_assessment"] = "Indeterminate"  # ARM's 'suspect'
    ds.to_netcdf(dst, unlimited_dims=["time"] if "time" in ds.dims else None)
    return dst, bit, int(mask.sum())


# --- 6. single day / batch -------------------------------------------------
def process_day(day: date, workers: int, out_dir, context_vars=()) -> dict:
    data, files = pull_day(day, context_vars)
    series = data[VARIABLE]
    spikes = detect_day(data, workers)
    ctx = [context_stats(data, sp) for sp in spikes] if len(data.columns) > 1 else [{} for _ in spikes]
    truth = truth_for_day(day)
    rng = label_range()
    scored = bool(rng and rng[0] <= day <= rng[1])  # unlabeled in-range day => truth is "none"
    rec = {"day": str(day), "model": LLM_MODEL, "scored": scored,
           "flagged": [{"start": f"{s['start']:{FMT}}", "end": f"{s['end']:{FMT}}",
                        "reason": s["reason"],
                        "max": float(series[s["start"]:s["end"]].max()),
                        "min": float(series[s["start"]:s["end"]].min()),
                        **({"context": c} if c else {})} for s, c in zip(spikes, ctx)],
           "context_vars": list(data.columns[1:]),
           "truth": [{"start": f"{a:{FMT}}", "end": f"{b:{FMT}}"} for a, b in truth],
           "score": score(spikes, truth) if scored else None, "qc_files": []}
    if out_dir:
        for f in files:
            dst, bit, n = write_qc_file(f, spikes, out_dir)
            rec["qc_files"].append({"path": str(dst), "bit": bit, "samples_flagged": n})
    return rec


def parse_days(args) -> list:
    days = {datetime.strptime(d, "%Y-%m-%d").date() for d in args.days}
    for path in args.days_file or []:
        days |= {datetime.strptime(l.split("#")[0].strip(), "%Y-%m-%d").date()
                 for l in Path(path).read_text().splitlines() if l.split("#")[0].strip()}
    if args.start:
        a = datetime.strptime(args.start, "%Y-%m-%d").date()
        b = datetime.strptime(args.end or args.start, "%Y-%m-%d").date()
        days |= {a + timedelta(n) for n in range((b - a).days + 1)}
    if args.label_range:
        rng = label_range()
        if not rng:
            sys.exit(f"no {DATASTREAM} labels found in {LABELS_CSV}")
        days |= {rng[0] + timedelta(n) for n in range((rng[1] - rng[0]).days + 1)}
    if args.labelled:
        if not LABELS_CSV.exists():
            sys.exit(f"labels file not found: {LABELS_CSV}")
        with open(LABELS_CSV) as f:
            days |= {pd.Timestamp(r["start_time"]).date() for r in csv.DictReader(f)
                     if r["datastream"] == DATASTREAM}
    return sorted(days)


def print_day(rec: dict):
    print(f"\n{rec['day']}: {len(rec['flagged'])} suspect window(s)")
    for s in rec["flagged"]:
        print(f"  {s['start']} -> {s['end']}  (max {s['max']:.1f}%, min {s['min']:.1f}%)  {s['reason']}")
        if s.get("context"):
            print("    context (x typical change): " + ", ".join(f"{v}={x}" for v, x in s["context"].items()))
    if rec["scored"]:
        print("  truth:", ", ".join(f"{t['start']} - {t['end']}" for t in rec["truth"]) or "no spikes")
        print("  score:", rec["score"])
    else:
        print("  (outside the labels.csv date range: no ground truth, not scored)")
    for q in rec["qc_files"]:
        print(f"  wrote {q['path']}  (bit {q['bit']} set on {q['samples_flagged']} samples)")


def summarize(recs: list) -> dict:
    """Window-level and day-level metrics over scored days. Unlabeled days inside the
    labels.csv date range count as 'no spikes' (so flags there are false positives)."""
    sc = [r for r in recs if r["scored"]]
    keys = ("true_labels", "flagged", "true_positives", "false_positives", "missed")
    t = {k: sum(r["score"][k] for r in sc) for k in keys}
    t["precision"] = t["true_positives"] / t["flagged"] if t["flagged"] else None
    t["recall"] = (t["true_labels"] - t["missed"]) / t["true_labels"] if t["true_labels"] else None
    spike_days = [r for r in sc if r["truth"]]
    clean_days = [r for r in sc if not r["truth"]]
    t["days_scored"], t["days_unscored"] = len(sc), len(recs) - len(sc)
    t["clean_days"] = len(clean_days)
    t["clean_days_correct"] = sum(not r["flagged"] for r in clean_days)  # true negatives
    t["clean_days_with_false_flags"] = len(clean_days) - t["clean_days_correct"]
    t["spike_days_detected"] = sum(r["score"]["true_positives"] > 0 for r in spike_days)
    t["spike_days"] = len(spike_days)
    return t


def json_payload(recs: list, failed: list) -> dict:
    """Build the JSON output shared by aggregate and per-day files."""
    return {"datastream": DATASTREAM, "variable": VARIABLE, "model": LLM_MODEL,
            "context_vars": sorted({v for r in recs for v in r.get("context_vars", [])}),
            "days": recs, "failed": failed,
            "summary": summarize(recs) if recs else {}}


def write_day_json(out_dir: Path, day: date, rec=None, error=None):
    """Write one day's result using the same top-level structure as --json."""
    recs = [rec] if rec else []
    failed = [{"day": str(day), "error": error}] if error else []
    path = out_dir / f"{day:%Y-%m-%d}.json"
    path.write_text(json.dumps(json_payload(recs, failed), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("days", nargs="*", metavar="YYYY-MM-DD", help="one or more days")
    ap.add_argument("--start", help="first day of a range (YYYY-MM-DD)")
    ap.add_argument("--end", help="last day of the range (default: --start)")
    ap.add_argument("--days-file", action="append", help="file with one YYYY-MM-DD per line")
    ap.add_argument("--labelled", action="store_true",
                    help=f"add every day that has a {DATASTREAM} window in labels.csv")
    ap.add_argument("--label-range", action="store_true",
                    help="every day from the first to last label (unlabeled days = no spikes)")
    ap.add_argument("--workers", type=int, default=4, help="concurrent LLM requests per day")
    ap.add_argument("--context", action="store_true",
                    help="show the LLM other met variables too (" + ", ".join(DEFAULT_CONTEXT_VARS) + ")")
    ap.add_argument("--context-vars", metavar="VAR[,VAR...]",
                    help="comma-separated nsametC1.b1 variables to show the LLM (implies --context)")
    ap.add_argument("--out-dir", help="write copies of the met files with the new RH QC bit here")
    ap.add_argument("--json", help="write all results to this JSON file")
    ap.add_argument("--json-dir", help="write a separate YYYY-MM-DD.json result for each day to this directory")
    args = ap.parse_args()
    days = parse_days(args)
    if not days:
        ap.error("no days given (use positional days, --start/--end, --days-file or --labelled)")
    context_vars = []
    if args.context_vars:
        context_vars = [v.strip() for v in args.context_vars.split(",") if v.strip()]
    elif args.context:
        context_vars = list(DEFAULT_CONTEXT_VARS)
    out_dir = Path(args.out_dir) if args.out_dir else None
    json_dir = Path(args.json_dir) if args.json_dir else None
    if json_dir:
        json_dir.mkdir(parents=True, exist_ok=True)

    print(f"{DATASTREAM} {VARIABLE}: {len(days)} day(s), model {LLM_MODEL} at {LLM_BASE_URL}")
    if context_vars:
        print(f"context variables: {', '.join(context_vars)}")
    recs, failed = [], []
    for i, day in enumerate(days, 1):
        print(f"[{i}/{len(days)}] {day} ...", flush=True)
        try:
            rec = process_day(day, args.workers, out_dir, context_vars)
        except Exception as e:  # one bad day must not stop the batch
            print(f"  FAILED: {e}", file=sys.stderr)
            failed.append({"day": str(day), "error": str(e)})
            if json_dir:
                write_day_json(json_dir, day, error=str(e))
            continue
        recs.append(rec)
        print_day(rec)
        if json_dir:
            write_day_json(json_dir, day, rec=rec)

    summary = summarize(recs) if recs else {}
    if len(days) > 1 or failed:
        print(f"\n=== Summary: {len(recs)} ok, {len(failed)} failed ===")
        print(summary)
        for f in failed:
            print(f"  failed {f['day']}: {f['error']}")
    if args.json:
        Path(args.json).write_text(json.dumps(json_payload(recs, failed), indent=2))
    if failed and not recs:
        sys.exit(1)


if __name__ == "__main__":
    main()
