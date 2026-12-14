"""Offline tests for the context-variable support in rh_spike_workflow."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rh_spike_workflow as w


def make_frame(n=240):
    idx = pd.date_range("2020-10-01", periods=n, freq="min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "rh_mean": 80 + rng.normal(0, 0.1, n),
        "temp_mean": 10 + rng.normal(0, 0.05, n),
        "wspd_arith_mean": 3 + rng.normal(0, 0.1, n),
    }, index=idx)
    df.iloc[100:102, 0] += 12   # RH-only spike
    df.iloc[100:102, 1] += 4    # temperature moves with it
    return df


def test_prompt_without_context_is_unchanged_format():
    df = make_frame()
    header, data = w.format_chunk(df[["rh_mean"]])
    assert header == "timestamp,rh_mean"
    assert data.splitlines()[0].count(",") == 1


def test_format_chunk_adds_context_columns_and_blanks_nan():
    df = make_frame().iloc[:3].copy()
    df.iloc[1, 1] = np.nan
    header, data = w.format_chunk(df)
    assert header == "timestamp,rh_mean,temp_mean,wspd_arith_mean"
    rows = data.splitlines()
    assert all(r.count(",") == 3 for r in rows)
    assert rows[1].split(",")[2] == ""


def test_detect_chunk_sends_context_note_and_columns(monkeypatch):
    df = make_frame().iloc[:120]
    sent = []
    monkeypatch.setattr(w, "ask_llm", lambda p: sent.append(p) or '{"spikes": []}')
    assert w.detect_chunk(df, 0.15) == []
    assert "timestamp,rh_mean,temp_mean,wspd_arith_mean" in sent[0]
    assert "temp_mean, wspd_arith_mean" in sent[0]
    w.detect_chunk(df[["rh_mean"]], 0.15)
    assert "other columns" not in sent[1]


def test_detect_chunk_accepts_plain_series(monkeypatch):
    df = make_frame().iloc[:120]
    monkeypatch.setattr(w, "ask_llm", lambda p: '{"spikes": []}')
    assert w.detect_chunk(df["rh_mean"], 0.15) == []


def test_context_stats_flags_comoving_variable_only():
    df = make_frame()
    sp = {"start": df.index[100], "end": df.index[101]}
    ctx = w.context_stats(df, sp)
    assert set(ctx) == {"temp_mean", "wspd_arith_mean"}
    assert ctx["temp_mean"] > 10
    assert ctx["wspd_arith_mean"] < 10


def test_specific_humidity_value():
    # 1 kPa vapor pressure at 101.325 kPa total is ~6.2 g/kg
    assert abs(w.specific_humidity(1.0, 101.325) - 6.2) < 0.1


def test_default_context_is_dewpoint_specific_humidity_wind():
    assert w.DEFAULT_CONTEXT_VARS == ["dew_point_mean", "specific_humidity", "wspd_arith_mean"]


def test_pull_day_derives_specific_humidity(monkeypatch, tmp_path):
    import xarray as xr
    idx = pd.date_range("2020-10-01", periods=5, freq="min")
    ds = xr.Dataset({
        "rh_mean": ("time", [80.0] * 5), "dew_point_mean": ("time", [2.0] * 5),
        "wspd_arith_mean": ("time", [3.0] * 5),
        "vapor_pressure_mean": ("time", [0.7] * 5), "atmos_pressure": ("time", [101.0] * 5),
    }, coords={"time": idx})
    f = tmp_path / "nsametC1.b1.20201001.000000.nc"
    ds.to_netcdf(f)
    monkeypatch.setattr(w, "find_archive_files", lambda day: [f])
    df, _ = w.pull_day(pd.Timestamp("2020-10-01").date(), w.DEFAULT_CONTEXT_VARS + ["nope"])
    assert list(df.columns) == ["rh_mean", "dew_point_mean", "specific_humidity", "wspd_arith_mean"]
    assert abs(df["specific_humidity"].iloc[0] - w.specific_humidity(0.7, 101.0)) < 1e-9
