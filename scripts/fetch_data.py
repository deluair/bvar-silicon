#!/usr/bin/env python3
"""Fetch real primary-source 8-variable US quarterly macroeconomic panel from FRED.

8-variable US quarterly macroeconomic BVAR panel from FRED (conjugate NIW Minnesota,
BGR 2010 eq. 9 Sum-of-Coefficients, and Sims 1993 Single-Unit-Root framework):
  0. GDPC1    : Real Gross Domestic Product (Quarterly, Chained 2017 $, SAAR) -> 400 * dln(GDPC1) (ann. %)
  1. PCECC96  : Real Personal Consumption Expenditures (Quarterly, Chained 2017 $, SAAR) -> 400 * dln(PCECC96)
  2. GPDIC1   : Real Gross Private Domestic Investment (Quarterly, Chained 2017 $, SAAR) -> 400 * dln(GPDIC1)
  3. GDPDEF   : GDP Implicit Price Deflator (Quarterly, Index 2017=100, SA) -> 400 * dln(GDPDEF) (ann. inflation %)
  4. PAYEMS   : All Employees, Total Nonfarm (Monthly, Thousands, SA) -> qtr mean -> 400 * dln(PAYEMS)
  5. UNRATE   : Unemployment Rate (Monthly, Percent, SA) -> quarterly mean (%)
  6. FEDFUNDS : Effective Federal Funds Rate (Monthly, Percent, NSA) -> quarterly mean (%)
  7. GS10     : 10-Year Treasury Constant Maturity Rate (Monthly, Percent, NSA) -> quarterly mean (%)

Prior own-first-lag mean delta_i follows BGR (2010, data section & appendix): delta_i = 0
for differenced annualized growth rates (0..4) and delta_i = 1 for persistent level rates (5..7).

End-of-sample missingness is inspected explicitly and never silently dropped:
the latest contiguous quarter with complete observations across all 8 series (3/3 months for
monthly series) is selected and every excluded trailing partial/missing quarter is recorded
in `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import pathlib
import struct
import subprocess
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

SERIES_SPEC = [
    ("GDPC1", "quarterly", "dlog400", "gdp_growth", "Annualized % Real GDP growth (400 * dln GDPC1)", 0.0),
    ("PCECC96", "quarterly", "dlog400", "pce_growth", "Annualized % Real PCE growth (400 * dln PCECC96)", 0.0),
    ("GPDIC1", "quarterly", "dlog400", "inv_growth", "Annualized % Real Investment growth (400 * dln GPDIC1)", 0.0),
    ("GDPDEF", "quarterly", "dlog400", "inflation", "Annualized % GDP Deflator inflation (400 * dln GDPDEF)", 0.0),
    ("PAYEMS", "monthly", "dlog400", "payroll_growth", "Annualized % Nonfarm Payroll growth (400 * dln PAYEMS)", 0.0),
    ("UNRATE", "monthly", "level", "unrate", "Quarterly mean Civilian Unemployment Rate (%)", 1.0),
    ("FEDFUNDS", "monthly", "level", "fedfunds", "Quarterly mean Effective Federal Funds Rate (%)", 1.0),
    ("GS10", "monthly", "level", "gs10", "Quarterly mean 10-Year Treasury Yield (%)", 1.0),
]

MAGIC_IN = 0x4256415230303031  # "BVAR0001"
START_QUARTER = (1959, 1)  # Pre-sample 1959Q1-1959Q4; VAR(4) estimation begins 1960Q1 (GLP 2015)
DEFAULT_P = 4
DEFAULT_H_IRF = 20
DEFAULT_H_FCST = 12
DEFAULT_N_DRAWS = 2000
DEFAULT_SEED = 0x4256415220261224
DEFAULT_VC_INTERCEPT = 10_000.0
DEFAULT_D0_EXTRA = 2  # d0 = K + 2 = 10


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_fred_csv(series_id: str) -> tuple[str, bytes]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    out = subprocess.check_output(["curl", "-4", "-fsSL", "--retry", "2", "--max-time", "30", url])
    if not out.startswith(b"observation_date,"):
        raise RuntimeError(f"Unexpected FRED CSV header for {series_id}: {out[:80]!r}")
    # Normalize to strict LF line endings for deterministic cross-platform SHA-256
    out_lf = out.replace(b"\r\n", b"\n")
    return url, out_lf


def parse_series(raw: bytes, freq: str) -> tuple[dict[tuple[int, int], float], list[str], list[str]]:
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    next(reader)
    missing_raw_dates: list[str] = []
    if freq == "quarterly":
        out: dict[tuple[int, int], float] = {}
        for row in reader:
            if len(row) < 2 or not row[1] or row[1] == ".":
                if row:
                    missing_raw_dates.append(row[0])
                continue
            dt = datetime.date.fromisoformat(row[0])
            out[(dt.year, (dt.month - 1) // 3 + 1)] = float(row[1])
        return out, missing_raw_dates, []

    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in reader:
        if len(row) < 2 or not row[1] or row[1] == ".":
            if row:
                missing_raw_dates.append(row[0])
            continue
        dt = datetime.date.fromisoformat(row[0])
        buckets[(dt.year, (dt.month - 1) // 3 + 1)].append(float(row[1]))
    out = {}
    partial_quarters: list[str] = []
    for (y, q), vals in sorted(buckets.items()):
        if len(vals) == 3:
            out[(y, q)] = sum(vals) / 3.0
        else:
            partial_quarters.append(f"{y}Q{q} ({len(vals)}/3 months)")
    return out, missing_raw_dates, partial_quarters


def build_glp_500_grid() -> list[tuple[float, float, float, float]]:
    """500-point GLP (2015) hyperparameter grid: 20 lambda x 5 alpha_decay x 5 mu (delta_sur = 1.0)."""
    # 20 log-spaced Minnesota tightness values from 0.05 to 2.00
    n_lam = 20
    lam_lo, lam_hi = math.log(0.05), math.log(2.0)
    lambdas = [math.exp(lam_lo + (lam_hi - lam_lo) * i / (n_lam - 1)) for i in range(n_lam)]
    alphas = [1.0, 1.5, 2.0, 2.5, 3.0]
    mus = [0.2, 0.5, 1.0, 2.0, 5.0]
    delta_sur = 1.0
    grid: list[tuple[float, float, float, float]] = []
    for lam in lambdas:
        for alp in alphas:
            for mu in mus:
                grid.append((lam, alp, mu, delta_sur))
    assert len(grid) == 500
    return grid


def next_quarter(y: int, q: int) -> tuple[int, int]:
    return (y + 1, 1) if q == 4 else (y, q + 1)


def prev_quarter(y: int, q: int) -> tuple[int, int]:
    return (y - 1, 4) if q == 1 else (y, q - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real primary-source FRED BVAR panel.")
    parser.add_argument("--refetch", action="store_true", help="Re-download raw FRED CSVs from network.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    raw_meta: dict[str, dict[str, object]] = {}
    parsed: dict[str, dict[tuple[int, int], float]] = {}
    fetched_any = False

    for sid, freq, _xfm, _name, _desc, _delta in SERIES_SPEC:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        raw_path = RAW_DIR / f"{sid}.csv"
        if args.refetch or not raw_path.exists():
            url, raw_b = fetch_fred_csv(sid)
            raw_path.write_bytes(raw_b)
            fetched_any = True
        else:
            raw_b = raw_path.read_bytes()
        qmap, missing_dates, partial_qtrs = parse_series(raw_b, freq)
        parsed[sid] = qmap
        ks = sorted(qmap.keys())
        raw_meta[sid] = {
            "url": url,
            "raw_file": f"data/raw/{sid}.csv",
            "frequency": freq,
            "bytes": len(raw_b),
            "sha256": sha256_bytes(raw_b),
            "complete_quarters": len(ks),
            "first_complete_quarter": f"{ks[0][0]}Q{ks[0][1]}",
            "last_complete_quarter": f"{ks[-1][0]}Q{ks[-1][1]}",
            "missing_raw_dates": missing_dates,
            "partial_quarters_excluded": partial_qtrs,
        }

    # Walk contiguously forward from START_QUARTER until the first quarter missing ANY series.
    # Never silently skip an internal missing quarter!
    all_keys = set.intersection(*(set(v.keys()) for v in parsed.values()))
    quarters: list[tuple[int, int]] = []
    cur = START_QUARTER
    while cur in all_keys:
        quarters.append(cur)
        cur = next_quarter(*cur)

    if len(quarters) < 200:
        raise RuntimeError(f"Contiguous sample too short: {len(quarters)} quarters")

    # Document explicitly why sampling stopped at `cur`
    missing_at_stop = [sid for sid, *_ in SERIES_SPEC if cur not in parsed[sid]]
    trailing_common = sorted(k for k in all_keys if k > cur)

    records: list[tuple[str, list[float]]] = []
    for y, q in quarters:
        py, pq = prev_quarter(y, q)
        vals: list[float] = []
        for sid, _freq, xfm, _name, _desc, _delta in SERIES_SPEC:
            raw_v = parsed[sid][(y, q)]
            if xfm == "dlog400":
                if (py, pq) not in parsed[sid]:
                    raise RuntimeError(f"Missing lagged quarter {py}Q{pq} for {sid}")
                prev_v = parsed[sid][(py, pq)]
                if raw_v <= 0.0 or prev_v <= 0.0:
                    raise RuntimeError(f"Non-positive value for {sid} at {y}Q{q}")
                vals.append(400.0 * math.log(raw_v / prev_v))
            else:
                vals.append(raw_v)
        records.append((f"{y}Q{q}", vals))

    # Write clean LF CSV
    csv_path = DATA_DIR / "us_macro_bvar.csv"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["quarter", *[spec[3] for spec in SERIES_SPEC]])
    for qstr, vals in records:
        writer.writerow([qstr, *[f"{v:.12f}" for v in vals]])
    csv_bytes = buf.getvalue().encode("utf-8")
    csv_path.write_bytes(csv_bytes)

    # Write packed FP64 binary input (128-byte header + Y[T*K] + prior_delta[K] + grid[500*4])
    T = len(records)
    K = len(SERIES_SPEC)
    grid = build_glp_500_grid()
    n_grid = len(grid)
    hdr = struct.pack(
        "<9QdQ5Q",
        MAGIC_IN,
        T,
        K,
        DEFAULT_P,
        n_grid,
        DEFAULT_N_DRAWS,
        DEFAULT_H_IRF,
        DEFAULT_H_FCST,
        DEFAULT_SEED,
        DEFAULT_VC_INTERCEPT,
        DEFAULT_D0_EXTRA,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == 128

    payload = bytearray(hdr)
    for _, vals in records:
        payload.extend(struct.pack(f"<{K}d", *vals))
    payload.extend(struct.pack(f"<{K}d", *[spec[5] for spec in SERIES_SPEC]))
    for lam, alp, mu, dsur in grid:
        payload.extend(struct.pack("<4d", lam, alp, mu, dsur))

    bin_path = DATA_DIR / "bvar_input.bin"
    bin_bytes = bytes(payload)
    bin_path.write_bytes(bin_bytes)

    manifest_path = DATA_DIR / "manifest.json"
    retrieved_utc: str | None = None
    if not fetched_any and manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("retrieved_utc"), str):
                retrieved_utc = existing["retrieved_utc"]
        except (OSError, ValueError):
            retrieved_utc = None
    if retrieved_utc is None:
        retrieved_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "dataset": "US Quarterly 8-Variable Macroeconomic Panel (FRED, BGR 2010 / GLP 2015 Conjugate NIW BVAR)",
        "data_provenance": "PRIMARY_SOURCE_FRED",
        "retrieved_utc": retrieved_utc,
        "sample_start": records[0][0],
        "estimation_start": records[DEFAULT_P][0],
        "sample_end": records[-1][0],
        "end_of_sample_audit": {
            "contiguous_stop_quarter": f"{cur[0]}Q{cur[1]}",
            "series_missing_at_stop_quarter": missing_at_stop,
            "trailing_quarters_after_gap_not_spliced": [f"{y}Q{q}" for y, q in trailing_common],
            "policy": "Zero silent deletion or interpolation; sample terminates at last contiguous complete quarter.",
        },
        "T": T,
        "K": K,
        "p": DEFAULT_P,
        "T_eff": T - DEFAULT_P,
        "M": K * DEFAULT_P + 1,
        "d0": K + DEFAULT_D0_EXTRA,
        "vc_intercept": DEFAULT_VC_INTERCEPT,
        "n_grid": n_grid,
        "grid_axes": {
            "lambda_count": 20,
            "lambda_range": [0.05, 2.0],
            "alpha_decay": [1.0, 1.5, 2.0, 2.5, 3.0],
            "mu_soc": [0.2, 0.5, 1.0, 2.0, 5.0],
            "delta_sur": 1.0,
        },
        "n_draws": DEFAULT_N_DRAWS,
        "H_irf": DEFAULT_H_IRF,
        "H_fcst": DEFAULT_H_FCST,
        "seed_hex": f"0x{DEFAULT_SEED:016x}",
        "variables": [
            {
                "index": i,
                "fred_id": spec[0],
                "frequency": spec[1],
                "transform": spec[2],
                "name": spec[3],
                "unit": spec[4],
                "prior_own_lag1_delta": spec[5],
            }
            for i, spec in enumerate(SERIES_SPEC)
        ],
        "sources": raw_meta,
        "outputs": {
            "csv": {
                "path": "data/us_macro_bvar.csv",
                "bytes": len(csv_bytes),
                "sha256": sha256_bytes(csv_bytes),
            },
            "binary": {
                "path": "data/bvar_input.bin",
                "bytes": len(bin_bytes),
                "sha256": sha256_bytes(bin_bytes),
                "format": "128B header + Y[T*K] + prior_delta[K] + grid[n_grid*4] (little-endian IEEE-754 FP64)",
            },
        },
        "citations": [
            "Litterman, R. B. (1986). Forecasting with Bayesian Vector Autoregressions — Five Years of Experience. Journal of Business & Economic Statistics, 4(1), 25-38.",
            "Doan, T., Litterman, R., & Sims, C. (1984). Forecasting and Conditional Projection Using Realistic Prior Distributions. Econometric Reviews, 3(1), 1-100.",
            "Sims, C. A. (1993). A Nine-Variable Probabilistic Macroeconomic Forecasting Model. In Business Cycles, Indicators, and Forecasting, NBER/University of Chicago Press, 179-212.",
            "Sims, C. A., & Zha, T. (1998). Bayesian Methods for Dynamic Multivariate Models. International Economic Review, 39(4), 949-968.",
            "Banbura, M., Giannone, D., & Reichlin, L. (2010). Large Bayesian Vector Auto Regressions. Journal of Applied Econometrics, 25(1), 71-92.",
            "Giannone, D., Lenza, M., & Primiceri, G. E. (2015). Prior Selection for Vector Autoregressions. Review of Economics and Statistics, 97(2), 436-451.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} ({T} quarters: {records[0][0]}..{records[-1][0]}, K={K}, T_eff={T-DEFAULT_P})")
    print(f"Stopped before {cur[0]}Q{cur[1]} (missing: {missing_at_stop}; trailing not spliced: {len(trailing_common)})")
    print(f"Wrote {bin_path} ({len(bin_bytes)} bytes, sha256={sha256_bytes(bin_bytes)[:16]}...)")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
