#!/usr/bin/env python3
"""Aligned 4-way interleaved benchmark suite for bvar-silicon on Apple Silicon.

Compares on identical binary input `data/bvar_input.bin` (8-var US FRED macro panel,
500-point GLP marginal likelihood grid + 2,000 exact NIW posterior draws + 8x8x21 IRFs +
12-quarter predictive density forecasts):
  1. `dist/bvar_arm64`  (Raw ARM64+NEON Mach-O, <= 64 KiB, 0 libc, 0 libm)
  2. `dist/bvar_c_simd` (Matched explicit <arm_neon.h> C, clang -O3 -mcpu=native)
  3. `dist/bvar_c`      (Matched scalar C, clang -O3 -mcpu=native)
  4. Python + SciPy     (Independent `scipy.linalg` + `scipy.special.gammaln` + `numpy`)

Protocol: 2 warmup rounds + 7 interleaved measured rounds (cyclic order rotation per round
to cancel thermal/clock drift), recording compute-only CNTVCT_EL0 / perf_counter and
end-to-end wall-clock dispersion (`min`, `p25`, `median`, `p75`, `iqr`, `max`).
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import subprocess
import tempfile
import time

import numpy as np

from scripts.bvar_oracle import read_bvar_input, read_bvar_output, run_bvar_scipy

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM64 = ROOT / "dist" / "bvar_arm64"
BIN_C = ROOT / "dist" / "bvar_c"
BIN_C_SIMD = ROOT / "dist" / "bvar_c_simd"
INPUT_BIN = ROOT / "data" / "bvar_input.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

N_WARMUP = 2
N_ROUNDS = 7


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    p25 = float(np.quantile(arr, 0.25))
    p50 = float(np.quantile(arr, 0.50))
    p75 = float(np.quantile(arr, 0.75))
    return {
        "min": float(np.min(arr)),
        "p25": p25,
        "median": p50,
        "p75": p75,
        "iqr": p75 - p25,
        "max": float(np.max(arr)),
    }


def _run_native(binary: pathlib.Path, out_path: pathlib.Path) -> tuple[dict, float]:
    t0 = time.perf_counter()
    subprocess.run([str(binary), str(INPUT_BIN), str(out_path)], check=True, capture_output=True)
    wall_ms = 1000.0 * (time.perf_counter() - t0)
    return read_bvar_output(out_path), wall_ms


def _binary_metrics() -> dict:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    neon_re = re.compile(
        r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp|"
        r"dup|fcmge|fcmeq|bsl|fcvtns|scvtf|shl|ushr|add|sub|and|orr|eor|mov|ins|umov)\.(2d|16b|d)\b"
    )
    svcs = re.findall(r"\bsvc\s+#0x80\b", dis)
    return {
        "total_bytes": BIN_ARM64.stat().st_size,
        "instruction_count": len(insn_lines),
        "neon_opcode_count": len(neon_re.findall(dis)),
        "svc_syscall_count": len(svcs),
    }


def main() -> None:
    inp = read_bvar_input(INPUT_BIN)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    engines = ["bvar_arm64", "bvar_c_simd", "bvar_c", "python_scipy"]
    compute_ms: dict[str, list[float]] = {e: [] for e in engines}
    grid_ms: dict[str, list[float]] = {e: [] for e in engines}
    sim_ms: dict[str, list[float]] = {e: [] for e in engines}
    wall_ms: dict[str, list[float]] = {e: [] for e in engines}

    last_out: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        bin_map = {"bvar_arm64": BIN_ARM64, "bvar_c_simd": BIN_C_SIMD, "bvar_c": BIN_C}

        for r in range(N_WARMUP + N_ROUNDS):
            order = engines[r % len(engines) :] + engines[: r % len(engines)]
            for eng in order:
                if eng == "python_scipy":
                    t0 = time.perf_counter()
                    res = run_bvar_scipy(inp, simulate=True)
                    w_ms = 1000.0 * (time.perf_counter() - t0)
                    last_out[eng] = res
                    if r >= N_WARMUP:
                        compute_ms[eng].append(res["compute_ms"])
                        grid_ms[eng].append(res["grid_ms"])
                        sim_ms[eng].append(res["sim_ms"])
                        wall_ms[eng].append(w_ms)
                else:
                    res, w_ms = _run_native(bin_map[eng], tmp / f"{eng}.out.bin")
                    last_out[eng] = res
                    if r >= N_WARMUP:
                        compute_ms[eng].append(res["compute_ms"])
                        grid_ms[eng].append(res["grid_ms"])
                        sim_ms[eng].append(res["sim_ms"])
                        wall_ms[eng].append(w_ms)

    arm = last_out["bvar_arm64"]
    cs = last_out["bvar_c_simd"]
    c_sc = last_out["bvar_c"]
    py = last_out["python_scipy"]

    disp_compute = {e: _stats(compute_ms[e]) for e in engines}
    disp_grid = {e: _stats(grid_ms[e]) for e in engines}
    disp_sim = {e: _stats(sim_ms[e]) for e in engines}
    disp_wall = {e: _stats(wall_ms[e]) for e in engines}

    py_med = disp_compute["python_scipy"]["median"]
    arm_med = disp_compute["bvar_arm64"]["median"]
    cs_med = disp_compute["bvar_c_simd"]["median"]
    c_med = disp_compute["bvar_c"]["median"]

    # Extract 2D marginal likelihood slice at optimal alpha_decay for chart plotting
    grid_arr = inp["grid"]
    best_lam, best_alp, best_mu, best_dsur = (float(x) for x in grid_arr[arm["best_idx"]])
    alp_mask = np.isclose(grid_arr[:, 1], best_alp)
    lambdas_u = sorted({float(v) for v in grid_arr[alp_mask, 0]})
    mus_u = sorted({float(v) for v in grid_arr[alp_mask, 2]})
    lml_surface = np.zeros((len(mus_u), len(lambdas_u)), dtype=np.float64)
    for g in np.where(alp_mask)[0]:
        li = lambdas_u.index(float(grid_arr[g, 0]))
        mi = mus_u.index(float(grid_arr[g, 2]))
        lml_surface[mi, li] = float(arm["log_ml"][g])

    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    results = {
        "hardware": {
            "chip": chip,
            "arch": platform.machine(),
            "os": platform.platform(),
            "cntfrq_hz": int(arm["cntfrq"]),
            "clang_version": clang_v,
        },
        "protocol": {
            "warmup_rounds": N_WARMUP,
            "measured_rounds": N_ROUNDS,
            "interleaved": True,
            "timer_native": "CNTVCT_EL0 (24 MHz architectural counter, pre-allocated buffers)",
            "timer_python": "time.perf_counter() (compute-only inside run_bvar_scipy)",
        },
        "binary": _binary_metrics(),
        "dataset": {
            "sample_start": manifest["sample_start"],
            "estimation_start": manifest["estimation_start"],
            "sample_end": manifest["sample_end"],
            "T": inp["T"],
            "T_eff": inp["T_eff"],
            "K": inp["K"],
            "p": inp["p"],
            "M": inp["M"],
            "n_grid": inp["n_grid"],
            "n_draws": inp["n_draws"],
            "H_irf": inp["H_irf"],
            "H_fcst": inp["H_fcst"],
            "variables": [v["name"] for v in manifest["variables"]],
        },
        "glp_optimum": {
            "best_idx": int(arm["best_idx"]),
            "lambda": best_lam,
            "alpha_decay": best_alp,
            "mu_soc": best_mu,
            "delta_sur": best_dsur,
            "log_ml": float(arm["best_log_ml"]),
            "d_post": float(arm["d_post"]),
        },
        "timings_ms": {
            "compute_median": {e: disp_compute[e]["median"] for e in engines},
            "grid_median": {e: disp_grid[e]["median"] for e in engines},
            "sim_median": {e: disp_sim[e]["median"] for e in engines},
            "wall_median": {e: disp_wall[e]["median"] for e in engines},
        },
        "dispersion_ms": {
            "compute": disp_compute,
            "grid": disp_grid,
            "sim": disp_sim,
            "wall": disp_wall,
        },
        "speedups": {
            "arm64_vs_python_compute": py_med / arm_med,
            "c_simd_vs_python_compute": py_med / cs_med,
            "c_vs_python_compute": py_med / c_med,
            "arm64_vs_c_compute": c_med / arm_med,
            "arm64_vs_c_simd_compute": cs_med / arm_med,
        },
        "parity": {
            "arm64_vs_scipy": {
                "best_idx_exact": bool(arm["best_idx"] == py["best_idx"]),
                "max_abs_psi": float(np.max(np.abs(arm["psi"] - py["psi"]))),
                "abs_best_log_ml": float(abs(arm["best_log_ml"] - py["best_log_ml"])),
                "max_abs_log_ml_500": float(np.max(np.abs(arm["log_ml"] - py["log_ml"]))),
                "max_rel_log_ml_500": float(np.max(np.abs(arm["log_ml"] - py["log_ml"]) / np.abs(py["log_ml"]))),
                "max_abs_B_post": float(np.max(np.abs(arm["B_post"] - py["B_post"]))),
                "max_abs_S_post": float(np.max(np.abs(arm["S_post"] - py["S_post"]))),
                "max_rel_S_post": float(
                    np.max(np.abs(arm["S_post"] - py["S_post"]) / np.maximum(1.0, np.abs(py["S_post"])))
                ),
                "max_abs_Sigma_mean": float(np.max(np.abs(arm["Sigma_post_mean"] - py["Sigma_post_mean"]))),
                "max_abs_Omega_post": float(np.max(np.abs(arm["Omega_post"] - py["Omega_post"]))),
            },
            "arm64_vs_c_simd_seeded_2000": {
                "max_abs_log_ml_500": float(np.max(np.abs(arm["log_ml"] - cs["log_ml"]))),
                "max_abs_B_post": float(np.max(np.abs(arm["B_post"] - cs["B_post"]))),
                "max_abs_irf_bands": float(np.max(np.abs(arm["irf_bands"] - cs["irf_bands"]))),
                "max_abs_fcst_bands": float(np.max(np.abs(arm["fcst_bands"] - cs["fcst_bands"]))),
            },
            "arm64_vs_c_seeded_2000": {
                "max_abs_log_ml_500": float(np.max(np.abs(arm["log_ml"] - c_sc["log_ml"]))),
                "max_abs_irf_bands": float(np.max(np.abs(arm["irf_bands"] - c_sc["irf_bands"]))),
                "max_abs_fcst_bands": float(np.max(np.abs(arm["fcst_bands"] - c_sc["fcst_bands"]))),
            },
            "arm64_vs_scipy_mc_class_c": {
                "max_abs_irf_p50": float(np.max(np.abs(arm["irf_bands"][:, :, :, 2] - py["irf_bands"][:, :, :, 2]))),
                "max_abs_fcst_p50": float(np.max(np.abs(arm["fcst_bands"][:, :, 2] - py["fcst_bands"][:, :, 2]))),
            },
        },
        "series": {
            "lambdas": lambdas_u,
            "mus": mus_u,
            "log_ml_surface_at_best_alpha": lml_surface.tolist(),
            "horizons_irf": list(range(inp["H_irf"] + 1)),
            "irf_ff_shock": {
                "gdp_growth": arm["irf_bands"][:, 0, 6, :].tolist(),
                "inflation": arm["irf_bands"][:, 3, 6, :].tolist(),
                "unrate": arm["irf_bands"][:, 5, 6, :].tolist(),
                "fedfunds": arm["irf_bands"][:, 6, 6, :].tolist(),
            },
            "horizons_fcst": list(range(1, inp["H_fcst"] + 1)),
            "last_obs": {
                "gdp_growth": inp["Y_raw"][-8:, 0].tolist(),
                "inflation": inp["Y_raw"][-8:, 3].tolist(),
                "unrate": inp["Y_raw"][-8:, 5].tolist(),
                "fedfunds": inp["Y_raw"][-8:, 6].tolist(),
            },
            "fcst_bands": {
                "gdp_growth": arm["fcst_bands"][:, 0, :].tolist(),
                "inflation": arm["fcst_bands"][:, 3, :].tolist(),
                "unrate": arm["fcst_bands"][:, 5, :].tolist(),
                "fedfunds": arm["fcst_bands"][:, 6, :].tolist(),
            },
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for e in engines:
        c = disp_compute[e]
        g = disp_grid[e]["median"]
        s = disp_sim[e]["median"]
        print(f"  {e:14s}: compute={c['median']:6.2f} ms [IQR {c['iqr']:4.2f}] (grid={g:5.2f} + sim={s:6.2f})  wall={disp_wall[e]['median']:6.2f} ms")
    print(
        f"  Speedups vs SciPy: arm64={results['speedups']['arm64_vs_python_compute']:.2f}x, "
        f"c_simd={results['speedups']['c_simd_vs_python_compute']:.2f}x, "
        f"c={results['speedups']['c_vs_python_compute']:.2f}x"
    )


if __name__ == "__main__":
    main()
