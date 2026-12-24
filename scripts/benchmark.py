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
end-to-end wall-clock dispersion (`min`, `p25`, `median`, `p75`, `iqr`, `max`), plus exact
paired median-run stage decomposition and posterior stability/diagnostics.
"""

from __future__ import annotations

import json
import math
import pathlib
import platform
import re
import subprocess
import tempfile
import time

import numpy as np
from scipy import linalg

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


def _ulp_diff(a: float, b: float) -> int:
    ia = int(np.float64(a).view(np.int64))
    ib = int(np.float64(b).view(np.int64))
    if ia < 0:
        ia = (1 << 63) - ia
    if ib < 0:
        ib = (1 << 63) - ib
    return abs(ia - ib)


def _run_native(binary: pathlib.Path, out_path: pathlib.Path) -> tuple[dict, float]:
    t0 = time.perf_counter()
    subprocess.run([str(binary), str(INPUT_BIN), str(out_path)], check=True, capture_output=True)
    wall_ms = 1000.0 * (time.perf_counter() - t0)
    return read_bvar_output(out_path), wall_ms


def _binary_metrics() -> dict:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    neon_arith_re = re.compile(
        r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp)\.2d\b"
    )
    neon_2d_re = re.compile(r"\.2d\b")
    neon_vec_re = re.compile(
        r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp|"
        r"dup|fcmge|fcmeq|bsl|fcvtns|scvtf|shl|ushr|add|sub|and|orr|eor|mov|ins|umov)\.(2d|16b|d)\b"
    )
    svcs = re.findall(r"\bsvc\s+#0x80\b", dis)
    return {
        "total_bytes": BIN_ARM64.stat().st_size,
        "instruction_count": len(insn_lines),
        "neon_fp64_arith_opcodes": len(neon_arith_re.findall(dis)),
        "neon_2d_opcodes": len(neon_2d_re.findall(dis)),
        "neon_vector_opcodes": len(neon_vec_re.findall(dis)),
        "svc_syscall_count": len(svcs),
    }


def _posterior_stability_diagnostics(inp: dict, py: dict) -> dict:
    """Estimate fraction of unrestricted NIW posterior draws with max companion root >= 1."""
    K = inp["K"]
    p = inp["p"]
    M = inp["M"]
    n_draws = inp["n_draws"]
    d_post = py["d_post"]
    B_post = py["B_post"]
    S_post = py["S_post"]
    Omega_post = py["Omega_post"]
    L_S = linalg.cholesky(S_post, lower=True)
    L_Om = linalg.cholesky(Omega_post, lower=True)
    rng = np.random.default_rng(inp["seed"])
    n_unstable = 0
    comp = np.zeros((K * p, K * p), dtype=np.float64)
    if p > 1:
        comp[K:, : K * (p - 1)] = np.eye(K * (p - 1))
    for _ in range(n_draws):
        A = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            A[i, i] = math.sqrt(rng.chisquare(d_post - i))
            if i > 0:
                A[i, :i] = rng.standard_normal(i)
        X_iw = linalg.solve_triangular(A, L_S.T, lower=True)
        P_r = linalg.cholesky(X_iw.T @ X_iw, lower=True)
        B_r = B_post + (L_Om @ rng.standard_normal((M, K))) @ P_r.T
        comp[:K, :] = B_r[: K * p, :].T
        max_root = float(np.max(np.abs(linalg.eigvals(comp))))
        if max_root >= 1.0:
            n_unstable += 1
    return {
        "n_draws_checked": int(n_draws),
        "unstable_draws_root_ge_1": int(n_unstable),
        "unstable_share_pct": 100.0 * n_unstable / n_draws,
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

    # Exact paired (grid_ms, sim_ms, compute_ms) from the median-total-compute run (N_ROUNDS is odd -> exact run)
    median_run_breakdown: dict[str, dict[str, float]] = {}
    for e in engines:
        order_idx = int(np.argsort(compute_ms[e])[N_ROUNDS // 2])
        median_run_breakdown[e] = {
            "grid_ms": float(grid_ms[e][order_idx]),
            "sim_ms": float(sim_ms[e][order_idx]),
            "compute_ms": float(compute_ms[e][order_idx]),
            "wall_ms": float(wall_ms[e][order_idx]),
        }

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

    # Forecast median MC gap attribution
    fc_diff = np.abs(arm["fcst_bands"][:, :, 2] - py["fcst_bands"][:, :, 2])
    fc_max_idx = np.unravel_index(int(np.argmax(fc_diff)), fc_diff.shape)
    var_names = [v["name"] for v in manifest["variables"]]
    fc_max_var = var_names[fc_max_idx[1]]
    fc_max_h = int(fc_max_idx[0] + 1)
    fc_max_iqr = float(
        arm["fcst_bands"][fc_max_idx[0], fc_max_idx[1], 3] - arm["fcst_bands"][fc_max_idx[0], fc_max_idx[1], 1]
    )

    stab_diag = _posterior_stability_diagnostics(inp, py)

    spot_checks = {
        "best_log_ml": {
            "arm64": float(arm["best_log_ml"]),
            "scipy": float(py["best_log_ml"]),
            "c_simd": float(cs["best_log_ml"]),
            "abs_vs_scipy": float(abs(arm["best_log_ml"] - py["best_log_ml"])),
            "abs_vs_c_simd": float(abs(arm["best_log_ml"] - cs["best_log_ml"])),
            "ulp_vs_scipy": _ulp_diff(float(arm["best_log_ml"]), float(py["best_log_ml"])),
        },
        "log_ml_idx0": {
            "arm64": float(arm["log_ml"][0]),
            "scipy": float(py["log_ml"][0]),
            "c_simd": float(cs["log_ml"][0]),
            "abs_vs_scipy": float(abs(arm["log_ml"][0] - py["log_ml"][0])),
            "abs_vs_c_simd": float(abs(arm["log_ml"][0] - cs["log_ml"][0])),
        },
        "psi_0": {
            "arm64": float(arm["psi"][0]),
            "scipy": float(py["psi"][0]),
            "c_simd": float(cs["psi"][0]),
            "abs_vs_scipy": float(abs(arm["psi"][0] - py["psi"][0])),
            "abs_vs_c_simd": float(abs(arm["psi"][0] - cs["psi"][0])),
        },
        "B_post_0_0": {
            "arm64": float(arm["B_post"][0, 0]),
            "scipy": float(py["B_post"][0, 0]),
            "c_simd": float(cs["B_post"][0, 0]),
            "abs_vs_scipy": float(abs(arm["B_post"][0, 0] - py["B_post"][0, 0])),
            "abs_vs_c_simd": float(abs(arm["B_post"][0, 0] - cs["B_post"][0, 0])),
        },
        "B_post_6_6": {
            "arm64": float(arm["B_post"][6, 6]),
            "scipy": float(py["B_post"][6, 6]),
            "c_simd": float(cs["B_post"][6, 6]),
            "abs_vs_scipy": float(abs(arm["B_post"][6, 6] - py["B_post"][6, 6])),
            "abs_vs_c_simd": float(abs(arm["B_post"][6, 6] - cs["B_post"][6, 6])),
        },
        "S_post_0_0": {
            "arm64": float(arm["S_post"][0, 0]),
            "scipy": float(py["S_post"][0, 0]),
            "c_simd": float(cs["S_post"][0, 0]),
            "abs_vs_scipy": float(abs(arm["S_post"][0, 0] - py["S_post"][0, 0])),
            "abs_vs_c_simd": float(abs(arm["S_post"][0, 0] - cs["S_post"][0, 0])),
        },
        "Sigma_mean_6_6": {
            "arm64": float(arm["Sigma_post_mean"][6, 6]),
            "scipy": float(py["Sigma_post_mean"][6, 6]),
            "c_simd": float(cs["Sigma_post_mean"][6, 6]),
            "abs_vs_scipy": float(abs(arm["Sigma_post_mean"][6, 6] - py["Sigma_post_mean"][6, 6])),
            "abs_vs_c_simd": float(abs(arm["Sigma_post_mean"][6, 6] - cs["Sigma_post_mean"][6, 6])),
        },
        "Omega_post_0_0": {
            "arm64": float(arm["Omega_post"][0, 0]),
            "scipy": float(py["Omega_post"][0, 0]),
            "c_simd": float(cs["Omega_post"][0, 0]),
            "abs_vs_scipy": float(abs(arm["Omega_post"][0, 0] - py["Omega_post"][0, 0])),
            "abs_vs_c_simd": float(abs(arm["Omega_post"][0, 0] - cs["Omega_post"][0, 0])),
        },
    }

    results = {
        "hardware": {
            "chip": chip,
            "arch": platform.machine(),
            "os": platform.platform(),
            "cntfrq_hz_by_engine": {
                "bvar_arm64": int(arm["cntfrq"]),
                "bvar_c": int(c_sc["cntfrq"]),
                "bvar_c_simd": int(cs["cntfrq"]),
            },
            "clang_version": clang_v,
        },
        "protocol": {
            "warmup_rounds": N_WARMUP,
            "measured_rounds": N_ROUNDS,
            "interleaved": True,
            "timer_native": (
                f"Per-binary CNTVCT_EL0 / CNTFRQ_EL0 (bvar_arm64: {arm['cntfrq'] // 1_000_000} MHz; "
                f"clang C binaries: {c_sc['cntfrq'] // 1_000_000} MHz; each binary divides ticks by its own "
                "CNTFRQ_EL0, pre-allocated workspaces)"
            ),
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
            "variables": var_names,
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
        "econometric_diagnostics": {
            "posterior_stability": stab_diag,
            "irf_ff_shock_h1_median": {
                "gdp_growth": float(arm["irf_bands"][1, 0, 6, 2]),
                "inflation": float(arm["irf_bands"][1, 3, 6, 2]),
                "unrate": float(arm["irf_bands"][1, 5, 6, 2]),
                "fedfunds": float(arm["irf_bands"][1, 6, 6, 2]),
            },
            "fcst_fedfunds_min_p05": float(np.min(arm["fcst_bands"][:, 6, 0])),
        },
        "timings_ms": {
            "compute_median": {e: disp_compute[e]["median"] for e in engines},
            "grid_median": {e: disp_grid[e]["median"] for e in engines},
            "sim_median": {e: disp_sim[e]["median"] for e in engines},
            "wall_median": {e: disp_wall[e]["median"] for e in engines},
            "median_run_breakdown": median_run_breakdown,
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
            "arm64_slower_than_c_simd_pct": 100.0 * (arm_med - cs_med) / cs_med,
            "arm64_slower_than_c_pct": 100.0 * (arm_med - c_med) / c_med,
        },
        "parity": {
            "arm64_vs_scipy": {
                "best_idx_exact": bool(arm["best_idx"] == py["best_idx"]),
                "max_abs_psi": float(np.max(np.abs(arm["psi"] - py["psi"]))),
                "abs_best_log_ml": float(abs(arm["best_log_ml"] - py["best_log_ml"])),
                "ulp_best_log_ml": _ulp_diff(float(arm["best_log_ml"]), float(py["best_log_ml"])),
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
                "max_abs_irf_mean": float(np.max(np.abs(arm["irf_bands"][:, :, :, 5] - py["irf_bands"][:, :, :, 5]))),
                "max_abs_fcst_p50": float(fc_diff[fc_max_idx]),
                "max_abs_fcst_p50_variable": fc_max_var,
                "max_abs_fcst_p50_horizon": fc_max_h,
                "max_abs_fcst_p50_var_68_width": fc_max_iqr,
                "max_abs_fcst_mean": float(np.max(np.abs(arm["fcst_bands"][:, :, 5] - py["fcst_bands"][:, :, 5]))),
            },
        },
        "spot_checks": spot_checks,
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
        mr = median_run_breakdown[e]
        print(
            f"  {e:14s}: compute={c['median']:6.2f} ms [IQR {c['iqr']:4.2f}] "
            f"(median-run grid={mr['grid_ms']:5.2f} + sim={mr['sim_ms']:6.2f})  wall={disp_wall[e]['median']:6.2f} ms"
        )
    print(
        f"  Speedups vs SciPy: arm64={results['speedups']['arm64_vs_python_compute']:.2f}x, "
        f"c_simd={results['speedups']['c_simd_vs_python_compute']:.2f}x, "
        f"c={results['speedups']['c_vs_python_compute']:.2f}x"
    )
    print(
        f"  GLP optimum (BGR eq.9 SOC): idx={arm['best_idx']}/500, lam={best_lam:.4f}, "
        f"alp={best_alp:.1f}, mu={best_mu:.1f}, log_ml={arm['best_log_ml']:.6f}, "
        f"ulp_vs_scipy={spot_checks['best_log_ml']['ulp_vs_scipy']}"
    )
    print(
        f"  Stability: {stab_diag['unstable_draws_root_ge_1']}/{stab_diag['n_draws_checked']} "
        f"({stab_diag['unstable_share_pct']:.2f}%) draws with root >= 1"
    )


if __name__ == "__main__":
    main()
