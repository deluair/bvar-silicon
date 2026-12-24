"""Gate 4: Exact FP64 Parity Class A, Class C posterior convergence, BGR eq. (9) SOC & adversarial safety."""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bvar_oracle import (
    MAGIC_IN,
    read_bvar_input,
    read_bvar_output,
    run_bvar_scipy,
)

BIN_ARM64 = ROOT / "dist" / "bvar_arm64"
BIN_C = ROOT / "dist" / "bvar_c"
BIN_C_SIMD = ROOT / "dist" / "bvar_c_simd"
INPUT_BIN = ROOT / "data" / "bvar_input.bin"


def _run_bin(binary: pathlib.Path, inp_path: pathlib.Path, out_path: pathlib.Path) -> dict:
    proc = subprocess.run(
        [str(binary), str(inp_path), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"{binary.name} failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
    return read_bvar_output(out_path)


def _pack_custom_input(
    Y_raw: np.ndarray,
    p: int,
    prior_delta: np.ndarray,
    grid: list[tuple[float, float, float, float]],
    n_draws: int = 200,
    H_irf: int = 8,
    H_fcst: int = 4,
    seed: int = 0x123456789ABCDEF0,
    vc_intercept: float = 10_000.0,
    d0_extra: int = 2,
) -> bytes:
    T, K = Y_raw.shape
    hdr = struct.pack(
        "<9QdQ5Q",
        MAGIC_IN,
        T,
        K,
        p,
        len(grid),
        n_draws,
        H_irf,
        H_fcst,
        seed,
        vc_intercept,
        d0_extra,
        0,
        0,
        0,
        0,
        0,
    )
    buf = bytearray(hdr)
    buf.extend(np.asarray(Y_raw, dtype="<f8").tobytes())
    buf.extend(np.asarray(prior_delta, dtype="<f8").tobytes())
    for row in grid:
        buf.extend(struct.pack("<4d", *row))
    return bytes(buf)


def test_class_a_exact_parity_on_real_fred_panel(tmp_path: pathlib.Path) -> None:
    """Verify exact FP64 parity across all 500 GLP grid points, posteriors, and 2,000 seeded summary bands."""
    inp = read_bvar_input(INPUT_BIN)
    py_res = run_bvar_scipy(inp, simulate=True)
    arm_res = _run_bin(BIN_ARM64, INPUT_BIN, tmp_path / "arm64.out")
    c_res = _run_bin(BIN_C, INPUT_BIN, tmp_path / "c.out")
    cs_res = _run_bin(BIN_C_SIMD, INPUT_BIN, tmp_path / "csimd.out")

    # 1. Exact empirical-Bayes argmax index across 500-point GLP grid (BGR eq. 9 SOC)
    assert arm_res["best_idx"] == py_res["best_idx"]
    assert c_res["best_idx"] == py_res["best_idx"]
    assert cs_res["best_idx"] == py_res["best_idx"]

    # 2. Exact FP64 parity vs independent Python SciPy oracle
    assert np.max(np.abs(arm_res["psi"] - py_res["psi"])) < 1e-12
    assert abs(arm_res["best_log_ml"] - py_res["best_log_ml"]) < 1e-11
    lml_rel = np.max(np.abs(arm_res["log_ml"] - py_res["log_ml"]) / np.abs(py_res["log_ml"]))
    assert lml_rel < 1e-13, f"Max rel log_ml error {lml_rel:.3e} >= 1e-13"
    assert np.max(np.abs(arm_res["B_post"] - py_res["B_post"])) < 1e-11
    s_rel = np.max(np.abs(arm_res["S_post"] - py_res["S_post"]) / np.maximum(1.0, np.abs(py_res["S_post"])))
    assert s_rel < 1e-13
    assert np.max(np.abs(arm_res["Sigma_post_mean"] - py_res["Sigma_post_mean"])) < 1e-12
    assert np.max(np.abs(arm_res["Omega_post"] - py_res["Omega_post"])) < 1e-13

    # 3. Exact seeded summary-band parity across all 2,000 draws (ARM64 vs C_SIMD and C)
    assert np.max(np.abs(arm_res["log_ml"] - cs_res["log_ml"])) < 1e-11
    assert np.max(np.abs(arm_res["irf_bands"] - cs_res["irf_bands"])) < 1e-12
    assert np.max(np.abs(arm_res["fcst_bands"] - cs_res["fcst_bands"])) < 1e-11
    assert np.max(np.abs(arm_res["irf_bands"] - c_res["irf_bands"])) < 1e-11
    assert np.max(np.abs(arm_res["fcst_bands"] - c_res["fcst_bands"])) < 1e-11

    # 4. Monotonicity of posterior quantiles: p05 <= p16 <= p50 <= p84 <= p95 everywhere
    for bands in (arm_res["irf_bands"], arm_res["fcst_bands"]):
        assert np.all(np.isfinite(bands))
        for q_lo, q_hi in ((0, 1), (1, 2), (2, 3), (3, 4)):
            assert np.all(bands[..., q_lo] <= bands[..., q_hi] + 1e-15)

    # 5. Class C distributional parity vs independent NumPy/SciPy 2,000-draw MC
    # Check medians, 68%/90% bands, AND means for BOTH IRFs and multi-step forecasts,
    # normalized by posterior 68% spread (roughly 2 * sigma_post) to account for scale across series.
    irf_spread = np.maximum(arm_res["irf_bands"][..., 3] - arm_res["irf_bands"][..., 1], 1e-2)
    irf_p50_diff = np.max(np.abs(arm_res["irf_bands"][..., 2] - py_res["irf_bands"][..., 2]))
    irf_mean_z = np.max(np.abs(arm_res["irf_bands"][..., 5] - py_res["irf_bands"][..., 5]) / irf_spread)
    irf_band_z = np.max(np.abs(arm_res["irf_bands"][..., :5] - py_res["irf_bands"][..., :5]) / irf_spread[..., None])
    assert irf_p50_diff < 0.25, f"Unexpectedly large MC median IRF divergence: {irf_p50_diff:.4f}"
    assert irf_mean_z < 0.20, f"Unexpectedly large standardized IRF mean divergence: {irf_mean_z:.4f}"
    assert irf_band_z < 0.45, f"Unexpectedly large standardized IRF quantile divergence: {irf_band_z:.4f}"

    fc_spread = np.maximum(arm_res["fcst_bands"][..., 3] - arm_res["fcst_bands"][..., 1], 1e-2)
    fc_p50_z = np.max(np.abs(arm_res["fcst_bands"][..., 2] - py_res["fcst_bands"][..., 2]) / fc_spread)
    fc_mean_z = np.max(np.abs(arm_res["fcst_bands"][..., 5] - py_res["fcst_bands"][..., 5]) / fc_spread)
    fc_band_z = np.max(np.abs(arm_res["fcst_bands"][..., :5] - py_res["fcst_bands"][..., :5]) / fc_spread[..., None])
    assert fc_p50_z < 0.15, f"Unexpectedly large standardized forecast median divergence: {fc_p50_z:.4f}"
    assert fc_mean_z < 0.15, f"Unexpectedly large standardized forecast mean divergence: {fc_mean_z:.4f}"
    assert fc_band_z < 0.30, f"Unexpectedly large standardized forecast quantile divergence: {fc_band_z:.4f}"

    # Impact response Cholesky lower-triangular zero structure: IRF(h=0, i < j) == 0 exactly
    for i in range(inp["K"]):
        for j in range(i + 1, inp["K"]):
            assert np.all(arm_res["irf_bands"][0, i, j, :] == 0.0)


def test_odd_dimensions_and_dummy_ablation_modes(tmp_path: pathlib.Path) -> None:
    """Verify odd K=3, p=2 (M=7), pure Minnesota, BGR eq. (9) SOC-only, SUR-only, and full GLP."""
    rng = np.random.default_rng(20261224)
    T, K, p = 90, 3, 2
    Y = np.zeros((T, K), dtype=np.float64)
    A1 = np.array([[0.55, 0.08, -0.05], [0.04, 0.65, 0.06], [-0.03, 0.05, 0.50]])
    for t in range(1, T):
        Y[t] = A1 @ Y[t - 1] + rng.normal(scale=[0.8, 1.1, 0.6])
    grid = [
        (0.20, 2.0, 0.0, 0.0),  # Pure Minnesota (no SOC, no SUR)
        (0.20, 2.0, 1.0, 0.0),  # Minnesota + BGR eq. (9) SOC only
        (0.20, 2.0, 0.0, 1.0),  # Minnesota + SUR only
        (0.20, 2.0, 1.0, 1.0),  # Full GLP (Minnesota + SOC + SUR)
        (0.50, 1.5, 0.5, 2.0),  # Varying delta_sur != 1.0
    ]
    raw = _pack_custom_input(Y, p, np.array([0.0, 1.0, 0.5]), grid, n_draws=300, H_irf=10, H_fcst=6)
    in_p = tmp_path / "odd.bin"
    in_p.write_bytes(raw)

    inp = read_bvar_input(in_p)
    py_res = run_bvar_scipy(inp, simulate=False)
    arm_res = _run_bin(BIN_ARM64, in_p, tmp_path / "odd_arm.out")
    cs_res = _run_bin(BIN_C_SIMD, in_p, tmp_path / "odd_cs.out")

    assert arm_res["best_idx"] == py_res["best_idx"]
    assert np.max(np.abs(arm_res["log_ml"] - py_res["log_ml"])) < 1e-11
    assert np.max(np.abs(arm_res["B_post"] - py_res["B_post"])) < 1e-11
    assert np.max(np.abs(arm_res["S_post"] - py_res["S_post"])) < 1e-11
    assert np.max(np.abs(arm_res["Omega_post"] - py_res["Omega_post"])) < 1e-12
    assert np.max(np.abs(arm_res["irf_bands"] - cs_res["irf_bands"])) < 1e-12
    assert np.max(np.abs(arm_res["fcst_bands"] - cs_res["fcst_bands"])) < 1e-12

    # Explicit BGR (2010) eq. (9) invariant: when prior_delta == 0 everywhere and delta_sur == 0,
    # SOC dummies vanish identically (diag(0 * ybar0) / mu == 0), so varying mu > 0 yields identical log_ml.
    grid_zero_delta = [(0.25, 2.0, 0.2, 0.0), (0.25, 2.0, 1.0, 0.0), (0.25, 2.0, 5.0, 0.0)]
    raw_zd = _pack_custom_input(Y, p, np.zeros(K), grid_zero_delta, n_draws=50, H_irf=4, H_fcst=2)
    in_zd = tmp_path / "zero_delta.bin"
    in_zd.write_bytes(raw_zd)
    arm_zd = _run_bin(BIN_ARM64, in_zd, tmp_path / "zd_arm.out")
    py_zd = run_bvar_scipy(read_bvar_input(in_zd), simulate=False)
    assert np.ptp(arm_zd["log_ml"]) < 1e-13
    assert np.max(np.abs(arm_zd["log_ml"] - py_zd["log_ml"])) < 1e-11


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C, BIN_C_SIMD], ids=["arm64", "c", "c_simd"])
def test_adversarial_malformed_overflow_nan_singular_inputs(binary: pathlib.Path) -> None:
    """All native binaries must cleanly reject malformed, oversized, NaN/Inf, exp-overflow, explosive & singular inputs."""
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        out_p = tmp / "out.bin"

        # 1. Missing CLI arguments -> exact exit 1
        p = subprocess.run([str(binary)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 1

        # 2. Missing file -> exact exit 2
        p = subprocess.run([str(binary), str(tmp / "nonexistent.bin"), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 2

        # 3. Truncated file (< 128 bytes) -> exact exit 2
        trunc = tmp / "trunc.bin"
        trunc.write_bytes(b"\x00" * 64)
        p = subprocess.run([str(binary), str(trunc), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 2

        # 4. Bad magic -> exact exit 10
        valid_bytes = bytearray(INPUT_BIN.read_bytes())
        bad_magic = bytearray(valid_bytes)
        bad_magic[0:8] = struct.pack("<Q", 0xDEADBEEF)
        f = tmp / "bad_magic.bin"
        f.write_bytes(bad_magic)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 10

        # 5. Oversized dimensions & integer-overflow header (K=33, and T=2**62 with K=32) -> exact exit 10
        for name, (T_bad, K_bad, p_bad) in (
            ("k33", (100, 33, 2)),
            ("p17", (100, 4, 17)),
            ("t_overflow", ((1 << 62), 32, 2)),
        ):
            bad_dim = bytearray(valid_bytes)
            bad_dim[8:32] = struct.pack("<3Q", T_bad, K_bad, p_bad)
            f = tmp / f"dim_{name}.bin"
            f.write_bytes(bad_dim)
            p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
            assert p.returncode == 10, f"{binary.name} {name}: expected rc=10, got {p.returncode}"

        # 6. Payload length mismatch (extra trailing bytes) -> exact exit 10
        f = tmp / "extra_bytes.bin"
        f.write_bytes(bytes(valid_bytes) + b"\x00" * 16)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 10

        # 7. NaN inside Y_raw -> exact exit 11
        nan_y = bytearray(valid_bytes)
        nan_y[128:136] = struct.pack("<d", float("nan"))
        f = tmp / "nan_y.bin"
        f.write_bytes(nan_y)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 11

        # 8. +Inf inside grid lambda -> exact exit 11
        inf_g = bytearray(valid_bytes)
        inf_g[-32:-24] = struct.pack("<d", math.inf)
        f = tmp / "inf_grid.bin"
        f.write_bytes(inf_g)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 11

        # 9. Negative lambda in grid -> exact exit 11
        neg_g = bytearray(valid_bytes)
        neg_g[-32:-24] = struct.pack("<d", -0.5)
        f = tmp / "neg_lam.bin"
        f.write_bytes(neg_g)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 11

        # 10. Singular constant series (zero AR(p) variance -> Cholesky non-PD guard) -> exact exit 12
        Y_sing = np.ones((40, 2), dtype=np.float64)
        f = tmp / "singular.bin"
        f.write_bytes(_pack_custom_input(Y_sing, 2, np.zeros(2), [(0.2, 2.0, 1.0, 1.0)], n_draws=20))
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 12

        # 11. Huge alpha=4096 with p=2 (exponential overflow guard) -> exact exit 12 (never wraps!)
        rng = np.random.default_rng(7)
        Y_ok = rng.normal(size=(50, 2))
        f = tmp / "exp_overflow.bin"
        f.write_bytes(_pack_custom_input(Y_ok, 2, np.zeros(2), [(0.2, 4096.0, 0.0, 0.0)], n_draws=20))
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 12, f"{binary.name} exp_overflow: expected rc=12, got {p.returncode}"

        # 12. Explosive prior causing non-finite simulated IRFs/forecasts -> exact exit 12 without hang!
        f = tmp / "explosive.bin"
        f.write_bytes(
            _pack_custom_input(
                Y_ok,
                2,
                np.array([1e6, 1e6]),
                [(1e-4, 2.0, 0.0, 0.0)],
                n_draws=20,
                H_irf=60,
                H_fcst=40,
            )
        )
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False, timeout=5)
        assert p.returncode == 12, f"{binary.name} explosive: expected rc=12, got {p.returncode}"
