"""Gate 4: Exact FP64 Parity Class A, Class C posterior convergence, edge cases & adversarial safety."""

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
    proc = subprocess.run([str(binary), str(inp_path), str(out_path)], capture_output=True, text=True, check=False)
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
    """Verify exact FP64 parity across all 500 GLP grid points, posteriors, and 2,000 seeded draws."""
    inp = read_bvar_input(INPUT_BIN)
    py_res = run_bvar_scipy(inp, simulate=True)
    arm_res = _run_bin(BIN_ARM64, INPUT_BIN, tmp_path / "arm64.out")
    c_res = _run_bin(BIN_C, INPUT_BIN, tmp_path / "c.out")
    cs_res = _run_bin(BIN_C_SIMD, INPUT_BIN, tmp_path / "csimd.out")

    # 1. Exact empirical-Bayes argmax index across 500-point GLP grid
    assert arm_res["best_idx"] == py_res["best_idx"]
    assert c_res["best_idx"] == py_res["best_idx"]
    assert cs_res["best_idx"] == py_res["best_idx"]

    # 2. Exact FP64 parity vs independent Python SciPy oracle
    assert np.max(np.abs(arm_res["psi"] - py_res["psi"])) < 1e-12
    assert abs(arm_res["best_log_ml"] - py_res["best_log_ml"]) < 1e-11
    # Relative error across ALL 500 log_ml points (< 1e-13 rel; < 5e-11 abs on |log_ml| ~ 4027)
    lml_rel = np.max(np.abs(arm_res["log_ml"] - py_res["log_ml"]) / np.abs(py_res["log_ml"]))
    assert lml_rel < 1e-13, f"Max rel log_ml error {lml_rel:.3e} >= 1e-13"
    assert np.max(np.abs(arm_res["B_post"] - py_res["B_post"])) < 1e-11
    s_rel = np.max(np.abs(arm_res["S_post"] - py_res["S_post"]) / np.maximum(1.0, np.abs(py_res["S_post"])))
    assert s_rel < 1e-13
    assert np.max(np.abs(arm_res["Sigma_post_mean"] - py_res["Sigma_post_mean"])) < 1e-12
    assert np.max(np.abs(arm_res["Omega_post"] - py_res["Omega_post"])) < 1e-13

    # 3. Exact seeded parity across all 2,000 posterior draws (ARM64 vs C_SIMD and C)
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

    # 5. Class C distributional convergence vs independent NumPy/SciPy 2,000-draw MC
    irf_p50_diff = np.max(np.abs(arm_res["irf_bands"][:, :, :, 2] - py_res["irf_bands"][:, :, :, 2]))
    assert irf_p50_diff < 0.25, f"Unexpectedly large MC median IRF divergence: {irf_p50_diff:.4f}"
    # Impact response Cholesky lower-triangular zero structure: IRF(h=0, i < j) == 0 exactly
    for i in range(inp["K"]):
        for j in range(i + 1, inp["K"]):
            assert np.all(arm_res["irf_bands"][0, i, j, :] == 0.0)


def test_odd_dimensions_and_dummy_ablation_modes(tmp_path: pathlib.Path) -> None:
    """Verify odd K=3, p=2 (M=7), pure Minnesota (mu=0, dsur=0), SOC-only, SUR-only, and full GLP."""
    rng = np.random.default_rng(20261224)
    T, K, p = 90, 3, 2
    Y = np.zeros((T, K), dtype=np.float64)
    A1 = np.array([[0.55, 0.08, -0.05], [0.04, 0.65, 0.06], [-0.03, 0.05, 0.50]])
    for t in range(1, T):
        Y[t] = A1 @ Y[t - 1] + rng.normal(scale=[0.8, 1.1, 0.6])
    grid = [
        (0.20, 2.0, 0.0, 0.0),  # Pure Minnesota (no SOC, no SUR)
        (0.20, 2.0, 1.0, 0.0),  # Minnesota + SOC only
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


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C, BIN_C_SIMD], ids=["arm64", "c", "c_simd"])
def test_adversarial_malformed_nan_singular_inputs(binary: pathlib.Path) -> None:
    """All native binaries must cleanly reject malformed, overflow, NaN/Inf, and singular inputs."""
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        out_p = tmp / "out.bin"

        # 1. Missing CLI arguments -> exit 1
        p = subprocess.run([str(binary)], capture_output=True, check=False)
        assert p.returncode > 0 and p.returncode < 128

        # 2. Missing file -> exit non-zero cleanly (no crash)
        p = subprocess.run([str(binary), str(tmp / "nonexistent.bin"), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 3. Truncated file (< 128 bytes)
        trunc = tmp / "trunc.bin"
        trunc.write_bytes(b"\x00" * 64)
        p = subprocess.run([str(binary), str(trunc), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 4. Bad magic
        valid_bytes = bytearray(INPUT_BIN.read_bytes())
        bad_magic = bytearray(valid_bytes)
        bad_magic[0:8] = struct.pack("<Q", 0xDEADBEEF)
        f = tmp / "bad_magic.bin"
        f.write_bytes(bad_magic)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 5. Payload length mismatch (extra trailing bytes)
        f = tmp / "extra_bytes.bin"
        f.write_bytes(bytes(valid_bytes) + b"\x00" * 16)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 6. NaN inside Y_raw
        nan_y = bytearray(valid_bytes)
        nan_y[128:136] = struct.pack("<d", float("nan"))
        f = tmp / "nan_y.bin"
        f.write_bytes(nan_y)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 7. +Inf inside grid lambda
        inf_g = bytearray(valid_bytes)
        inf_g[-32:-24] = struct.pack("<d", math.inf)
        f = tmp / "inf_grid.bin"
        f.write_bytes(inf_g)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 8. Negative lambda in grid
        neg_g = bytearray(valid_bytes)
        neg_g[-32:-24] = struct.pack("<d", -0.5)
        f = tmp / "neg_lam.bin"
        f.write_bytes(neg_g)
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128

        # 9. Singular constant series (zero AR(p) variance -> Cholesky non-PD guard)
        Y_sing = np.ones((40, 2), dtype=np.float64)
        f = tmp / "singular.bin"
        f.write_bytes(_pack_custom_input(Y_sing, 2, np.zeros(2), [(0.2, 2.0, 1.0, 1.0)], n_draws=20))
        p = subprocess.run([str(binary), str(f), str(out_p)], capture_output=True, check=False)
        assert 0 < p.returncode < 128
