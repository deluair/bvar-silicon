#!/usr/bin/env python3
"""Independent Python + SciPy reference oracle for Conjugate NIW BVAR (GLP 2015).

Implements from scratch using `scipy.linalg` and `scipy.special.gammaln` (zero shared
code with ARM64/C kernels):
  1. Univariate AR(p) residual variances psi_i
  2. Exact closed-form GLP (2015) conjugate NIW log marginal likelihood across arbitrary
     (lambda, alpha_decay, mu, delta_sur) hyperparameter grid
  3. Exact posterior (B_post, S_post, Sigma_post_mean, Omega_post) at empirical-Bayes optimum
  4. Independent SciPy/NumPy Matrix-Normal / Inverse-Wishart posterior simulation of
     Cholesky IRFs and multi-step out-of-sample predictive density forecasts
"""

from __future__ import annotations

import math
import pathlib
import struct
import time

import numpy as np
from scipy import linalg, special

MAGIC_IN = 0x4256415230303031
MAGIC_OUT = 0x425641524F555431


def read_bvar_input(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Input file too small: {len(raw)}")
    fields = struct.unpack("<9QdQ5Q", raw[:128])
    (
        magic,
        T,
        K,
        p,
        n_grid,
        n_draws,
        H_irf,
        H_fcst,
        seed,
        vc_intercept,
        d0_extra,
    ) = fields[:11]
    if magic != MAGIC_IN:
        raise ValueError(f"Bad input magic: 0x{magic:016x}")
    expected = 128 + (T * K + K + n_grid * 4) * 8
    if len(raw) != expected:
        raise ValueError(f"Payload length mismatch: got {len(raw)}, expected {expected}")
    off = 128
    Y_raw = np.frombuffer(raw, dtype="<f8", count=T * K, offset=off).reshape(T, K).copy()
    off += T * K * 8
    prior_delta = np.frombuffer(raw, dtype="<f8", count=K, offset=off).copy()
    off += K * 8
    grid = np.frombuffer(raw, dtype="<f8", count=n_grid * 4, offset=off).reshape(n_grid, 4).copy()
    return {
        "T": T,
        "K": K,
        "p": p,
        "M": K * p + 1,
        "T_eff": T - p,
        "n_grid": n_grid,
        "n_draws": n_draws,
        "H_irf": H_irf,
        "H_fcst": H_fcst,
        "seed": seed,
        "vc_intercept": vc_intercept,
        "d0_extra": d0_extra,
        "Y_raw": Y_raw,
        "prior_delta": prior_delta,
        "grid": grid,
    }


def read_bvar_output(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Output file too small: {len(raw)}")
    fields = struct.unpack("<10Q2d4Q", raw[:128])
    (
        magic,
        T_eff,
        K,
        p,
        M,
        n_grid,
        n_draws,
        H_irf,
        H_fcst,
        best_idx,
        best_log_ml,
        d_post,
        compute_ticks,
        cntfrq,
        grid_ticks,
        sim_ticks,
    ) = fields
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: 0x{magic:016x}")

    off = 128

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=cnt, offset=off).reshape(shape).copy()
        off += cnt * 8
        return arr

    psi = take((K,))
    log_ml = take((n_grid,))
    B_post = take((M, K))
    S_post = take((K, K))
    Sigma_post_mean = take((K, K))
    Omega_post = take((M, M))
    irf_bands = take((H_irf + 1, K, K, 6))
    fcst_bands = take((H_fcst, K, 6))
    if off != len(raw):
        raise ValueError(f"Output length mismatch: parsed {off}, file {len(raw)}")
    return {
        "T_eff": T_eff,
        "K": K,
        "p": p,
        "M": M,
        "n_grid": n_grid,
        "n_draws": n_draws,
        "H_irf": H_irf,
        "H_fcst": H_fcst,
        "best_idx": best_idx,
        "best_log_ml": best_log_ml,
        "d_post": d_post,
        "compute_ticks": compute_ticks,
        "cntfrq": cntfrq,
        "grid_ticks": grid_ticks,
        "sim_ticks": sim_ticks,
        "compute_ms": 1000.0 * compute_ticks / cntfrq,
        "grid_ms": 1000.0 * grid_ticks / cntfrq,
        "sim_ms": 1000.0 * sim_ticks / cntfrq,
        "psi": psi,
        "log_ml": log_ml,
        "B_post": B_post,
        "S_post": S_post,
        "Sigma_post_mean": Sigma_post_mean,
        "Omega_post": Omega_post,
        "irf_bands": irf_bands,
        "fcst_bands": fcst_bands,
    }


def _build_xy(Y_raw: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    T, _K = Y_raw.shape
    T_eff = T - p
    Y = Y_raw[p:, :].copy()
    X_blocks = [Y_raw[p - lag : T - lag, :] for lag in range(1, p + 1)]
    X_blocks.append(np.ones((T_eff, 1), dtype=np.float64))
    X = np.hstack(X_blocks)
    return X, Y


def _eval_posterior_and_logml(
    X: np.ndarray,
    Y: np.ndarray,
    ybar0: np.ndarray,
    psi: np.ndarray,
    prior_delta: np.ndarray,
    vc_intercept: float,
    d0: int,
    p: int,
    lam: float,
    alpha: float,
    mu: float,
    delta_sur: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact GLP (2015) conjugate NIW posterior and closed-form log marginal likelihood."""
    T_eff, K = Y.shape
    M = X.shape[1]

    # Minnesota diagonal prior precision Omega_0^{-1}
    omega_inv = np.empty(M, dtype=np.float64)
    for lag in range(1, p + 1):
        lag_pow = float(lag) ** alpha
        omega_inv[(lag - 1) * K : lag * K] = (lag_pow * psi) / (lam * lam)
    omega_inv[K * p] = 1.0 / vc_intercept

    B0 = np.zeros((M, K), dtype=np.float64)
    for i in range(K):
        B0[i, i] = prior_delta[i]
    Psi0 = np.diag(psi)

    # Dummy observations: BGR (2010) eq. (9) SOC diag(delta_i * ybar0_i) / mu + Sims (1993) SUR
    Yd_rows: list[np.ndarray] = []
    Xd_rows: list[np.ndarray] = []
    if mu > 0.0:
        Yd_soc = np.diag(prior_delta * ybar0) / mu
        Xd_soc = np.zeros((K, M), dtype=np.float64)
        for lag in range(p):
            Xd_soc[:, lag * K : (lag + 1) * K] = Yd_soc
        Yd_rows.append(Yd_soc)
        Xd_rows.append(Xd_soc)
    if delta_sur > 0.0:
        Yd_sur = (ybar0 / delta_sur).reshape(1, K)
        Xd_sur = np.zeros((1, M), dtype=np.float64)
        for lag in range(p):
            Xd_sur[0, lag * K : (lag + 1) * K] = ybar0 / delta_sur
        Xd_sur[0, K * p] = 1.0 / delta_sur
        Yd_rows.append(Yd_sur)
        Xd_rows.append(Xd_sur)

    if Yd_rows:
        Yd = np.vstack(Yd_rows)
        Xd = np.vstack(Xd_rows)
        T_d = Yd.shape[0]
    else:
        Yd = np.zeros((0, K), dtype=np.float64)
        Xd = np.zeros((0, M), dtype=np.float64)
        T_d = 0

    d_pr = float(d0 + T_d)
    d_post = float(d_pr + T_eff)

    # Dummy-only posterior (= normalized combined prior)
    Vpr_inv = np.diag(omega_inv) + Xd.T @ Xd
    L_pr = linalg.cholesky(Vpr_inv, lower=True)
    R_pr = (omega_inv[:, None] * B0) + Xd.T @ Yd
    B_pr = linalg.cho_solve((L_pr, True), R_pr)
    E_d_pr = Yd - Xd @ B_pr
    dB_pr = B_pr - B0
    Psi_pr = Psi0 + E_d_pr.T @ E_d_pr + dB_pr.T @ (omega_inv[:, None] * dB_pr)
    L_Ppr = linalg.cholesky(Psi_pr, lower=True)

    # Full posterior
    Vpost_inv = Vpr_inv + X.T @ X
    L_post = linalg.cholesky(Vpost_inv, lower=True)
    R_post = R_pr + X.T @ Y
    B_post = linalg.cho_solve((L_post, True), R_post)
    E_data = Y - X @ B_post
    E_d_post = Yd - Xd @ B_post
    dB_post = B_post - B0
    Psi_post = (
        Psi0
        + E_data.T @ E_data
        + E_d_post.T @ E_d_post
        + dB_post.T @ (omega_inv[:, None] * dB_post)
    )
    L_Ppost = linalg.cholesky(Psi_post, lower=True)

    # Exact closed-form log marginal likelihood (GLP 2015 eq. 11-13)
    logdet_Vpr_half = float(np.sum(np.log(np.diag(L_pr))))
    logdet_Vpost_half = float(np.sum(np.log(np.diag(L_post))))
    logdet_Ppr_half = float(np.sum(np.log(np.diag(L_Ppr))))
    logdet_Ppost_half = float(np.sum(np.log(np.diag(L_Ppost))))

    lgamma_diff = sum(
        float(special.gammaln(0.5 * (d_post - j)) - special.gammaln(0.5 * (d_pr - j)))
        for j in range(K)
    )
    log_ml = (
        -0.5 * T_eff * K * math.log(math.pi)
        + lgamma_diff
        - K * (logdet_Vpost_half - logdet_Vpr_half)
        + d_pr * logdet_Ppr_half
        - d_post * logdet_Ppost_half
    )
    return log_ml, B_post, Psi_post, L_post, d_post


def run_bvar_scipy(inp: dict, simulate: bool = True) -> dict:
    """Run full GLP (2015) BVAR pipeline in Python + SciPy, returning timings and results."""
    t0 = time.perf_counter()

    Y_raw = inp["Y_raw"]
    prior_delta = inp["prior_delta"]
    grid = inp["grid"]
    T, K = Y_raw.shape
    p = inp["p"]
    M = inp["M"]
    T_eff = inp["T_eff"]
    d0 = K + inp["d0_extra"]
    vc_intercept = inp["vc_intercept"]
    n_grid = inp["n_grid"]
    n_draws = inp["n_draws"]
    H_irf = inp["H_irf"]
    H_fcst = inp["H_fcst"]

    ybar0 = np.mean(Y_raw[:p, :], axis=0)
    X, Y = _build_xy(Y_raw, p)

    # Univariate AR(p) residual variances psi_i
    psi = np.empty(K, dtype=np.float64)
    for i in range(K):
        cols = [lag * K + i for lag in range(p)] + [K * p]
        Xi = X[:, cols]
        yi = Y[:, i]
        bi = linalg.solve(Xi.T @ Xi, Xi.T @ yi, assume_a="pos")
        ei = yi - Xi @ bi
        psi[i] = float(np.dot(ei, ei)) / float(T_eff - (p + 1))

    # 500-point GLP marginal likelihood grid
    log_ml = np.empty(n_grid, dtype=np.float64)
    best_idx = 0
    best_lml = -math.inf
    for g in range(n_grid):
        lam, alp, mu, dsur = grid[g]
        lml, _, _, _, _ = _eval_posterior_and_logml(
            X, Y, ybar0, psi, prior_delta, vc_intercept, d0, p, lam, alp, mu, dsur
        )
        log_ml[g] = lml
        if lml > best_lml:
            best_lml = lml
            best_idx = g

    lam_b, alp_b, mu_b, dsur_b = grid[best_idx]
    _, B_post, S_post, L_post, d_post = _eval_posterior_and_logml(
        X, Y, ybar0, psi, prior_delta, vc_intercept, d0, p, lam_b, alp_b, mu_b, dsur_b
    )
    L_inv = linalg.solve_triangular(L_post, np.eye(M, dtype=np.float64), lower=True)
    U_V = L_inv.T
    Omega_post = U_V @ U_V.T
    Sigma_post_mean = S_post / (d_post - K - 1.0)
    t_grid = time.perf_counter()

    irf_bands = np.zeros((H_irf + 1, K, K, 6), dtype=np.float64)
    fcst_bands = np.zeros((H_fcst, K, 6), dtype=np.float64)

    if simulate:
        rng = np.random.default_rng(inp["seed"])
        L_S = linalg.cholesky(S_post, lower=True)
        irf_draws = np.empty((n_draws, H_irf + 1, K, K), dtype=np.float64)
        fcst_draws = np.empty((n_draws, H_fcst, K), dtype=np.float64)
        y_init = Y_raw[T - p :, :].copy()

        for r in range(n_draws):
            # Exact Bartlett Inverse-Wishart draw Sigma ~ IW(S_post, d_post)
            A = np.zeros((K, K), dtype=np.float64)
            for i in range(K):
                A[i, i] = math.sqrt(rng.chisquare(d_post - i))
                if i > 0:
                    A[i, :i] = rng.standard_normal(i)
            X_iw = linalg.solve_triangular(A, L_S.T, lower=True)
            Sigma_r = X_iw.T @ X_iw
            P_r = linalg.cholesky(Sigma_r, lower=True)

            # Exact Matrix-Normal draw B ~ MN(B_post, Omega_post, Sigma_r)
            Z_B = rng.standard_normal((M, K))
            B_r = B_post + (U_V @ Z_B) @ P_r.T

            # Cholesky IRFs
            theta = np.zeros((H_irf + 1, K, K), dtype=np.float64)
            theta[0] = P_r
            A_lags = [B_r[lag * K : (lag + 1) * K, :].T for lag in range(p)]
            for h in range(1, H_irf + 1):
                acc = np.zeros((K, K), dtype=np.float64)
                for lag in range(min(p, h)):
                    acc += A_lags[lag] @ theta[h - 1 - lag]
                theta[h] = acc
            irf_draws[r] = theta

            # Multi-step out-of-sample predictive density forecasts
            y_hist = np.zeros((p + H_fcst, K), dtype=np.float64)
            y_hist[:p] = y_init
            c_r = B_r[K * p, :]
            for h in range(H_fcst):
                idx = p + h
                pred = c_r.copy()
                for lag in range(p):
                    pred += y_hist[idx - 1 - lag] @ B_r[lag * K : (lag + 1) * K, :]
                pred += P_r @ rng.standard_normal(K)
                y_hist[idx] = pred
                fcst_draws[r, h] = pred

        qs = [0.05, 0.16, 0.50, 0.84, 0.95]
        for qi, q in enumerate(qs):
            irf_bands[:, :, :, qi] = np.quantile(irf_draws, q, axis=0, method="linear")
            fcst_bands[:, :, qi] = np.quantile(fcst_draws, q, axis=0, method="linear")
        irf_bands[:, :, :, 5] = np.mean(irf_draws, axis=0)
        fcst_bands[:, :, 5] = np.mean(fcst_draws, axis=0)

    t_end = time.perf_counter()
    return {
        "best_idx": best_idx,
        "best_log_ml": best_lml,
        "best_hyperparams": tuple(float(v) for v in grid[best_idx]),
        "d_post": d_post,
        "psi": psi,
        "log_ml": log_ml,
        "B_post": B_post,
        "S_post": S_post,
        "Sigma_post_mean": Sigma_post_mean,
        "Omega_post": Omega_post,
        "irf_bands": irf_bands,
        "fcst_bands": fcst_bands,
        "grid_ms": 1000.0 * (t_grid - t0),
        "sim_ms": 1000.0 * (t_end - t_grid),
        "compute_ms": 1000.0 * (t_end - t0),
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    inp = read_bvar_input(root / "data" / "bvar_input.bin")
    res = run_bvar_scipy(inp, simulate=True)
    lam, alp, mu, dsur = res["best_hyperparams"]
    print(f"SciPy BVAR Oracle: T_eff={inp['T_eff']}, K={inp['K']}, p={inp['p']}, M={inp['M']}")
    print(f"  Best grid idx = {res['best_idx']} / {inp['n_grid']}")
    print(f"  Optimal (lambda, alpha, mu, delta_sur) = ({lam:.6f}, {alp:.2f}, {mu:.2f}, {dsur:.2f})")
    print(f"  Max log marginal likelihood = {res['best_log_ml']:.12f}")
    print(f"  psi (AR(4) residual vars)   = {np.round(res['psi'], 6).tolist()}")
    print(f"  Timings: grid={res['grid_ms']:.2f} ms, sim={res['sim_ms']:.2f} ms, total={res['compute_ms']:.2f} ms")
    # Print FEDFUNDS shock (shock=6) effect on GDP (0), Deflator (3), UNRATE (5), FEDFUNDS (6) at h=0,4,8,12
    for h in (0, 4, 8, 12):
        gdp50 = res["irf_bands"][h, 0, 6, 2]
        ur50 = res["irf_bands"][h, 5, 6, 2]
        ff50 = res["irf_bands"][h, 6, 6, 2]
        print(f"  IRF(h={h:2d} <- FEDFUNDS): GDP={gdp50:+.4f}%, UNRATE={ur50:+.4f}pp, FF={ff50:+.4f}pp")


if __name__ == "__main__":
    main()
