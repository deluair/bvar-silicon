#!/usr/bin/env python3
"""Generate publication-grade 4-panel editorial benchmark & BVAR posterior figure `assets/bvar_benchmark.png`."""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "bvar_benchmark.png"


def main() -> None:
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    ds = res["dataset"]
    bi = res["binary"]
    opt = res["glp_optimum"]
    disp = res["dispersion_ms"]
    sp = res["speedups"]
    par = res["parity"]
    ser = res["series"]

    # Dark-slate editorial palette harmonized with assets/header.jpg
    bg = "#0B111B"
    panel_bg = "#111A28"
    grid_c = "#1F2D42"
    txt_main = "#E8EEF7"
    txt_muted = "#94A7C0"
    cyan = "#38BDF8"
    emerald = "#34D399"
    amber = "#F59E0B"
    violet = "#A78BFA"
    slate = "#64748B"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel_bg,
            "axes.edgecolor": grid_c,
            "axes.labelcolor": txt_main,
            "xtick.color": txt_muted,
            "ytick.color": txt_muted,
            "text.color": txt_main,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"],
            "axes.grid": True,
            "grid.color": grid_c,
            "grid.linewidth": 0.65,
            "grid.alpha": 0.75,
        }
    )

    fig = plt.figure(figsize=(16.2, 9.2), dpi=220)
    outer = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1.05, 1.15],
        height_ratios=[1.02, 1.0],
        wspace=0.16,
        hspace=0.33,
        left=0.055,
        right=0.975,
        top=0.855,
        bottom=0.135,
    )

    # ---------------- Panel A (Top-Left): GLP (2015) Exact Log Marginal Likelihood Surface ----------------
    ax_a = fig.add_subplot(outer[0, 0])
    lambdas = np.array(ser["lambdas"])
    mus = np.array(ser["mus"])
    lml_surf = np.array(ser["log_ml_surface_at_best_alpha"])
    colors_mu = [slate, violet, cyan, emerald, amber]
    for mi, mu_v in enumerate(mus):
        lw = 2.5 if np.isclose(mu_v, opt["mu_soc"]) else 1.4
        alpha_l = 1.0 if np.isclose(mu_v, opt["mu_soc"]) else 0.78
        lbl = f"μ = {mu_v:g} (optimal)" if np.isclose(mu_v, opt["mu_soc"]) else f"μ = {mu_v:g}"
        ax_a.plot(lambdas, lml_surf[mi], color=colors_mu[mi], lw=lw, alpha=alpha_l, label=lbl)

    ax_a.scatter([opt["lambda"]], [opt["log_ml"]], color=amber, edgecolor="#0B111B", s=78, zorder=6)
    ax_a.annotate(
        f"GLP Optimum: λ*={opt['lambda']:.3f}, α*={opt['alpha_decay']:.1f}, μ*={opt['mu_soc']:.1f}\nmax ln p(Y) = {opt['log_ml']:.2f}",
        xy=(opt["lambda"], opt["log_ml"]),
        xytext=(0.24, opt["log_ml"] - 235.0),
        fontsize=8.1,
        fontweight="bold",
        color=amber,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#0F1724", "edgecolor": amber, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": amber, "lw": 1.2, "connectionstyle": "arc3,rad=-0.15"},
    )
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    ax_a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_xlabel(r"Minnesota Tightness Hyperparameter $\lambda$ (Log Scale)", fontsize=9.2, labelpad=5)
    ax_a.set_ylabel(r"Exact Closed-Form $\ln p(Y \mid \lambda, \alpha^*, \mu, \delta)$", fontsize=9.2)
    ax_a.set_title(
        f"A. GLP (2015) Empirical-Bayes Marginal Likelihood ({ds['n_grid']}-Point Grid, α*={opt['alpha_decay']:.1f})",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=7,
    )
    ax_a.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0F1724", edgecolor=grid_c, ncol=2)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # ---------------- Panel B (Top-Right): Posterior Cholesky IRFs (+1 SD Fed Funds Shock) ----------------
    irf_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.22)
    h_irf = np.array(ser["horizons_irf"])
    irf_panels = [
        ("Real GDP Growth (ann. %)", "gdp_growth", cyan),
        ("Unemployment Rate (pp)", "unrate", emerald),
    ]
    for idx, (label, key, col) in enumerate(irf_panels):
        ax = fig.add_subplot(irf_gs[idx])
        b = np.array(ser["irf_ff_shock"][key])  # [21, 6]
        ax.axhline(0.0, color=txt_muted, lw=0.9, ls=":", alpha=0.75)
        ax.fill_between(h_irf, b[:, 0], b[:, 4], color=col, alpha=0.14, label="5th–95th (90% CI)")
        ax.fill_between(h_irf, b[:, 1], b[:, 3], color=col, alpha=0.30, label="16th–84th (68% CI)")
        ax.plot(h_irf, b[:, 2], color=col, lw=2.3, label="Posterior Median")
        ax.set_xlim(0, ds["H_irf"])
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        ax.set_xlabel("Quarters After +1 SD Fed Funds Shock", fontsize=8.8, labelpad=5)
        ax.set_title(
            f"B{idx + 1}. IRF: {label}",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
            pad=7,
        )
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#0F1724", edgecolor=grid_c)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---------------- Panel C (Bottom-Left): 12-Quarter Out-of-Sample Predictive Density Forecasts ----------------
    fc_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.22)
    h_hist = np.arange(-7, 1)  # last 8 observed quarters ending at 2025Q3 (x=0)
    h_fc = np.arange(1, ds["H_fcst"] + 1)
    fc_panels = [
        ("Real GDP Growth (ann. %)", "gdp_growth", cyan),
        ("Effective Fed Funds Rate (%)", "fedfunds", amber),
    ]
    for idx, (label, key, col) in enumerate(fc_panels):
        ax = fig.add_subplot(fc_gs[idx])
        hist = np.array(ser["last_obs"][key])
        fb = np.array(ser["fcst_bands"][key])
        # Bridge x=0 -> x=1 cleanly for visual fan continuity
        x_fan = np.concatenate([[0], h_fc])
        p05 = np.concatenate([[hist[-1]], fb[:, 0]])
        p16 = np.concatenate([[hist[-1]], fb[:, 1]])
        p50 = np.concatenate([[hist[-1]], fb[:, 2]])
        p84 = np.concatenate([[hist[-1]], fb[:, 3]])
        p95 = np.concatenate([[hist[-1]], fb[:, 4]])

        ax.axvline(0, color=txt_muted, lw=0.9, ls="--", alpha=0.65)
        ax.plot(h_hist, hist, color=txt_main, lw=1.9, label="Actual FRED (to 2025Q3)")
        ax.fill_between(x_fan, p05, p95, color=col, alpha=0.14, label="90% Predictive Fan")
        ax.fill_between(x_fan, p16, p84, color=col, alpha=0.30, label="68% Predictive Fan")
        ax.plot(x_fan, p50, color=col, lw=2.2, label="Forecast Median")
        ax.set_xticks([-7, -3, 0, 4, 8, 12])
        ax.set_xticklabels(["23Q4", "24Q4", "25Q3", "+4Q", "+8Q", "+12Q"], fontsize=8.0)
        ax.set_xlabel("Horizon (2025Q4–2028Q3 Revised-Vintage Projections)", fontsize=8.4, labelpad=5)
        ax.set_title(f"C{idx + 1}. Density Forecast: {label}", loc="left", fontsize=9.6, fontweight="bold", pad=7)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#0F1724", edgecolor=grid_c)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---------------- Panel D (Bottom-Right): Honest 4-Way Interleaved Apple M5 Compute Benchmark ----------------
    ax_d = fig.add_subplot(outer[1, 1])
    rows = [
        ("Matched NEON-C — bvar_c_simd (<arm_neon.h>, clang -O3)", "bvar_c_simd", emerald, sp["c_simd_vs_python_compute"]),
        ("Matched Scalar C — bvar_c (clang -O3 -mcpu=native)", "bvar_c", violet, sp["c_vs_python_compute"]),
        (
            f"Raw ARM64+NEON — bvar_arm64 ({bi['total_bytes'] / 1024:.1f} KiB, 0 libc, 0 libm)",
            "bvar_arm64",
            cyan,
            sp["arm64_vs_python_compute"],
        ),
        ("Python + SciPy + NumPy (independent reference oracle)", "python_scipy", slate, 1.0),
    ]
    y_pos = np.arange(len(rows), dtype=np.float64) * 1.15
    mrb = res["timings_ms"]["median_run_breakdown"]
    grid_vals = [mrb[r[1]]["grid_ms"] for r in rows]
    sim_vals = [mrb[r[1]]["sim_ms"] for r in rows]
    tot_vals = [mrb[r[1]]["compute_ms"] for r in rows]

    # Stacked horizontal bars: Stage 1+2 (500-pt GLP grid) + Stage 3+4 (2,000 NIW draws & quantiles)
    ax_d.barh(y_pos, grid_vals, height=0.42, color=[r[2] for r in rows], alpha=0.95, zorder=3, label="Stage 1+2: 500-pt GLP Grid")
    ax_d.barh(
        y_pos,
        sim_vals,
        left=grid_vals,
        height=0.42,
        color=[r[2] for r in rows],
        alpha=0.52,
        edgecolor=[r[2] for r in rows],
        lw=1.1,
        zorder=3,
        label="Stage 3+4: 2,000 NIW Draws + IRFs + Forecasts",
    )

    ax_d.invert_yaxis()
    ax_d.set_yticks([])
    ax_d.set_ylim(y_pos[-1] + 0.65, -0.68)
    ax_d.set_xlim(0, max(tot_vals) * 1.32)
    ax_d.set_xlabel("Compute-Only Median Latency (ms, Lower is Faster · 2 Warmup + 7 Interleaved Rounds)", fontsize=8.8, labelpad=5)
    ax_d.set_title(
        f"D. 4-Way Interleaved Compute Benchmark ({res['hardware']['chip']})",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=7,
    )
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(axis="y", visible=False)
    ax_d.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#0F1724", edgecolor=grid_c)

    for yp, (title, key, _col, spd), tot, gm, sm in zip(y_pos, rows, tot_vals, grid_vals, sim_vals, strict=True):
        iqr = disp["compute"][key]["iqr"]
        ax_d.text(3.0, yp - 0.28, title, va="bottom", ha="left", fontsize=8.5, fontweight="bold", color=txt_main)
        ax_d.text(tot + 7.0, yp, f"{tot:.1f} ms ({spd:.2f}×)", va="center", ha="left", fontsize=9.1, fontweight="bold", color=txt_main)
        ax_d.text(
            3.0,
            yp + 0.28,
            f"IQR {iqr:.2f} ms  |  Grid {gm:.1f} ms + Sim {sm:.1f} ms  |  Wall {disp['wall'][key]['median']:.1f} ms",
            va="top",
            ha="left",
            fontsize=7.3,
            color=txt_muted,
        )

    # Editorial Title & Parity Receipt Footer
    fig.suptitle(
        "bvar-silicon: Conjugate NIW Bayesian VAR (GLP 2015) in Raw ARM64 + 128-bit NEON FP64",
        x=0.055,
        y=0.955,
        ha="left",
        fontsize=15.0,
        fontweight="bold",
        color=txt_main,
    )
    fig.text(
        0.055,
        0.910,
        f"Real Primary-Source FRED 8-Variable US Macro Panel ({ds['sample_start']}–{ds['sample_end']}, T={ds['T']}, p={ds['p']}, M={ds['M']})  ·  "
        f"{ds['n_grid']}-Point Exact Marginal Likelihood Grid + {ds['n_draws']:,} NIW Posterior Draws  ·  "
        f"{bi['total_bytes']:,} B Binary ({bi['instruction_count']:,} Insns, {bi['neon_fp64_arith_opcodes']} NEON FP64 Arith Ops, 0 libc/libm)",
        ha="left",
        fontsize=9.4,
        color=txt_muted,
    )

    p_py = par["arm64_vs_scipy"]
    p_cs = par["arm64_vs_c_simd_seeded_2000"]
    footer = (
        f"Exact FP64 Parity Class A (ARM64 vs SciPy):  best_idx={opt['best_idx']}/500 exact  |  |Δlog_ml*|={p_py['abs_best_log_ml']:.2e} ({p_py['ulp_best_log_ml']} ULP)  |  "
        f"max rel |Δlog_ml| (500 pts)={p_py['max_rel_log_ml_500']:.2e}  |  max|ΔB_post|={p_py['max_abs_B_post']:.2e}  |  max|ΔOmega|={p_py['max_abs_Omega_post']:.2e}\n"
        f"Seeded 2,000-Draw Band Parity (ARM64 vs NEON-C):  max|ΔIRF bands|={p_cs['max_abs_irf_bands']:.2e}  |  "
        f"max|ΔForecast bands|={p_cs['max_abs_fcst_bands']:.2e}  |  max|Δlog_ml (500 pts)|={p_cs['max_abs_log_ml_500']:.2e}"
    )
    fig.text(
        0.515,
        0.038,
        footer,
        ha="center",
        va="center",
        fontsize=8.1,
        color=txt_main,
        bbox={"boxstyle": "round,pad=0.52", "facecolor": "#0F1724", "edgecolor": grid_c, "lw": 1.0},
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
