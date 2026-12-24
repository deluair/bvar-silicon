# bvar-silicon

![bvar-silicon header](assets/header.jpg)

**Bayesian Vector Autoregression (Minnesota / Litterman–Doan–Sims Conjugate Normal–Inverse-Wishart Prior, Giannone–Lenza–Primiceri 2015 Closed-Form Marginal Likelihood Hyperparameter Selection & Exact Posterior IRF / Density Forecast Simulation) emitted directly into a 32.4 KiB raw ARM64+NEON Mach-O executable — zero compiler, zero assembler, zero linker, zero `libc`, zero `libm`.**

---

## Overview

`bvar-silicon` emits a complete Conjugate Normal–Inverse-Wishart (NIW) Bayesian VAR engine directly as Python-assembled raw 32-bit AArch64 + 128-bit NEON FP64 SIMD machine-code bytes (`dist/bvar_arm64`, **33,143 bytes**, **3,440 instructions**), using direct macOS XNU kernel traps (`svc #0x80`) and an inline SHA-256 `LC_CODE_SIGNATURE`.

Running on a real primary-source **8-variable US quarterly macroeconomic panel from FRED** (`GDPC1`, `PCECC96`, `GPDIC1`, `GDPDEF`, `PAYEMS`, `UNRATE`, `FEDFUNDS`, `GS10`, **1959Q1–2025Q3**, $T = 267$, VAR(4) estimation **1960Q1–2025Q3**, $T_{\text{eff}} = 263$, $M = 33$ regressors per equation), `dist/bvar_arm64` executes all four stages in a single native call:

1. **Univariate AR($p$) Scale Calibration ($\psi_i$)**: Estimates residual variances $\hat{\sigma}_i^2$ for each series via NEON 128-bit FP64 Gram matrices, Cholesky normal equations, and NEON `fmls.2d` residual sums of squares.
2. **Dummy-Observation Minnesota + Sum-of-Coefficients ($\mu$) + Single-Unit-Root ($\delta_{\text{sur}}$) Conjugate NIW Posterior**: Combines Litterman (1986) / Banbura–Giannone–Reichlin (2010) diagonal shrinkage $\Omega_0(\lambda, \alpha)$ with Doan–Litterman–Sims (1984) Sum-of-Coefficients ($K$ rows) and Sims (1993) Single-Unit-Root ($1$ row) dummy observations, forming cancellation-free positive-definite scale matrices $\Psi_{\text{pr}}, \Psi_{\text{post}}$.
3. **Exact Closed-Form GLP (2015) Log Marginal Likelihood over a 500-Point Grid**: Evaluates the exact prior-normalized marginal likelihood ratio $\ln p(Y \mid X, \lambda, \alpha, \mu, \delta_{\text{sur}}) = \ln p(Y, Y_d \mid X, X_d, \lambda, \alpha) - \ln p(Y_d \mid X_d, \lambda, \alpha)$ across **500 hyperparameter points** ($20\;\lambda \times 5\;\alpha \times 5\;\mu$, $\delta_{\text{sur}} = 1.0$) using standalone zero-`libm` IEEE-754 FP64 `_log_f64`, `_exp_f64`, and shifted Bernoulli-Stirling `_lgamma_f64` (`< 2e-16` relative accuracy) plus Cholesky log-determinants. On the US FRED panel, empirical-Bayes maximization selects $\lambda^* = 0.2363$, $\alpha^* = 2.0$, $\mu^* = 1.0$ (`idx = 212/500`, $\max \ln p(Y) = -3681.876029806$).
4. **Exact Posterior Simulation ($N = 2,000$ Draws), Cholesky IRFs & 12-Quarter Density Forecasts**:
   - SplitMix64-seeded **`xoshiro256**`** PRNG (inlined register-resident state),
   - 2-wide NEON FP64 Marsaglia Polar standard normals (`fmul.2d`, `faddp.2d`, `fdiv.2d`, `fsqrt.2d`) + exact Marsaglia–Tsang (2000) $\chi^2_{d_{\text{post}} - i}$ draws,
   - Exact Bartlett Inverse-Wishart draws $\Sigma^{(r)} \sim \mathcal{IW}(S_{\text{post}}, d_{\text{post}})$ and Matrix-Normal coefficient draws $B^{(r)} \mid \Sigma^{(r)} \sim \mathcal{MN}(B_{\text{post}}, \Omega_{\text{post}}, \Sigma^{(r)})$,
   - Register-tiled 4-wide NEON Cholesky IRF recursion ($\Theta_h^{(r)}$ for $h = 0 \dots 20$, all $8 \times 8$ shock-response pairs) and recursive 12-quarter out-of-sample predictive density forecasts (**2025Q4–2028Q3**),
   - $O(n)$ iterative 3-way Dutch National Flag Quickselect extracting exact linear-interpolation **5th, 16th, 50th, 84th, 95th** equal-tailed credible bands and NEON posterior means across all `1,440` series.

![bvar-silicon GLP marginal likelihood, posterior IRFs, density forecasts and Apple M5 benchmark](assets/bvar_benchmark.png)

---

## Live Disassembly Proof (`otool -tvj dist/bvar_arm64`)

Every instruction is emitted directly by [`silicon/build_bvar.py`](silicon/build_bvar.py) without `clang`, `as`, or `ld` (`nm -u dist/bvar_arm64` exits `0` with empty stdout; `codesign -vvv` valid on disk; **3,440 instructions**, **68 NEON FP64 opcodes**, **43 direct XNU `svc #0x80` traps**, **0 `mov x*, sp`**, **0 `mov x*, xzr`**, **0 `fmaxnm`/`fminnm`**, **0 `.long`**):

| Address | Raw Word | Disassembly (`otool -tvj`) | Role |
| :--- | :--- | :--- | :--- |
| `0x100001018` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_mmap` / `SYS_open` / `SYS_write`) |
| `0x100001d40` | `d53be049` | `mrs x9, CNTVCT_EL0` | Architectural 24 MHz monotonic compute timer (`CNTVCT_EL0` / `CNTFRQ_EL0`) |
| `0x100002464` | `1e61cc81` | `fcsel d1, d4, d1, gt` | Branchless FP64 mantissa range reduction ($m > \sqrt{2}$) in zero-`libm` `_log_f64` |
| `0x1000024f8` | `1e644022` | `frintn d2, d1` | Nearest-even integer reduction ($k = \text{round}(x/\ln 2)$) in zero-`libm` `_exp_f64` |
| `0x1000026cc` | `4e64cc40` | `fmla.2d v0, v2, v4` | 128-bit NEON 2-wide FP64 FMA for $X^\top X$, $X^\top Y$, Cholesky, $E^\top E$, IRFs |
| `0x1000026f8` | `7e70d800` | `faddp.2d d0, v0` | NEON horizontal FP64 pairwise lane reduction |
| `0x100002724` | `4ee1cc82` | `fmls.2d v2, v4, v1` | 128-bit NEON 2-wide FP64 residual subtraction $E = Y - X B_{\text{post}}$ |
| `0x100002dd0` | `6e63fc42` | `fdiv.2d v2, v2, v3` | 2-wide NEON FP64 division in Marsaglia Polar normal draw |
| `0x100002dd4` | `6ee1f842` | `fsqrt.2d v2, v2` | 2-wide NEON FP64 square root in Marsaglia Polar normal draw |

---

## Verified Numerical Parity (17-Digit FP64 & Class A / C Oracles)

Verified against an independent Python **SciPy** oracle ([`scripts/bvar_oracle.py`](scripts/bvar_oracle.py) using `scipy.linalg.cholesky`, `scipy.linalg.cho_solve`, `scipy.special.gammaln`), matched explicit `<arm_neon.h>` **NEON-C** ([`baselines/c/bvar_c_simd.c`](baselines/c/bvar_c_simd.c)), and matched **scalar C** ([`baselines/c/bvar_c.c`](baselines/c/bvar_c.c)):

### Parity Summary by Class

| Comparison | Parity Class | Metric | Max Error | Status |
| :--- | :--- | :--- | :---: | :---: |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | Empirical-Bayes argmax (`idx = 212 / 500`) | `0` (exact) | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | Optimal $\ln p(Y \mid \gamma^*)$ (`-3681.87603`) | `1.82e-12` (2 ULPs) | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | All 500 GLP grid $\ln p(Y \mid \gamma_g)$ | `9.82e-15` rel (`3.96e-11` abs)* | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | `psi` / `B_post` / `Sigma_mean` / `Omega_post` | `5.68e-14` / `2.22e-12` / `1.14e-13` / `8.64e-15` | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | `S_post` ($8 \times 8$ IW scale) | `1.66e-15` rel (`3.64e-11` abs) | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded exact) | All 500 GLP $\ln p(Y)$ / `B_post` | `5.46e-12` / `3.02e-14` | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded 2,000) | Posterior IRF bands (`1,344 × 6`) | `2.13e-14` | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded 2,000) | 12Q Density Forecast bands (`96 × 6`) | `1.24e-13` | PASS |
| `bvar_arm64` vs **Matched Scalar C** | **Class A** (seeded 2,000) | Posterior IRF / Forecast bands | `9.07e-13` / `3.73e-12` | PASS |
| `bvar_arm64` (2K) vs **SciPy MC** (2K ind.) | **Class C** (distributional) | Posterior Median IRF ($h=0 \dots 20$) | `7.87e-02` | PASS |

*\*At the loosest grid boundary (`idx = 479`, $\lambda = 2.0, \alpha = 1.0, \mu = 5.0$, $\ln p(Y) = -4026.876$), an independent 50-digit `mpmath` audit gives exact truth `-4026.875997839878951037`: SciPy deviates by `1.72e-11` and `bvar_arm64` deviates by `2.23e-11` (`5.5e-15` relative, opposite rounding signs from FMA/BLAS reduction order).*

### 15-Digit FP64 Spot Checks (US Macro Panel, 1959Q1–2025Q3)

| Quantity | `bvar_arm64` (Raw ARM64+NEON) | Python SciPy Oracle | `\|arm64 - SciPy\|` | `\|arm64 - NEON-C\|` |
| :--- | :---: | :---: | :---: | :---: |
| `max log p(Y \| gamma*) [idx=212]` | `-3681.876029806307088` | `-3681.876029806308907` | `1.82e-12` | `9.09e-13` |
| `log p(Y) [idx=0, lam=0.05]` | `-3917.541799115121648` | `-3917.541799115122103` | `4.55e-13` | `1.82e-12` |
| `psi[0]` (AR(4) GDP growth var) | `17.909317052928444` | `17.909317052928440` | `3.55e-15` | `3.55e-15` |
| `B_post[0, 0]` (GDP lag 1 -> GDP) | `0.014160675317965` | `0.014160675317975` | `9.86e-15` | `3.37e-16` |
| `B_post[6, 6]` (FF lag 1 -> FF) | `1.020794809835151` | `1.020794809835253` | `1.02e-13` | `4.44e-16` |
| `S_post[0, 0]` (GDP IW scale) | `3610.828687506642837` | `3610.828687506641472` | `1.36e-12` | `9.09e-13` |
| `Sigma_mean[6, 6]` (Fed Funds var) | `0.538993501551374` | `0.538993501551375` | `7.77e-16` | `4.44e-16` |
| `Omega_post[0, 0]` | `0.001141924033542` | `0.001141924033542` | `1.08e-18` | `0.00e+00` |

---

## Honest 4-Way Interleaved Apple M5 Benchmarks

Measured on **Apple M5 (`arm64`)** using **2 warmup + 7 interleaved rounds** (rotating engine order each round to cancel thermal/clock drift) on the identical binary input [`data/bvar_input.bin`](data/bvar_input.bin) ($T = 267, K = 8, p = 4, M = 33$, **500-point GLP grid + 2,000 exact NIW posterior draws + 8×8×21 IRFs + 12Q forecasts**). All three native binaries pre-allocate every workspace buffer before reading `CNTVCT_EL0` (`24 MHz`) and use identical 3-way Quickselect quantile extraction; both C baselines compile cleanly with `Apple clang 21.0.0 -O3 -mcpu=native -fno-fast-math`. Full dispersion is archived in [`data/benchmark_results.json`](data/benchmark_results.json).

| Engine | Compute Median [min–max] (ms) | IQR (ms) | Stage 1+2 Grid (ms) | Stage 3+4 Sim (ms) | Wall Median (ms) | vs SciPy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dist/bvar_c_simd`** (`<arm_neon.h>`, `clang -O3`) | **89.19** [83.81–96.77] | 6.55 | 13.86 | 74.25 | 92.85 | **5.54×** |
| **`dist/bvar_c`** (scalar C, `clang -O3 -mcpu=native`) | **97.65** [90.99–100.62] | 5.97 | 13.19 | 82.81 | 101.44 | **5.06×** |
| **`dist/bvar_arm64`** (32.4 KiB, 0 `libc`, 0 `libm`) | **106.66** [100.44–124.99] | 11.29 | 16.32 | 90.33 | 111.13 | **4.64×** |
| **Python + SciPy + NumPy** (independent oracle) | 494.38 [462.02–521.92] | 22.75 | 41.08 | 453.29 | 494.39 | 1.00× |

---

## Scope, Econometric Qualifications & Limitations

1. **Conjugate Normal–Inverse-Wishart Prior Only**: `bvar-silicon` implements the Kronecker-structured conjugate NIW Minnesota + Sum-of-Coefficients + Single-Unit-Root prior (Kadiyala & Karlsson 1997; Banbura, Giannone & Reichlin 2010; Giannone, Lenza & Primiceri 2015), which admits exact closed-form marginal likelihoods and direct i.i.d. posterior draws without MCMC burn-in. Asymmetric Litterman priors (distinct own- vs cross-variable shrinkage $\theta < 1$), stochastic volatility (`BVAR-SV`, Carriero–Clark–Marcellino 2019), and time-varying parameter VARs (`TVP-VAR`, Primiceri 2005) break Kronecker conjugacy and require Gibbs/HMC samplers; they are explicitly out of scope here.
2. **Large-System Scaling (`K >= 50`)**: Single-threaded hand-emitted NEON is built for canonical small-to-medium macroeconomic BVARs ($1 \le K \le 32$, $1 \le p \le 16$, $M \le 513$). For ultra-high-dimensional BVARs ($K \ge 50$, $M > 200$), multi-threaded Apple Accelerate BLAS/LAPACK (`dpotrf` / `dgemm` on AMX) outperforms single-threaded NEON by an order of magnitude.
3. **Honest Comparison vs Apple Clang 21**: On aligned interleaved trials, `dist/bvar_arm64` (`106.66 ms`) runs **4.64×** faster than Python+SciPy (`494.38 ms`), while `clang -O3 -mcpu=native` explicit NEON-C (`89.19 ms`) and auto-vectorized scalar C (`97.65 ms`) lead raw ARM64 by `16.4%` and `8.4%` respectively due to LLVM instruction scheduling across 3-way Quickselect and strided draw-scatter writes.
4. **Mach-O Loader & Timer Notes**: `dist/bvar_arm64` declares `/usr/lib/libSystem.B.dylib` solely to satisfy macOS `dyld` main-executable load requirements (`nm -u dist/bvar_arm64` exits `0` with zero imported symbols; all OS I/O uses direct `svc #0x80` traps). Compute timers read Apple Silicon's fixed-frequency `CNTVCT_EL0` architectural counter (`CNTFRQ_EL0 = 24,000,000 Hz`, ~41.7 ns resolution).
5. **macOS Apple Silicon Only**: Emits macOS `arm64` Mach-O headers and XNU syscalls directly; not portable to Linux or `x86_64`.

---

## Primary-Source FRED Data Provenance & End-of-Sample Audit

All 8 series in [`data/raw/`](data/raw/) are downloaded directly from the Federal Reserve Bank of St. Louis (**FRED**) and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) with strict LF line endings:

| Index | FRED ID | Transform | Variable | Own Lag-1 Prior ($\delta_i$) |
| :---: | :--- | :--- | :--- | :---: |
| 0 | `GDPC1` | $400 \Delta \ln(\text{GDPC1})$ | Real GDP Growth (ann. %) | `0.0` |
| 1 | `PCECC96` | $400 \Delta \ln(\text{PCECC96})$ | Real PCE Growth (ann. %) | `0.0` |
| 2 | `GPDIC1` | $400 \Delta \ln(\text{GPDIC1})$ | Real Investment Growth (ann. %) | `0.0` |
| 3 | `GDPDEF` | $400 \Delta \ln(\text{GDPDEF})$ | GDP Deflator Inflation (ann. %) | `0.0` |
| 4 | `PAYEMS` | $400 \Delta \ln(\overline{\text{PAYEMS}}_q)$ | Nonfarm Payroll Growth (ann. %) | `0.0` |
| 5 | `UNRATE` | Quarterly mean (%) | Civilian Unemployment Rate (%) | `1.0` |
| 6 | `FEDFUNDS` | Quarterly mean (%) | Effective Federal Funds Rate (%) | `1.0` |
| 7 | `GS10` | Quarterly mean (%) | 10-Year Treasury Yield (%) | `1.0` |

- **Explicit End-of-Sample Handling (Zero Silent Deletion)**: Raw FRED `UNRATE` contains a missing observation at `2025-10-01` (leaving `2025Q4` with only 2/3 months), and `2026Q4` is partial across monthly series. Rather than silently deleting or interpolating `2025Q4` and splicing `2026Q1–2026Q3`, `scripts/fetch_data.py` terminates the contiguous panel cleanly at **`2025Q3`** (`1959Q1–2025Q3`, $T = 267$, estimation `1960Q1–2025Q3`, $T_{\text{eff}} = 263$) and logs the exact missing dates and excluded trailing quarters in `data/manifest.json`.
- **Citations**:
  - Doan, T., Litterman, R., & Sims, C. (1984). Forecasting and Conditional Projection Using Realistic Prior Distributions. *Econometric Reviews*, 3(1), 1–100.
  - Litterman, R. B. (1986). Forecasting with Bayesian Vector Autoregressions — Five Years of Experience. *Journal of Business & Economic Statistics*, 4(1), 25–38.
  - Sims, C. A., & Zha, T. (1998). Bayesian Methods for Dynamic Multivariate Models. *International Economic Review*, 39(4), 949–968.
  - Banbura, M., Giannone, D., & Reichlin, L. (2010). Large Bayesian Vector Auto Regressions. *Journal of Applied Econometrics*, 25(1), 71–92.
  - Giannone, D., Lenza, M., & Primiceri, G. E. (2015). Prior Selection for Vector Autoregressions. *Review of Economics and Statistics*, 97(2), 436–451.

---

## Quickstart & 6-Gate Local Verification

```bash
# 1. Run all 6 mandatory local verification gates (build, ruff, binary hygiene, parity + adversarial guards, manifest, zero-billable-CI)
./scripts/verify.sh

# 2. Re-run 4-way interleaved benchmark & regenerate publication figure (optional; results already committed)
PYTHONPATH=. uv run --with numpy --with scipy python3 scripts/benchmark.py
uv run --with matplotlib --with numpy python3 scripts/make_chart.py

# 3. Re-fetch raw FRED primary-source CSVs from network (optional; already pinned with SHA-256 manifest)
python3 scripts/fetch_data.py --refetch
```

## License

MIT — see [`LICENSE`](LICENSE).
