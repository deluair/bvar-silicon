# bvar-silicon

![bvar-silicon header](assets/header.jpg)

**Bayesian Vector Autoregression (Minnesota / Litterman–Doan–Sims Conjugate Normal–Inverse-Wishart Prior, Banbura–Giannone–Reichlin 2010 Eq. 9 Sum-of-Coefficients Prior, Giannone–Lenza–Primiceri 2015 Closed-Form Marginal Likelihood Hyperparameter Selection & Exact Posterior IRF / Density Forecast Simulation) emitted directly into a 32.4 KiB raw ARM64+NEON Mach-O executable — zero compiler, zero assembler, zero linker, zero `libc`, zero `libm`.**

---

## Overview

`bvar-silicon` emits a complete Conjugate Normal–Inverse-Wishart (NIW) Bayesian VAR engine directly as Python-assembled raw 32-bit AArch64 + 128-bit NEON FP64 SIMD machine-code bytes (`dist/bvar_arm64`, **33,143 bytes**, **3,656 instructions**), using direct macOS XNU kernel traps (`svc #0x80`) and an inline SHA-256 `LC_CODE_SIGNATURE`.

Running on a primary-source **8-variable US quarterly macroeconomic panel from FRED** (`GDPC1`, `PCECC96`, `GPDIC1`, `GDPDEF`, `PAYEMS`, `UNRATE`, `FEDFUNDS`, `GS10`, **1959Q1–2025Q3**, $T = 267$, VAR(4) estimation **1960Q1–2025Q3**, $T_{\text{eff}} = 263$, $M = 33$ regressors per equation), `dist/bvar_arm64` executes all four stages in a single native call:

1. **Univariate AR($p$) Scale Calibration ($\psi_i$)**: Estimates residual variances $\hat{\sigma}_i^2$ for each series via NEON 128-bit FP64 Gram matrices, Cholesky normal equations, and NEON `fmls.2d` residual sums of squares.
2. **Dummy-Observation Minnesota + BGR (2010) Eq. (9) Sum-of-Coefficients ($\mu$) + Sims (1993) Single-Unit-Root ($\delta_{\text{sur}}$) Conjugate NIW Posterior**: Combines Litterman (1986) / Banbura–Giannone–Reichlin (2010) diagonal shrinkage $\Omega_0(\lambda, \alpha)$ with BGR (2010, eq. 9) $\delta$-scaled Sum-of-Coefficients dummies $\operatorname{diag}(\delta_1 \bar{y}_{0,1}, \dots, \delta_K \bar{y}_{0,K}) / \mu$ ($K$ rows, vanishing identically for growth-rate series with $\delta_i = 0$) and Sims (1993) Single-Unit-Root dummy ($1$ row), forming cancellation-free positive-definite scale matrices $\Psi_{\text{pr}}, \Psi_{\text{post}}$.
3. **Exact Closed-Form GLP (2015) Log Marginal Likelihood over a 500-Point Grid**: Evaluates the exact prior-normalized marginal likelihood ratio $\ln p(Y \mid X, \lambda, \alpha, \mu, \delta_{\text{sur}}) = \ln p(Y, Y_d \mid X, X_d, \lambda, \alpha) - \ln p(Y_d \mid X_d, \lambda, \alpha)$ across **500 hyperparameter points** ($20\;\lambda \times 5\;\alpha \times 5\;\mu$, $\delta_{\text{sur}} = 1.0$) using standalone zero-`libm` IEEE-754 FP64 `_log_f64`, overflow/underflow-guarded `_exp_f64`, and shifted Bernoulli-Stirling `_lgamma_f64` (`< 1e-15` relative accuracy; worst-case ~`8.9e-16` at $\ln\Gamma(6)$ from log-series truncation) plus Cholesky log-determinants. On the US FRED panel, empirical-Bayes maximization selects $\lambda^* = 0.2870$, $\alpha^* = 2.5$, $\mu^* = 0.5$ (`idx = 241/500`, $\max \ln p(Y) = -3688.840824514$).
4. **Exact Posterior Simulation ($N = 2,000$ Draws), Cholesky IRFs & 12-Quarter Predictive Density Projections**:
   - SplitMix64-seeded **`xoshiro256**`** PRNG (inlined register-resident state),
   - 2-wide NEON FP64 Marsaglia Polar standard normals (`fmul.2d`, `faddp.2d`, `fdiv.2d`, `fsqrt.2d`) + exact Marsaglia–Tsang (2000) $\chi^2_{d_{\text{post}} - i}$ draws,
   - Exact Bartlett Inverse-Wishart draws $\Sigma^{(r)} \sim \mathcal{IW}(S_{\text{post}}, d_{\text{post}})$ and Matrix-Normal coefficient draws $B^{(r)} \mid \Sigma^{(r)} \sim \mathcal{MN}(B_{\text{post}}, \Omega_{\text{post}}, \Sigma^{(r)})$,
   - Register-tiled 8-wide NEON Cholesky IRF recursion ($\Theta_h^{(r)}$ for $h = 0 \dots 20$, all $8 \times 8$ shock-response pairs) and recursive 12-quarter revised-vintage predictive density projections (**2025Q4–2028Q3**), with strict non-finite draw rejection (exit code `12`) before summarization,
   - $O(n)$ iterative 3-way Dutch National Flag Quickselect (strictly ordered `b.mi`/`b.gt` partitioning) extracting exact linear-interpolation **5th, 16th, 50th, 84th, 95th** equal-tailed credible bands and NEON posterior means across all `1,440` series.

![bvar-silicon GLP marginal likelihood, posterior IRFs, density forecasts and Apple M5 benchmark](assets/bvar_benchmark.png)

---

## Live Disassembly Proof (`otool -tvj dist/bvar_arm64`)

Every instruction is emitted directly by [`silicon/build_bvar.py`](silicon/build_bvar.py) without `clang`, `as`, or `ld` (`nm -u dist/bvar_arm64` exits `0` with empty stdout; `codesign -vvv` valid on disk; **3,656 instructions**, **79 NEON FP64 arithmetic `.2d` opcodes** / **119 `.2d` instructions** / **87 total SIMD vector instructions**, **45 direct XNU `svc #0x80` traps**, **0 unexpected reg-31 (`sp`/`xzr`/`wsp`/`wzr`) instructions**, **0 `fmaxnm`/`fminnm`**, **0 `.long`**):

| Address | Raw Word | Disassembly (`otool -tvj`) | Role |
| :--- | :--- | :--- | :--- |
| `0x100001018` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (`SYS_mmap` / `SYS_open` / `SYS_write`) |
| `0x100001d40` | `d53be049` | `mrs x9, CNTVCT_EL0` | Architectural monotonic compute timer (`CNTVCT_EL0` / `CNTFRQ_EL0`) |
| `0x100002478` | `1e61cc81` | `fcsel d1, d4, d1, gt` | Branchless FP64 mantissa range reduction ($m > \sqrt{2}$) in zero-`libm` `_log_f64` |
| `0x10000252c` | `1e644022` | `frintn d2, d1` | Nearest-even integer reduction ($k = \text{round}(x/\ln 2)$) in zero-`libm` `_exp_f64` |
| `0x1000026b0` | `6f00e400` | `movi.2d v0, #0000000000000000` | Dependency-breaking Apple Silicon NEON zero idiom (eliminates false RAW serialization) |
| `0x100002724` | `4e64cc40` | `fmla.2d v0, v2, v4` | 128-bit NEON 2-wide FP64 FMA for $X^\top X$, $X^\top Y$, Cholesky, $E^\top E$, $W_B$, IRFs |
| `0x100002748` | `7e70d800` | `faddp.2d d0, v0` | NEON horizontal FP64 pairwise lane reduction |
| `0x100002770` | `4fc05082` | `fmls.2d v2, v4, v0[0]` | Indexed-element 128-bit NEON FP64 residual subtraction $E = Y - X B_{\text{post}}$ (zero `dup`) |
| `0x100002a7c` | `4ddfcc04` | `ld1r.2d { v4 }, [x0], #8` | Fused load-broadcast + post-increment in register-tiled Cholesky solve, $W_B$, and IRFs |
| `0x100003034` | `6e63fc42` | `fdiv.2d v2, v2, v3` | 2-wide NEON FP64 division in Marsaglia Polar normal draw |
| `0x100003038` | `6ee1f842` | `fsqrt.2d v2, v2` | 2-wide NEON FP64 square root in Marsaglia Polar normal draw |

---

## Verified Numerical Parity (15-Digit FP64 & Class A / C Oracles)

Verified against an independent Python **SciPy** oracle ([`scripts/bvar_oracle.py`](scripts/bvar_oracle.py) using `scipy.linalg.cholesky`, `scipy.linalg.cho_solve`, `scipy.special.gammaln`), matched explicit `<arm_neon.h>` **NEON-C** ([`baselines/c/bvar_c_simd.c`](baselines/c/bvar_c_simd.c)), and matched **scalar C** ([`baselines/c/bvar_c.c`](baselines/c/bvar_c.c)):

### Parity Summary by Class

| Comparison | Parity Class | Metric | Max Error | Status |
| :--- | :--- | :--- | :---: | :---: |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | Empirical-Bayes argmax (`idx = 241 / 500`) | `0` (exact) | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | Optimal $\ln p(Y \mid \gamma^*)$ (`-3688.84082`) | `4.55e-13` (1 ULP) | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | All 500 GLP grid $\ln p(Y \mid \gamma_g)$ | `1.03e-14` rel (`4.05e-11` abs) | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | `psi` / `B_post` / `Sigma_mean` / `Omega_post` | `5.68e-14` / `2.78e-12` / `5.68e-14` / `8.62e-15` | PASS |
| `bvar_arm64` vs **Python SciPy** | **Class A** (exact FP64) | `S_post` ($8 \times 8$ IW scale) | `1.68e-15` rel (`1.46e-11` abs) | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded exact) | All 500 GLP $\ln p(Y)$ / `B_post` | `3.18e-12` / `0.00e+00` | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded 2,000 bands) | Posterior IRF summary bands (`1,344 × 6`) | `6.22e-15` | PASS |
| `bvar_arm64` vs **Matched NEON-C** | **Class A** (seeded 2,000 bands) | 12Q Density Forecast summary bands (`96 × 6`) | `3.55e-14` | PASS |
| `bvar_arm64` vs **Matched Scalar C** | **Class A** (seeded 2,000 bands) | Posterior IRF / Forecast summary bands | `8.46e-13` / `3.55e-12` | PASS |
| `bvar_arm64` (2K) vs **SciPy MC** (2K ind.) | **Class C** (distributional) | Posterior Median IRF / Mean IRF ($h=0 \dots 20$) | `8.29e-02` / `3.25e-02` | PASS |
| `bvar_arm64` (2K) vs **SciPy MC** (2K ind.) | **Class C** (distributional) | Posterior Median Forecast / Mean Forecast ($h=1 \dots 12$)* | `1.84` / `1.30` | PASS |

*\*Class C compares two independent 2,000-draw Monte Carlo samplers (`xoshiro256**` vs NumPy `PCG64`). The largest raw forecast-median discrepancy (`1.84` annualized percentage points) occurs on `inv_growth` at horizon `h = 8`, whose posterior 68% predictive interval width is `32.18` percentage points (`5.7%` of the 68% width, consistent with $N = 2{,}000$ independent-sample Monte Carlo error). Standardized median, mean, and quantile checks across all IRF and forecast horizons are enforced in [`tests/test_parity.py`](tests/test_parity.py).*

### 15-Digit FP64 Spot Checks (US Macro Panel, 1959Q1–2025Q3)

| Quantity | `bvar_arm64` (Raw ARM64+NEON) | Python SciPy Oracle | `\|arm64 - SciPy\|` | `\|arm64 - NEON-C\|` |
| :--- | :---: | :---: | :---: | :---: |
| `max log p(Y \| gamma*) [idx=241]` | `-3688.840824513911002` | `-3688.840824513910547` | `4.55e-13` | `0.00e+00` |
| `log p(Y) [idx=0, lam=0.05]` | `-3790.280706625711121` | `-3790.280706625711121` | `0.00e+00` | `9.09e-13` |
| `psi[0]` (AR(4) GDP growth var) | `17.909317052928444` | `17.909317052928440` | `3.55e-15` | `0.00e+00` |
| `B_post[0, 0]` (GDP lag 1 -> GDP) | `-0.049930679613332` | `-0.049930679613324` | `8.24e-15` | `0.00e+00` |
| `B_post[6, 6]` (FF lag 1 -> FF) | `1.035256725105441` | `1.035256725105567` | `1.25e-13` | `0.00e+00` |
| `S_post[0, 0]` (GDP IW scale) | `3560.684428915391418` | `3560.684428915392783` | `1.36e-12` | `0.00e+00` |
| `Sigma_mean[6, 6]` (Fed Funds var) | `0.543351392855230` | `0.543351392855231` | `5.55e-16` | `0.00e+00` |
| `Omega_post[0, 0]` | `0.001436230113166` | `0.001436230113166` | `3.69e-18` | `0.00e+00` |

---

## Honest 4-Way Interleaved Apple M5 Max Benchmarks

Measured on **Apple M5 Max (`arm64`)** using **2 warmup + 7 interleaved rounds** (rotating engine order each round to cancel thermal/clock drift) on the identical binary input [`data/bvar_input.bin`](data/bvar_input.bin) ($T = 267, K = 8, p = 4, M = 33$, **500-point GLP grid + 2,000 exact NIW posterior draws + 8×8×21 IRFs + 12Q projections**). All three native binaries pre-allocate every workspace buffer before reading `CNTVCT_EL0` and convert ticks using each binary's own `CNTFRQ_EL0` (`bvar_arm64` reports `24 MHz` under its macOS 14.0 `LC_BUILD_VERSION`, while `clang`-compiled `bvar_c` and `bvar_c_simd` report `1,000 MHz` under the macOS SDK; each binary divides by its own `CNTFRQ_EL0`). Both C baselines compile cleanly with `Apple clang 21.0.0 -O3 -mcpu=native -fno-fast-math` (strict IEEE-754, zero `-ffast-math`), and `bvar_c_simd` matches `bvar_arm64`'s 8-wide NEON register tiling across Cholesky solve, $W_B$, and IRFs. Stage columns show the paired `grid + sim` split of the median-total-compute run (so `Stage 1+2 + Stage 3+4 = Compute Median` identically); independent stage medians and full dispersion are archived in [`data/benchmark_results.json`](data/benchmark_results.json).

| Engine | Compute Median [min–max] (ms) | IQR (ms) | Stage 1+2 Grid (ms) | Stage 3+4 Sim (ms) | Wall Median (ms) | vs SciPy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dist/bvar_arm64`** (32.4 KiB, 0 `libc`, 0 `libm`) | **69.21** [69.02–69.45] | 0.30 | 8.39 | 60.82 | 72.58 | **6.30×** |
| **`dist/bvar_c_simd`** (`<arm_neon.h>`, `clang -O3`, 8-wide matched) | **71.28** [71.02–71.43] | 0.16 | 9.71 | 61.57 | 74.70 | **6.11×** |
| **`dist/bvar_c`** (scalar C, `clang -O3 -mcpu=native`) | **83.72** [83.36–84.08] | 0.23 | 11.86 | 71.86 | 86.92 | **5.20×** |
| **Python + SciPy + NumPy** (independent oracle) | 435.77 [433.16–440.99] | 4.12 | 38.75 | 397.01 | 435.79 | 1.00× |

---

## Scope, Limitations & Parity Diagnosis

1. **Parity Ceiling vs Compiled C (`clang -O3 -mcpu=native -fno-fast-math`)**: After removing genuine assembly-side handicaps in `silicon/build_bvar.py` and matching the identical 8-wide NEON register tiling in `baselines/c/bvar_c_simd.c`, `dist/bvar_arm64` (`69.21 ms`) and matched NEON-C (`71.28 ms`) sit in a **true `1.03×` tie** (`2.9%` gap, well within `[0.95×, 1.05×]`), while both run `> 6.1×` faster than Python+SciPy (`435.77 ms`). Roughly **65% of total runtime (`~45 ms`)** is spent in Stage 4 3-way Dutch National Flag Quickselect over `1,440 × 2,000` random Monte Carlo draws, which is branch-misprediction bound identically across raw ARM64 and LLVM codegen; raw ARM64 retains a modest `1.16×` edge on Stage 1+2 (`8.39 ms` vs `9.71 ms`) primarily on residual `E = Y - X B` updates (`_axpy_neg_f64_neon`) and Cholesky loops.
2. **System Size Bounds (`K <= 32`) & Single-Threaded Execution**: `bvar-silicon` is single-threaded and rejects inputs with $K > 32$ or $p > 16$ ($M > 513$, exit code `10`). Larger macro BVARs ($K > 32$) are out of scope and require multi-threaded BLAS/LAPACK implementations.
3. **Conjugate Homoskedastic Gaussian NIW Prior Only (Including COVID-2020 Outliers)**: The engine implements the Kronecker-structured conjugate NIW Minnesota + BGR (2010) eq. (9) SOC + Sims (1993) SUR prior (Kadiyala & Karlsson 1997; Banbura, Giannone & Reichlin 2010; Giannone, Lenza & Primiceri 2015), which yields exact closed-form marginal likelihoods and i.i.d. posterior draws without MCMC burn-in. Asymmetric own- vs cross-variable Litterman priors ($\theta < 1$), stochastic volatility (`BVAR-SV`, Carriero–Clark–Marcellino 2019), time-varying parameter VARs (`TVP-VAR`, Primiceri 2005), and COVID-2020 volatility scaling (Lenza & Primiceri 2022) break Kronecker conjugacy and are out of scope. Because the 1959Q1–2025Q3 sample includes extreme 2020Q2–2020Q3 observations under homoskedastic Gaussian innovations, residual scales and forecast fans reflect full-sample variance including the pandemic shock.
4. **Unrestricted Posterior Draws (No Stationarity / Stability Filter)**: Posterior draws are sampled directly from the exact conjugate NIW posterior without discarding explosive draws whose companion matrix has a root $\ge 1$. On the US FRED panel at the empirical-Bayes optimum, **65 / 2,000 draws (`3.25%`)** have a companion eigenvalue modulus $\ge 1.0$. While all 2,000 draws remain finite over the 20-quarter IRF and 12-quarter forecast horizons on this panel, adversarial or extreme priors that overflow to non-finite IRF/forecast values are explicitly rejected before summarization with exit code `12`.
5. **Recursive Cholesky Identification & Short-Horizon Puzzles**: Structural IRFs rely on recursive Cholesky ordering (`GDPC1` $\to$ `PCECC96` $\to$ `GPDIC1` $\to$ `GDPDEF` $\to$ `PAYEMS` $\to$ `UNRATE` $\to$ `FEDFUNDS` $\to$ `GS10`), which is a strong identifying assumption sensitive to variable ordering. Under this ordering and homoskedastic specification, a +1 SD Federal Funds shock exhibits a classic short-horizon output/price puzzle at $h = 1$: median Real GDP growth rises by **`+0.30` ann. %** and median GDP Deflator inflation rises by **`+0.17` ann. %** before turning contractionary at medium horizons.
6. **No Zero Lower Bound (ZLB)**: Linear Gaussian predictive densities do not enforce a lower bound on nominal interest rates; the 90% predictive fan for `FEDFUNDS` reaches a minimum 5th percentile of **`-0.43%`** over 2025Q4–2028Q3.
7. **Revised-Vintage Data & Unverified Pseudo-Out-of-Sample Projections**: The panel uses latest-vintage revised FRED series (not real-time ALFRED vintages), and the 2025Q4–2028Q3 projections are unconditional predictive density forecasts with no rolling out-of-sample MSFE/CRPS evaluation. Note also that unlike BGR's log-level specification for output/prices, series 0–4 enter as annualized quarterly log-differences (`400 * dln`) with $\delta_i = 0$ (so their BGR eq. 9 SOC dummies vanish identically) while series 5–7 enter in levels with $\delta_i = 1$.
8. **Plug-in Scale $\hat{\psi}_i$, Discrete Grid & Fixed $\delta_{\text{sur}}$**: Univariate AR($p$) residual variances $\hat{\psi}_i$ are plug-in estimates rather than jointly sampled, and hyperparameters $(\lambda, \alpha, \mu)$ are selected via point maximization on a discrete 500-point grid with $\delta_{\text{sur}} = 1.0$ fixed. Posterior credible intervals condition on $(\lambda^*, \alpha^*, \mu^*, \delta_{\text{sur}})$ and do not propagate hyperparameter uncertainty (unlike the hierarchical Metropolis step in GLP 2015).
9. **Seeded Band Parity vs Raw Draw Dumps**: Native binaries output the 6 summary statistics (`p05, p16, p50, p84, p95, mean`) per IRF/forecast series rather than dumping all `2,000 × 1,440` raw draws to disk; thus Class A seeded parity between `bvar_arm64`, `bvar_c_simd`, and `bvar_c` verifies exact agreement across all `8,640` summary-band outputs under identical `xoshiro256**` streams, while Class C validates distributional consistency against an independent NumPy/SciPy `PCG64` sampler.
10. **Mach-O Loader, Timers & Platform Scope**: `dist/bvar_arm64` declares `/usr/lib/libSystem.B.dylib` solely to satisfy macOS `dyld` main-executable load requirements (`nm -u dist/bvar_arm64` exits `0` with zero imported symbols; all OS I/O uses direct `svc #0x80` traps). Compute timers read `CNTVCT_EL0` / `CNTFRQ_EL0` per binary (`24 MHz` for `bvar_arm64`, `1,000 MHz` for `clang` C binaries). Emits macOS `arm64` Mach-O headers and XNU syscalls directly; not portable to Linux or `x86_64`.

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

- **Explicit End-of-Sample Handling (Zero Silent Deletion)**: Raw FRED `UNRATE` contains a missing observation at `2025-10-01` (leaving `2025Q4` with only 2/3 months), and `2026Q4` is partial across monthly series. Rather than silently deleting or interpolating `2025Q4` and splicing `2026Q1–2026Q3`, `scripts/fetch_data.py` terminates the contiguous panel cleanly at **`2025Q3`** (`1959Q1–2025Q3`, $T = 267$, estimation `1960Q1–2025Q3`, $T_{\text{eff}} = 263$) and logs the exact missing dates and excluded trailing quarters in `data/manifest.json`. Re-running `scripts/fetch_data.py` from cached raw CSVs preserves the original `retrieved_utc` timestamp byte-for-byte.
- **References**:
  - Doan, T., Litterman, R., & Sims, C. (1984). Forecasting and Conditional Projection Using Realistic Prior Distributions. *Econometric Reviews*, 3(1), 1–100.
  - Litterman, R. B. (1986). Forecasting with Bayesian Vector Autoregressions — Five Years of Experience. *Journal of Business & Economic Statistics*, 4(1), 25–38.
  - Sims, C. A. (1993). A Nine-Variable Probabilistic Macroeconomic Forecasting Model. In J. H. Stock & M. W. Watson (Eds.), *Business Cycles, Indicators, and Forecasting* (pp. 179–212). NBER / University of Chicago Press.
  - Kadiyala, K. R., & Karlsson, S. (1997). Numerical Methods for Estimation and Inference in Bayesian VAR-Models. *Journal of Applied Econometrics*, 12(2), 99–132.
  - Sims, C. A., & Zha, T. (1998). Bayesian Methods for Dynamic Multivariate Models. *International Economic Review*, 39(4), 949–968.
  - Marsaglia, G., & Tsang, W. W. (2000). A Simple Method for Generating Gamma Variables. *ACM Transactions on Mathematical Software*, 26(3), 363–372.
  - Primiceri, G. E. (2005). Time Varying Structural Vector Autoregressions and Monetary Policy. *Review of Economic Studies*, 72(3), 821–852.
  - Banbura, M., Giannone, D., & Reichlin, L. (2010). Large Bayesian Vector Auto Regressions. *Journal of Applied Econometrics*, 25(1), 71–92.
  - Giannone, D., Lenza, M., & Primiceri, G. E. (2015). Prior Selection for Vector Autoregressions. *Review of Economics and Statistics*, 97(2), 436–451.
  - Carriero, A., Clark, T. E., & Marcellino, M. (2019). Large Bayesian Vector Autoregressions with Stochastic Volatility and Non-Conjugate Priors. *Journal of Econometrics*, 212(1), 137–154.
  - Lenza, M., & Primiceri, G. E. (2022). How to Estimate a Vector Autoregression after March 2020. *Journal of Applied Econometrics*, 37(4), 688–699.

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

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (bvar-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics ties raw ARM64 (`1.03×`, `69.21 ms` vs `71.28 ms` on Apple M5 Max) and is strictly better for production.** Once assembly-side handicaps are removed from `bvar_arm64` and both engines share the same 8-wide NEON register tiling, hand-emitted ARM64+NEON and `clang -O3 -mcpu=native -fno-fast-math` land in a statistical tie (`< 3%` difference, dominated by `~45 ms` of branch-misprediction-bound Quickselect). Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend, Rust/C delivers effectively identical speed with compile-time safety, `x86_64`/Linux portability, and trivial multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` auto-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`GLP 500-grid NIW BVAR + 2,000 posterior IRFs`) | **`69.21 ms`** (`1.00×`) | `71.28 ms` (**`1.03×` tie**) | `83.72 ms` (`1.21×`) | 435.77 ms (`6.30×` vs Python/SciPy) |
| **Binary Footprint & Imports** | **`33,143 B`**, `119` `.2d` ops, **`0` libc/libm imports** | `51,128 B` (`clang`/LLVM; same backend as `rustc`) | `51,080 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Value |
| :--- | :--- |
| **Hardware & Compiler** | Apple M5 Max (`arm64`, macOS 27.3.1), `Apple clang 21.0.0 -O3 -mcpu=native -fno-fast-math` |
| **Prior Ratio (Pre-Audit)** | `0.83×` published (`92.80 ms` vs `76.86 ms` M5); `0.8225×` pre-fix live on M5 Max (`94.25 ms` vs `77.52 ms`) |
| **`arm64_ms` (Post-Audit)** | **`69.21 ms`** median (`[69.02–69.45 ms]`, IQR `0.30 ms`; grid `8.39 ms` + sim `60.82 ms`) |
| **`fair_c_ms` (Post-Audit, Matched 8-wide NEON-C)** | **`71.28 ms`** median (`[71.02–71.43 ms]`, IQR `0.16 ms`; grid `9.71 ms` + sim `61.57 ms`) |
| **`live_ratio` (`fair_c_ms / arm64_ms`)** | **`1.030×`** (`1.0299×`; grid `1.16×`, sim `1.01×`) |
| **`asm_handicap_found`** | **Yes (Case B — 5 concrete assembly-side handicaps fixed, plus matched 8-wide tiling in C-SIMD):** (1) `eor.16b vN, vN, vN` is NOT a dependency-breaking zero idiom on Apple M5, creating false RAW chains across consecutive rows/dots (`movi.2d vN, #0` alone cut `6.42 ms`: `br` `1.87 -> 0.37 ms`, `wb` `1.03 -> 0.54 ms`, `irf` `8.78 -> 4.83 ms`, `grid` `9.37 -> 8.45 ms`); (2) inner-loop `mul`s + `dup.2d` + double-branch top-tested loops in `_sim_irf` (`16.92 ms` pre-fix), `_sim_wb` (`1.98 ms`), `_cholesky_lower` (`4.59 ms`), `_dot_f64_neon`, `_axpy_*`; (3) missing 4-wide `ldp_q` unroll in `_sim_br` (`2.04 ms` pre-fix); (4) `1.06M` un-inlined `_axpy_neg_f64_neon` calls + `3.17M` `mul`s in `_chol_solve_mat`; (5) non-inverted unconditional-branch loop in `_qselect_f64`. |
| **`c_ffast_math_check`** | **CLEAN** — `verify.sh` compiles both C baselines with explicit `-fno-fast-math` (strict IEEE-754 FP64; exact Class A parity `max |ΔIRF bands| = 6.22e-15`, `max |Δlog_ml| = 3.18e-12`). |
| **`verdict`** | **`CASE_B_FIXED_TIE`** — Prior `0.83×` LLVM win was an assembly-side handicap artifact (dominated by non-zeroing `eor.16b` RAW stalls, inner `mul`s, and double-branch loops). With both engines fairly matched on strict IEEE-754 8-wide NEON, `bvar_arm64` and `bvar_c_simd` tie at **`1.03×`** (`< 1.05×`). |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; once handicaps are removed from both sides, raw ARM64+NEON and fair LLVM NEON-C converge to parity (`~1.0×`).

## License

MIT — see [`LICENSE`](LICENSE).
