/*
 * bvar_c_simd.c — Matched explicit ARM64 NEON intrinsics (<arm_neon.h>) FP64 C baseline
 * for Conjugate NIW Bayesian VAR (GLP 2015).
 *
 * Uses explicit 128-bit float64x2_t NEON intrinsics (vfmaq_f64, vfmsq_f64, vmulq_f64,
 * vaddq_f64, vaddvq_f64, vdupq_n_f64) across X'X, X'Y, E = Y - X B, E'E, W = U_V Z_B,
 * IRF recursion, forecast recursion, and quantile mean reduction, with identical PRNG,
 * pre-allocated workspace, and aligned CNTVCT_EL0 timers.
 *
 * Compiled with: clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o dist/bvar_c_simd baselines/c/bvar_c_simd.c -lm
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN  0x4256415230303031ULL
#define MAGIC_OUT 0x425641524F555431ULL

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, 8);
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

typedef struct {
    uint64_t s[4];
    int has_spare;
    double spare;
} prng_t;

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_next(prng_t *p) {
    const uint64_t result = rotl64(p->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = p->s[1] << 17;
    p->s[2] ^= p->s[0];
    p->s[3] ^= p->s[1];
    p->s[1] ^= p->s[2];
    p->s[0] ^= p->s[3];
    p->s[2] ^= t;
    p->s[3] = rotl64(p->s[3], 45);
    return result;
}

static void prng_seed(prng_t *p, uint64_t seed) {
    uint64_t sm = seed;
    p->s[0] = splitmix64(&sm);
    p->s[1] = splitmix64(&sm);
    p->s[2] = splitmix64(&sm);
    p->s[3] = splitmix64(&sm);
    p->has_spare = 0;
    p->spare = 0.0;
}

static inline double prng_uniform(prng_t *p) {
    return (double)(xoshiro_next(p) >> 11) * (1.0 / 9007199254740992.0);
}

static double prng_normal(prng_t *p) {
    if (p->has_spare) {
        p->has_spare = 0;
        return p->spare;
    }
    for (;;) {
        double u1 = 2.0 * prng_uniform(p) - 1.0;
        double u2 = 2.0 * prng_uniform(p) - 1.0;
        double s = u1 * u1 + u2 * u2;
        if (s > 0.0 && s < 1.0) {
            double fac = sqrt(-2.0 * log(s) / s);
            p->spare = u2 * fac;
            p->has_spare = 1;
            return u1 * fac;
        }
    }
}

static double prng_chisq(prng_t *p, double dof) {
    double a = 0.5 * dof;
    double d = a - (1.0 / 3.0);
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double z = prng_normal(p);
        double t = 1.0 + c * z;
        if (t <= 0.0) continue;
        double v = t * t * t;
        double u = prng_uniform(p);
        if (u <= 0.0) continue;
        double z2 = z * z;
        if (u < 1.0 - 0.0331 * z2 * z2) {
            return 2.0 * d * v;
        }
        if (log(u) < 0.5 * z2 + d * (1.0 - v + log(v))) {
            return 2.0 * d * v;
        }
    }
}

/* Explicit 128-bit NEON FP64 dot product (4-wide unrolled + 2-wide + scalar tail) */
static inline double dot_neon(const double *a, const double *b, size_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    for (; i + 2 <= n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
    if (i < n) sum += a[i] * b[i];
    return sum;
}

/* Explicit 128-bit NEON FP64 dst[i] -= alpha * src[i] */
static inline void axpy_neg_neon(double *dst, const double *src, size_t n, double alpha) {
    float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float64x2_t d0 = vld1q_f64(dst + i);
        float64x2_t d1 = vld1q_f64(dst + i + 2);
        d0 = vfmsq_f64(d0, vld1q_f64(src + i), va);
        d1 = vfmsq_f64(d1, vld1q_f64(src + i + 2), va);
        vst1q_f64(dst + i, d0);
        vst1q_f64(dst + i + 2, d1);
    }
    for (; i + 2 <= n; i += 2) {
        float64x2_t d0 = vld1q_f64(dst + i);
        d0 = vfmsq_f64(d0, vld1q_f64(src + i), va);
        vst1q_f64(dst + i, d0);
    }
    if (i < n) dst[i] -= alpha * src[i];
}

/* Explicit 128-bit NEON FP64 dst[i] += alpha * src[i] */
static inline void axpy_pos_neon(double *dst, const double *src, size_t n, double alpha) {
    float64x2_t va = vdupq_n_f64(alpha);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float64x2_t d0 = vld1q_f64(dst + i);
        float64x2_t d1 = vld1q_f64(dst + i + 2);
        d0 = vfmaq_f64(d0, vld1q_f64(src + i), va);
        d1 = vfmaq_f64(d1, vld1q_f64(src + i + 2), va);
        vst1q_f64(dst + i, d0);
        vst1q_f64(dst + i + 2, d1);
    }
    for (; i + 2 <= n; i += 2) {
        float64x2_t d0 = vld1q_f64(dst + i);
        d0 = vfmaq_f64(d0, vld1q_f64(src + i), va);
        vst1q_f64(dst + i, d0);
    }
    if (i < n) dst[i] += alpha * src[i];
}

/* Lower-triangular Cholesky with NEON dot product on inner k-loop */
static int cholesky_lower_neon(const double *A, double *L, size_t n) {
    memset(L, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
        const double *Li = L + i * n;
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j] - dot_neon(Li, L + j * n, j);
            if (i == j) {
                if (!is_finite_f64(s) || s <= 0.0) return 1;
                L[i * n + i] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 0;
}

static void chol_solve_mat_neon(const double *L, const double *R, double *X, size_t n, size_t nrhs) {
    memcpy(X, R, n * nrhs * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
        double *Xi = X + i * nrhs;
        const double *Li = L + i * n;
        double inv_d = 1.0 / Li[i];
        float64x2_t vd = vdupq_n_f64(inv_d);
        size_t c = 0;
        for (; c + 8 <= nrhs; c += 8) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            float64x2_t a1 = vld1q_f64(Xi + c + 2);
            float64x2_t a2 = vld1q_f64(Xi + c + 4);
            float64x2_t a3 = vld1q_f64(Xi + c + 6);
            for (size_t k = 0; k < i; ++k) {
                float64x2_t vl = vdupq_n_f64(Li[k]);
                const double *xk = X + k * nrhs + c;
                a0 = vfmsq_f64(a0, vld1q_f64(xk), vl);
                a1 = vfmsq_f64(a1, vld1q_f64(xk + 2), vl);
                a2 = vfmsq_f64(a2, vld1q_f64(xk + 4), vl);
                a3 = vfmsq_f64(a3, vld1q_f64(xk + 6), vl);
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
            vst1q_f64(Xi + c + 2, vmulq_f64(a1, vd));
            vst1q_f64(Xi + c + 4, vmulq_f64(a2, vd));
            vst1q_f64(Xi + c + 6, vmulq_f64(a3, vd));
        }
        for (; c + 4 <= nrhs; c += 4) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            float64x2_t a1 = vld1q_f64(Xi + c + 2);
            for (size_t k = 0; k < i; ++k) {
                float64x2_t vl = vdupq_n_f64(Li[k]);
                const double *xk = X + k * nrhs + c;
                a0 = vfmsq_f64(a0, vld1q_f64(xk), vl);
                a1 = vfmsq_f64(a1, vld1q_f64(xk + 2), vl);
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
            vst1q_f64(Xi + c + 2, vmulq_f64(a1, vd));
        }
        for (; c + 2 <= nrhs; c += 2) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            for (size_t k = 0; k < i; ++k) {
                a0 = vfmsq_f64(a0, vld1q_f64(X + k * nrhs + c), vdupq_n_f64(Li[k]));
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
        }
        for (; c < nrhs; ++c) {
            double acc = Xi[c];
            for (size_t k = 0; k < i; ++k) acc -= Li[k] * X[k * nrhs + c];
            Xi[c] = acc * inv_d;
        }
    }
    for (size_t ii = n; ii-- > 0;) {
        double *Xi = X + ii * nrhs;
        double inv_d = 1.0 / L[ii * n + ii];
        float64x2_t vd = vdupq_n_f64(inv_d);
        size_t c = 0;
        for (; c + 8 <= nrhs; c += 8) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            float64x2_t a1 = vld1q_f64(Xi + c + 2);
            float64x2_t a2 = vld1q_f64(Xi + c + 4);
            float64x2_t a3 = vld1q_f64(Xi + c + 6);
            for (size_t k = ii + 1; k < n; ++k) {
                float64x2_t vl = vdupq_n_f64(L[k * n + ii]);
                const double *xk = X + k * nrhs + c;
                a0 = vfmsq_f64(a0, vld1q_f64(xk), vl);
                a1 = vfmsq_f64(a1, vld1q_f64(xk + 2), vl);
                a2 = vfmsq_f64(a2, vld1q_f64(xk + 4), vl);
                a3 = vfmsq_f64(a3, vld1q_f64(xk + 6), vl);
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
            vst1q_f64(Xi + c + 2, vmulq_f64(a1, vd));
            vst1q_f64(Xi + c + 4, vmulq_f64(a2, vd));
            vst1q_f64(Xi + c + 6, vmulq_f64(a3, vd));
        }
        for (; c + 4 <= nrhs; c += 4) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            float64x2_t a1 = vld1q_f64(Xi + c + 2);
            for (size_t k = ii + 1; k < n; ++k) {
                float64x2_t vl = vdupq_n_f64(L[k * n + ii]);
                const double *xk = X + k * nrhs + c;
                a0 = vfmsq_f64(a0, vld1q_f64(xk), vl);
                a1 = vfmsq_f64(a1, vld1q_f64(xk + 2), vl);
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
            vst1q_f64(Xi + c + 2, vmulq_f64(a1, vd));
        }
        for (; c + 2 <= nrhs; c += 2) {
            float64x2_t a0 = vld1q_f64(Xi + c);
            for (size_t k = ii + 1; k < n; ++k) {
                a0 = vfmsq_f64(a0, vld1q_f64(X + k * nrhs + c), vdupq_n_f64(L[k * n + ii]));
            }
            vst1q_f64(Xi + c, vmulq_f64(a0, vd));
        }
        for (; c < nrhs; ++c) {
            double acc = Xi[c];
            for (size_t k = ii + 1; k < n; ++k) acc -= L[k * n + ii] * X[k * nrhs + c];
            Xi[c] = acc * inv_d;
        }
    }
}

static void invert_lower(const double *L, double *Linv, size_t n) {
    memset(Linv, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
        double inv_d = 1.0 / L[i * n + i];
        Linv[i * n + i] = inv_d;
        for (size_t j = 0; j < i; ++j) {
            double s = 0.0;
            for (size_t k = j; k < i; ++k) {
                s += L[i * n + k] * Linv[k * n + j];
            }
            Linv[i * n + j] = -s * inv_d;
        }
    }
}

static double qselect_f64(double *a, size_t lo, size_t hi, size_t k) {
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        double x = a[lo], y = a[mid], z = a[hi];
        double pivot;
        if ((x <= y && y <= z) || (z <= y && y <= x)) pivot = y;
        else if ((y <= x && x <= z) || (z <= x && x <= y)) pivot = x;
        else pivot = z;

        size_t lt = lo, i = lo, gt = hi;
        while (i <= gt) {
            double v = a[i];
            if (v < pivot) {
                a[i] = a[lt];
                a[lt] = v;
                ++lt;
                ++i;
            } else if (v > pivot) {
                a[i] = a[gt];
                a[gt] = v;
                if (gt == 0) break;
                --gt;
            } else {
                ++i;
            }
        }
        if (k < lt) {
            if (lt == 0) break;
            hi = lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return pivot;
        }
    }
    return a[k];
}

static double linear_quantile_bound(double *a, size_t n, size_t lo_bound, size_t hi_bound, double q, size_t *out_idx) {
    double pos = q * (double)(n - 1);
    size_t idx = (size_t)floor(pos);
    double frac = pos - (double)idx;
    double v0 = qselect_f64(a, lo_bound, hi_bound, idx);
    *out_idx = idx;
    if (frac == 0.0 || idx + 1 >= n) return v0;
    double v1 = a[idx + 1];
    for (size_t j = idx + 2; j <= hi_bound; ++j) {
        if (a[j] < v1) v1 = a[j];
    }
    return v0 + frac * (v1 - v0);
}

static void *xcalloc(size_t n, size_t sz, int *oom) {
    void *p = calloc(n, sz);
    if (!p) *oom = 1;
    return p;
}

static int summarize_series_neon(double *arr, size_t n, double *out6) {
    for (size_t j = 0; j < n; ++j) {
        if (!is_finite_f64(arr[j])) return 1;
    }
    float64x2_t vsum0 = vdupq_n_f64(0.0);
    float64x2_t vsum1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vsum0 = vaddq_f64(vsum0, vld1q_f64(arr + i));
        vsum1 = vaddq_f64(vsum1, vld1q_f64(arr + i + 2));
    }
    for (; i + 2 <= n; i += 2) vsum0 = vaddq_f64(vsum0, vld1q_f64(arr + i));
    double sum = vaddvq_f64(vaddq_f64(vsum0, vsum1));
    if (i < n) sum += arr[i];
    out6[5] = sum / (double)n;
    if (!is_finite_f64(out6[5])) return 1;
    size_t i50 = 0, i16 = 0, i05 = 0, i84 = 0, i95 = 0;
    out6[2] = linear_quantile_bound(arr, n, 0, n - 1, 0.50, &i50);
    out6[1] = linear_quantile_bound(arr, n, 0, i50, 0.16, &i16);
    out6[0] = linear_quantile_bound(arr, n, 0, i16, 0.05, &i05);
    out6[3] = linear_quantile_bound(arr, n, i50, n - 1, 0.84, &i84);
    out6[4] = linear_quantile_bound(arr, n, i84, n - 1, 0.95, &i95);
    for (size_t k = 0; k < 6; ++k) {
        if (!is_finite_f64(out6[k])) return 1;
    }
    return 0;
}

typedef struct {
    size_t T, K, p, M, T_eff, T_pad, n_grid, n_draws, H_irf, H_fcst, d0;
    double vc_intercept;
    const double *Y_raw;
    const double *prior_delta;
    const double *grid;
    double *ybar0, *psi, *X_col, *Y_col, *E_col;
    double *P_data, *Q_data, *P_soc1, *Q_soc1, *P_sur1, *Q_sur1;
    double *omega_inv, *V_mat, *L_mat, *R_mat, *B_tmp, *Psi_tmp, *L_Psi;
    double *L_inv, *U_V, *B_post, *S_post, *L_S_post, *Sigma_mean, *Omega_post, *log_ml;
    double *A_iw, *X_iw, *Sig_r, *P_r, *Z_B, *W_B, *B_r, *theta_r, *y_hist, *eps_r;
    double *irf_draws, *fcst_draws, *irf_bands, *fcst_bands;
    double *ar_G, *ar_L, *ar_rhs, *ar_beta, *ar_e;
} bvar_ws_t;

static int eval_grid_point(
    bvar_ws_t *w,
    double lam,
    double alpha,
    double mu,
    double delta_sur,
    int save_posterior,
    double *out_logml,
    double *out_dpost
) {
    const size_t K = w->K;
    const size_t p = w->p;
    const size_t M = w->M;
    const size_t T_eff = w->T_eff;
    const size_t T_pad = w->T_pad;
    const double pi = 3.141592653589793238462643383279502884;

    double inv_lam2 = 1.0 / (lam * lam);
    for (size_t lag = 1; lag <= p; ++lag) {
        double lag_pow = (lag == 1) ? 1.0 : exp(alpha * log((double)lag));
        double scale = lag_pow * inv_lam2;
        for (size_t j = 0; j < K; ++j) {
            w->omega_inv[(lag - 1) * K + j] = scale * w->psi[j];
        }
    }
    w->omega_inv[K * p] = 1.0 / w->vc_intercept;

    double w_soc = (mu > 0.0) ? (1.0 / (mu * mu)) : 0.0;
    double w_sur = (delta_sur > 0.0) ? (1.0 / (delta_sur * delta_sur)) : 0.0;
    size_t T_d = (mu > 0.0 ? K : 0) + (delta_sur > 0.0 ? 1 : 0);
    double d_pr = (double)(w->d0 + T_d);
    double d_post = d_pr + (double)T_eff;

    /* NEON linear combinations for V_pr^{-1} and R_pr */
    float64x2_t vsoc = vdupq_n_f64(w_soc);
    float64x2_t vsur = vdupq_n_f64(w_sur);
    size_t mm = M * M;
    size_t idx = 0;
    for (; idx + 2 <= mm; idx += 2) {
        float64x2_t v = vmulq_f64(vsoc, vld1q_f64(w->P_soc1 + idx));
        v = vfmaq_f64(v, vsur, vld1q_f64(w->P_sur1 + idx));
        vst1q_f64(w->V_mat + idx, v);
    }
    if (idx < mm) w->V_mat[idx] = w_soc * w->P_soc1[idx] + w_sur * w->P_sur1[idx];
    for (size_t m = 0; m < M; ++m) w->V_mat[m * M + m] += w->omega_inv[m];

    size_t mk = M * K;
    idx = 0;
    for (; idx + 2 <= mk; idx += 2) {
        float64x2_t v = vmulq_f64(vsoc, vld1q_f64(w->Q_soc1 + idx));
        v = vfmaq_f64(v, vsur, vld1q_f64(w->Q_sur1 + idx));
        vst1q_f64(w->R_mat + idx, v);
    }
    if (idx < mk) w->R_mat[idx] = w_soc * w->Q_soc1[idx] + w_sur * w->Q_sur1[idx];
    for (size_t j = 0; j < K; ++j) w->R_mat[j * K + j] += w->omega_inv[j] * w->prior_delta[j];

    if (cholesky_lower_neon(w->V_mat, w->L_mat, M) != 0) return 1;
    double logdet_Vpr_half = 0.0;
    for (size_t m = 0; m < M; ++m) logdet_Vpr_half += log(w->L_mat[m * M + m]);
    chol_solve_mat_neon(w->L_mat, w->R_mat, w->B_tmp, M, K);

    memset(w->Psi_tmp, 0, K * K * sizeof(double));
    for (size_t i = 0; i < K; ++i) w->Psi_tmp[i * K + i] = w->psi[i];

    for (size_t m = 0; m < M; ++m) {
        double oi = w->omega_inv[m];
        for (size_t a = 0; a < K; ++a) {
            double da = w->B_tmp[m * K + a] - ((m == a) ? w->prior_delta[a] : 0.0);
            double oida = oi * da;
            for (size_t b = 0; b <= a; ++b) {
                double db = w->B_tmp[m * K + b] - ((m == b) ? w->prior_delta[b] : 0.0);
                w->Psi_tmp[a * K + b] += oida * db;
            }
        }
    }
    if (mu > 0.0) {
        for (size_t i = 0; i < K; ++i) {
            double y0 = w->prior_delta[i] * w->ybar0[i];
            for (size_t a = 0; a < K; ++a) {
                double s_a = 0.0;
                for (size_t lag = 0; lag < p; ++lag) s_a += w->B_tmp[(lag * K + i) * K + a];
                double ea = ((i == a ? 1.0 : 0.0) - s_a) * y0;
                for (size_t b = 0; b <= a; ++b) {
                    double s_b = 0.0;
                    for (size_t lag = 0; lag < p; ++lag) s_b += w->B_tmp[(lag * K + i) * K + b];
                    double eb = ((i == b ? 1.0 : 0.0) - s_b) * y0;
                    w->Psi_tmp[a * K + b] += w_soc * ea * eb;
                }
            }
        }
    }
    if (delta_sur > 0.0) {
        double e_sur[32];
        for (size_t a = 0; a < K; ++a) {
            double pred = w->B_tmp[(K * p) * K + a];
            for (size_t lag = 0; lag < p; ++lag) {
                for (size_t j = 0; j < K; ++j) {
                    pred += w->ybar0[j] * w->B_tmp[(lag * K + j) * K + a];
                }
            }
            e_sur[a] = w->ybar0[a] - pred;
        }
        for (size_t a = 0; a < K; ++a) {
            for (size_t b = 0; b <= a; ++b) w->Psi_tmp[a * K + b] += w_sur * e_sur[a] * e_sur[b];
        }
    }
    for (size_t a = 0; a < K; ++a) {
        for (size_t b = a + 1; b < K; ++b) w->Psi_tmp[a * K + b] = w->Psi_tmp[b * K + a];
    }
    if (cholesky_lower_neon(w->Psi_tmp, w->L_Psi, K) != 0) return 1;
    double logdet_Ppr_half = 0.0;
    for (size_t i = 0; i < K; ++i) logdet_Ppr_half += log(w->L_Psi[i * K + i]);

    /* Full posterior V_post^{-1} = V_pr^{-1} + P_data, R_post = R_pr + Q_data */
    idx = 0;
    for (; idx + 2 <= mm; idx += 2) {
        vst1q_f64(w->V_mat + idx, vaddq_f64(vld1q_f64(w->V_mat + idx), vld1q_f64(w->P_data + idx)));
    }
    if (idx < mm) w->V_mat[idx] += w->P_data[idx];

    idx = 0;
    for (; idx + 2 <= mk; idx += 2) {
        vst1q_f64(w->R_mat + idx, vaddq_f64(vld1q_f64(w->R_mat + idx), vld1q_f64(w->Q_data + idx)));
    }
    if (idx < mk) w->R_mat[idx] += w->Q_data[idx];

    if (cholesky_lower_neon(w->V_mat, w->L_mat, M) != 0) return 1;
    double logdet_Vpost_half = 0.0;
    for (size_t m = 0; m < M; ++m) logdet_Vpost_half += log(w->L_mat[m * M + m]);
    chol_solve_mat_neon(w->L_mat, w->R_mat, w->B_tmp, M, K);

    /* NEON data residuals E = Y - X B_post & E'E */
    for (size_t j = 0; j < K; ++j) {
        double *ej = w->E_col + j * T_pad;
        memcpy(ej, w->Y_col + j * T_pad, T_pad * sizeof(double));
        for (size_t m = 0; m < M; ++m) {
            axpy_neg_neon(ej, w->X_col + m * T_pad, T_pad, w->B_tmp[m * K + j]);
        }
    }
    memset(w->Psi_tmp, 0, K * K * sizeof(double));
    for (size_t a = 0; a < K; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            w->Psi_tmp[a * K + b] = dot_neon(w->E_col + a * T_pad, w->E_col + b * T_pad, T_pad);
        }
        w->Psi_tmp[a * K + a] += w->psi[a];
    }
    for (size_t m = 0; m < M; ++m) {
        double oi = w->omega_inv[m];
        for (size_t a = 0; a < K; ++a) {
            double da = w->B_tmp[m * K + a] - ((m == a) ? w->prior_delta[a] : 0.0);
            double oida = oi * da;
            for (size_t b = 0; b <= a; ++b) {
                double db = w->B_tmp[m * K + b] - ((m == b) ? w->prior_delta[b] : 0.0);
                w->Psi_tmp[a * K + b] += oida * db;
            }
        }
    }
    if (mu > 0.0) {
        for (size_t i = 0; i < K; ++i) {
            double y0 = w->prior_delta[i] * w->ybar0[i];
            for (size_t a = 0; a < K; ++a) {
                double s_a = 0.0;
                for (size_t lag = 0; lag < p; ++lag) s_a += w->B_tmp[(lag * K + i) * K + a];
                double ea = ((i == a ? 1.0 : 0.0) - s_a) * y0;
                for (size_t b = 0; b <= a; ++b) {
                    double s_b = 0.0;
                    for (size_t lag = 0; lag < p; ++lag) s_b += w->B_tmp[(lag * K + i) * K + b];
                    double eb = ((i == b ? 1.0 : 0.0) - s_b) * y0;
                    w->Psi_tmp[a * K + b] += w_soc * ea * eb;
                }
            }
        }
    }
    if (delta_sur > 0.0) {
        double e_sur[32];
        for (size_t a = 0; a < K; ++a) {
            double pred = w->B_tmp[(K * p) * K + a];
            for (size_t lag = 0; lag < p; ++lag) {
                for (size_t j = 0; j < K; ++j) {
                    pred += w->ybar0[j] * w->B_tmp[(lag * K + j) * K + a];
                }
            }
            e_sur[a] = w->ybar0[a] - pred;
        }
        for (size_t a = 0; a < K; ++a) {
            for (size_t b = 0; b <= a; ++b) w->Psi_tmp[a * K + b] += w_sur * e_sur[a] * e_sur[b];
        }
    }
    for (size_t a = 0; a < K; ++a) {
        for (size_t b = a + 1; b < K; ++b) w->Psi_tmp[a * K + b] = w->Psi_tmp[b * K + a];
    }
    if (cholesky_lower_neon(w->Psi_tmp, w->L_Psi, K) != 0) return 1;
    double logdet_Ppost_half = 0.0;
    for (size_t i = 0; i < K; ++i) logdet_Ppost_half += log(w->L_Psi[i * K + i]);

    double lgamma_diff = 0.0;
    for (size_t j = 0; j < K; ++j) {
        lgamma_diff += lgamma(0.5 * (d_post - (double)j)) - lgamma(0.5 * (d_pr - (double)j));
    }
    double lml = -0.5 * (double)(T_eff * K) * log(pi)
                 + lgamma_diff
                 - (double)K * (logdet_Vpost_half - logdet_Vpr_half)
                 + d_pr * logdet_Ppr_half
                 - d_post * logdet_Ppost_half;
    if (!is_finite_f64(lml)) return 1;
    *out_logml = lml;
    *out_dpost = d_post;

    if (save_posterior) {
        memcpy(w->B_post, w->B_tmp, M * K * sizeof(double));
        memcpy(w->S_post, w->Psi_tmp, K * K * sizeof(double));
        memcpy(w->L_S_post, w->L_Psi, K * K * sizeof(double));
        double denom = d_post - (double)K - 1.0;
        for (size_t i = 0; i < K * K; ++i) w->Sigma_mean[i] = w->S_post[i] / denom;
        invert_lower(w->L_mat, w->L_inv, M);
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < M; ++j) w->U_V[i * M + j] = w->L_inv[j * M + i];
        }
        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                size_t kstart = (i > j) ? i : j;
                double s = dot_neon(w->U_V + i * M + kstart, w->U_V + j * M + kstart, M - kstart);
                w->Omega_post[i * M + j] = s;
                w->Omega_post[j * M + i] = s;
            }
        }
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n <= 0) return -1;
        p += (size_t)n;
        rem -= (size_t)n;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <bvar_input.bin> <bvar_output.bin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 128) { close(fd); return 2; }
    size_t fsize = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 3;

    const uint64_t *hdr = (const uint64_t *)mapped;
    uint64_t magic = hdr[0], T = hdr[1], K = hdr[2], p = hdr[3], n_grid = hdr[4];
    uint64_t n_draws = hdr[5], H_irf = hdr[6], H_fcst = hdr[7], seed = hdr[8];
    double vc_intercept;
    memcpy(&vc_intercept, &hdr[9], 8);
    uint64_t d0_extra = hdr[10];

    if (magic != MAGIC_IN || K < 1 || K > 32 || p < 1 || p > 16 || T <= 2 * p + 1 || T > 100000 ||
        n_grid < 1 || n_grid > 10000 || n_draws < 1 || n_draws > 100000 ||
        H_irf > 200 || H_fcst < 1 || H_fcst > 100 || d0_extra < 2 || d0_extra > 1000 ||
        !is_finite_f64(vc_intercept) || vc_intercept <= 0.0) {
        munmap(mapped, fsize); return 10;
    }
    size_t expected = 128ULL + (T * K + K + n_grid * 4ULL) * 8ULL;
    if (fsize != expected) { munmap(mapped, fsize); return 10; }

    const double *Y_raw = (const double *)((const uint8_t *)mapped + 128);
    const double *prior_delta = Y_raw + T * K;
    const double *grid = prior_delta + K;

    for (size_t i = 0; i < T * K; ++i) {
        if (!is_finite_f64(Y_raw[i])) { munmap(mapped, fsize); return 11; }
    }
    for (size_t i = 0; i < K; ++i) {
        if (!is_finite_f64(prior_delta[i])) { munmap(mapped, fsize); return 11; }
    }
    for (size_t g = 0; g < n_grid; ++g) {
        double lam = grid[g * 4 + 0], alp = grid[g * 4 + 1], mu = grid[g * 4 + 2], dsur = grid[g * 4 + 3];
        if (!is_finite_f64(lam) || !is_finite_f64(alp) || !is_finite_f64(mu) || !is_finite_f64(dsur) ||
            lam <= 0.0 || alp < 0.0 || mu < 0.0 || dsur < 0.0) {
            munmap(mapped, fsize); return 11;
        }
    }

    size_t M = (size_t)(K * p + 1);
    size_t T_eff = (size_t)(T - p);
    size_t T_pad = (T_eff + 3ULL) & ~3ULL;
    size_t n_irf_series = (size_t)(H_irf + 1) * (size_t)K * (size_t)K;
    size_t n_fcst_series = (size_t)H_fcst * (size_t)K;

    bvar_ws_t w;
    memset(&w, 0, sizeof(w));
    w.T = (size_t)T; w.K = (size_t)K; w.p = (size_t)p; w.M = M; w.T_eff = T_eff; w.T_pad = T_pad;
    w.n_grid = (size_t)n_grid; w.n_draws = (size_t)n_draws; w.H_irf = (size_t)H_irf; w.H_fcst = (size_t)H_fcst;
    w.d0 = (size_t)(K + d0_extra); w.vc_intercept = vc_intercept;
    w.Y_raw = Y_raw; w.prior_delta = prior_delta; w.grid = grid;

    size_t out_doubles = (size_t)K + (size_t)n_grid + M * (size_t)K + (size_t)(K * K) * 2
                         + M * M + n_irf_series * 6 + n_fcst_series * 6;
    size_t out_bytes = 128 + out_doubles * 8;
    int oom = 0;
    uint8_t *out_buf = (uint8_t *)xcalloc(1, out_bytes, &oom);

    w.ybar0 = (double *)xcalloc(K, 8, &oom);
    w.X_col = (double *)xcalloc(M * T_pad, 8, &oom);
    w.Y_col = (double *)xcalloc(K * T_pad, 8, &oom);
    w.E_col = (double *)xcalloc(K * T_pad, 8, &oom);
    w.P_data = (double *)xcalloc(M * M, 8, &oom);
    w.Q_data = (double *)xcalloc(M * K, 8, &oom);
    w.P_soc1 = (double *)xcalloc(M * M, 8, &oom);
    w.Q_soc1 = (double *)xcalloc(M * K, 8, &oom);
    w.P_sur1 = (double *)xcalloc(M * M, 8, &oom);
    w.Q_sur1 = (double *)xcalloc(M * K, 8, &oom);
    w.omega_inv = (double *)xcalloc(M, 8, &oom);
    w.V_mat = (double *)xcalloc(M * M, 8, &oom);
    w.L_mat = (double *)xcalloc(M * M, 8, &oom);
    w.R_mat = (double *)xcalloc(M * K, 8, &oom);
    w.B_tmp = (double *)xcalloc(M * K, 8, &oom);
    w.Psi_tmp = (double *)xcalloc(K * K, 8, &oom);
    w.L_Psi = (double *)xcalloc(K * K, 8, &oom);
    w.L_inv = (double *)xcalloc(M * M, 8, &oom);
    w.U_V = (double *)xcalloc(M * M, 8, &oom);
    w.L_S_post = (double *)xcalloc(K * K, 8, &oom);
    w.A_iw = (double *)xcalloc(K * K, 8, &oom);
    w.X_iw = (double *)xcalloc(K * K, 8, &oom);
    w.Sig_r = (double *)xcalloc(K * K, 8, &oom);
    w.P_r = (double *)xcalloc(K * K, 8, &oom);
    w.Z_B = (double *)xcalloc(M * K, 8, &oom);
    w.W_B = (double *)xcalloc(M * K, 8, &oom);
    w.B_r = (double *)xcalloc(M * K, 8, &oom);
    w.theta_r = (double *)xcalloc((H_irf + 1) * K * K, 8, &oom);
    w.y_hist = (double *)xcalloc((p + H_fcst) * K, 8, &oom);
    w.eps_r = (double *)xcalloc(K, 8, &oom);
    w.irf_draws = (double *)xcalloc(n_irf_series * n_draws, 8, &oom);
    w.fcst_draws = (double *)xcalloc(n_fcst_series * n_draws, 8, &oom);
    w.ar_G = (double *)xcalloc((p + 1) * (p + 1), 8, &oom);
    w.ar_L = (double *)xcalloc((p + 1) * (p + 1), 8, &oom);
    w.ar_rhs = (double *)xcalloc(p + 1, 8, &oom);
    w.ar_beta = (double *)xcalloc(p + 1, 8, &oom);
    w.ar_e = (double *)xcalloc(T_pad, 8, &oom);

    if (oom) {
        munmap(mapped, fsize);
        return 6;
    }

    double *out_ptr = (double *)(out_buf + 128);
    w.psi = out_ptr; out_ptr += K;
    w.log_ml = out_ptr; out_ptr += n_grid;
    w.B_post = out_ptr; out_ptr += M * K;
    w.S_post = out_ptr; out_ptr += K * K;
    w.Sigma_mean = out_ptr; out_ptr += K * K;
    w.Omega_post = out_ptr; out_ptr += M * M;
    w.irf_bands = out_ptr; out_ptr += n_irf_series * 6;
    w.fcst_bands = out_ptr; out_ptr += n_fcst_series * 6;

    /* ---------------- Timed Compute Region ---------------- */
    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    for (size_t j = 0; j < K; ++j) {
        double s = 0.0;
        for (size_t t = 0; t < p; ++t) s += Y_raw[t * K + j];
        w.ybar0[j] = s / (double)p;
    }
    for (size_t j = 0; j < K; ++j) {
        double *yj = w.Y_col + j * T_pad;
        for (size_t t = 0; t < T_eff; ++t) yj[t] = Y_raw[(t + p) * K + j];
    }
    for (size_t lag = 1; lag <= p; ++lag) {
        for (size_t j = 0; j < K; ++j) {
            double *xm = w.X_col + ((lag - 1) * K + j) * T_pad;
            for (size_t t = 0; t < T_eff; ++t) xm[t] = Y_raw[(t + p - lag) * K + j];
        }
    }
    {
        double *xc = w.X_col + (K * p) * T_pad;
        for (size_t t = 0; t < T_eff; ++t) xc[t] = 1.0;
    }

    size_t mp = (size_t)(p + 1);
    for (size_t i = 0; i < K; ++i) {
        size_t cols[17];
        for (size_t lag = 0; lag < p; ++lag) cols[lag] = lag * K + i;
        cols[p] = K * p;
        const double *yi = w.Y_col + i * T_pad;
        for (size_t a = 0; a < mp; ++a) {
            w.ar_rhs[a] = dot_neon(w.X_col + cols[a] * T_pad, yi, T_pad);
            for (size_t b = 0; b <= a; ++b) {
                double d = dot_neon(w.X_col + cols[a] * T_pad, w.X_col + cols[b] * T_pad, T_pad);
                w.ar_G[a * mp + b] = d;
                w.ar_G[b * mp + a] = d;
            }
        }
        if (cholesky_lower_neon(w.ar_G, w.ar_L, mp) != 0) return 12;
        chol_solve_mat_neon(w.ar_L, w.ar_rhs, w.ar_beta, mp, 1);
        memcpy(w.ar_e, yi, T_pad * sizeof(double));
        for (size_t a = 0; a < mp; ++a) {
            axpy_neg_neon(w.ar_e, w.X_col + cols[a] * T_pad, T_pad, w.ar_beta[a]);
        }
        double sse = dot_neon(w.ar_e, w.ar_e, T_pad);
        double ps = sse / (double)(T_eff - mp);
        if (!is_finite_f64(ps) || ps <= 0.0) return 12;
        w.psi[i] = ps;
    }

    for (size_t a = 0; a < M; ++a) {
        const double *xa = w.X_col + a * T_pad;
        for (size_t b = 0; b <= a; ++b) {
            double d = dot_neon(xa, w.X_col + b * T_pad, T_pad);
            w.P_data[a * M + b] = d;
            w.P_data[b * M + a] = d;
        }
        for (size_t j = 0; j < K; ++j) {
            w.Q_data[a * K + j] = dot_neon(xa, w.Y_col + j * T_pad, T_pad);
        }
    }

    for (size_t l1 = 0; l1 < p; ++l1) {
        for (size_t l2 = 0; l2 < p; ++l2) {
            for (size_t i = 0; i < K; ++i) {
                double s_i = w.prior_delta[i] * w.ybar0[i];
                w.P_soc1[(l1 * K + i) * M + (l2 * K + i)] = s_i * s_i;
            }
        }
        for (size_t i = 0; i < K; ++i) {
            double s_i = w.prior_delta[i] * w.ybar0[i];
            w.Q_soc1[(l1 * K + i) * K + i] = s_i * s_i;
        }
    }
    {
        double vsur[513];
        for (size_t lag = 0; lag < p; ++lag) {
            for (size_t j = 0; j < K; ++j) vsur[lag * K + j] = w.ybar0[j];
        }
        vsur[K * p] = 1.0;
        for (size_t a = 0; a < M; ++a) {
            for (size_t b = 0; b < M; ++b) w.P_sur1[a * M + b] = vsur[a] * vsur[b];
            for (size_t j = 0; j < K; ++j) w.Q_sur1[a * K + j] = vsur[a] * w.ybar0[j];
        }
    }

    size_t best_idx = 0;
    double best_log_ml = -INFINITY;
    double d_post_best = 0.0;
    for (size_t g = 0; g < n_grid; ++g) {
        double lml = 0.0, dp = 0.0;
        if (eval_grid_point(&w, grid[g * 4 + 0], grid[g * 4 + 1], grid[g * 4 + 2], grid[g * 4 + 3], 0, &lml, &dp) != 0) {
            return 12;
        }
        w.log_ml[g] = lml;
        if (g == 0 || lml > best_log_ml) {
            best_log_ml = lml;
            best_idx = g;
        }
    }
    if (eval_grid_point(&w, grid[best_idx * 4 + 0], grid[best_idx * 4 + 1], grid[best_idx * 4 + 2], grid[best_idx * 4 + 3], 1, &best_log_ml, &d_post_best) != 0) {
        return 12;
    }
    uint64_t t_grid = read_cntvct();

    prng_t rng;
    prng_seed(&rng, seed);

    for (size_t r = 0; r < n_draws; ++r) {
        memset(w.A_iw, 0, K * K * sizeof(double));
        for (size_t i = 0; i < K; ++i) {
            w.A_iw[i * K + i] = sqrt(prng_chisq(&rng, d_post_best - (double)i));
            for (size_t j = 0; j < i; ++j) w.A_iw[i * K + j] = prng_normal(&rng);
        }
        for (size_t i = 0; i < K; ++i) {
            double *Xi = w.X_iw + i * K;
            for (size_t c = 0; c < K; ++c) Xi[c] = (c >= i) ? w.L_S_post[c * K + i] : 0.0;
            for (size_t k = 0; k < i; ++k) axpy_neg_neon(Xi, w.X_iw + k * K, K, w.A_iw[i * K + k]);
            double inv_d = 1.0 / w.A_iw[i * K + i];
            float64x2_t vd = vdupq_n_f64(inv_d);
            size_t c = 0;
            for (; c + 2 <= K; c += 2) vst1q_f64(Xi + c, vmulq_f64(vld1q_f64(Xi + c), vd));
            if (c < K) Xi[c] *= inv_d;
        }
        for (size_t a = 0; a < K; ++a) {
            for (size_t b = 0; b <= a; ++b) {
                double s = 0.0;
                for (size_t k = 0; k < K; ++k) s += w.X_iw[k * K + a] * w.X_iw[k * K + b];
                w.Sig_r[a * K + b] = s;
                w.Sig_r[b * K + a] = s;
            }
        }
        if (cholesky_lower_neon(w.Sig_r, w.P_r, K) != 0) return 12;

        for (size_t i = 0; i < M * K; ++i) w.Z_B[i] = prng_normal(&rng);
        for (size_t m = 0; m < M; ++m) {
            double *wm = w.W_B + m * K;
            size_t c = 0;
            for (; c + 8 <= K; c += 8) {
                float64x2_t a0 = vdupq_n_f64(0.0);
                float64x2_t a1 = vdupq_n_f64(0.0);
                float64x2_t a2 = vdupq_n_f64(0.0);
                float64x2_t a3 = vdupq_n_f64(0.0);
                for (size_t q = m; q < M; ++q) {
                    float64x2_t vu = vdupq_n_f64(w.U_V[m * M + q]);
                    const double *zq = w.Z_B + q * K + c;
                    a0 = vfmaq_f64(a0, vld1q_f64(zq), vu);
                    a1 = vfmaq_f64(a1, vld1q_f64(zq + 2), vu);
                    a2 = vfmaq_f64(a2, vld1q_f64(zq + 4), vu);
                    a3 = vfmaq_f64(a3, vld1q_f64(zq + 6), vu);
                }
                vst1q_f64(wm + c, a0);
                vst1q_f64(wm + c + 2, a1);
                vst1q_f64(wm + c + 4, a2);
                vst1q_f64(wm + c + 6, a3);
            }
            for (; c + 4 <= K; c += 4) {
                float64x2_t a0 = vdupq_n_f64(0.0);
                float64x2_t a1 = vdupq_n_f64(0.0);
                for (size_t q = m; q < M; ++q) {
                    float64x2_t vu = vdupq_n_f64(w.U_V[m * M + q]);
                    const double *zq = w.Z_B + q * K + c;
                    a0 = vfmaq_f64(a0, vld1q_f64(zq), vu);
                    a1 = vfmaq_f64(a1, vld1q_f64(zq + 2), vu);
                }
                vst1q_f64(wm + c, a0);
                vst1q_f64(wm + c + 2, a1);
            }
            for (; c + 2 <= K; c += 2) {
                float64x2_t a0 = vdupq_n_f64(0.0);
                for (size_t q = m; q < M; ++q) {
                    a0 = vfmaq_f64(a0, vld1q_f64(w.Z_B + q * K + c), vdupq_n_f64(w.U_V[m * M + q]));
                }
                vst1q_f64(wm + c, a0);
            }
            for (; c < K; ++c) {
                double acc = 0.0;
                for (size_t q = m; q < M; ++q) acc += w.U_V[m * M + q] * w.Z_B[q * K + c];
                wm[c] = acc;
            }
        }
        for (size_t m = 0; m < M; ++m) {
            const double *wm = w.W_B + m * K;
            for (size_t c = 0; c < K; ++c) {
                w.B_r[m * K + c] = w.B_post[m * K + c] + dot_neon(wm, w.P_r + c * K, c + 1);
            }
        }

        memcpy(w.theta_r, w.P_r, K * K * sizeof(double));
        for (size_t h = 1; h <= H_irf; ++h) {
            double *th = w.theta_r + h * K * K;
            size_t lmax = (h < p) ? h : p;
            for (size_t i = 0; i < K; ++i) {
                double *row_i = th + i * K;
                size_t j = 0;
                for (; j + 8 <= K; j += 8) {
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    float64x2_t a1 = vdupq_n_f64(0.0);
                    float64x2_t a2 = vdupq_n_f64(0.0);
                    float64x2_t a3 = vdupq_n_f64(0.0);
                    for (size_t lag = 1; lag <= lmax; ++lag) {
                        const double *th_prev = w.theta_r + (h - lag) * K * K;
                        const double *b_lag = w.B_r + ((lag - 1) * K) * K + i;
                        for (size_t m = 0; m < K; ++m) {
                            float64x2_t va = vdupq_n_f64(b_lag[m * K]);
                            const double *pm = th_prev + m * K + j;
                            a0 = vfmaq_f64(a0, vld1q_f64(pm), va);
                            a1 = vfmaq_f64(a1, vld1q_f64(pm + 2), va);
                            a2 = vfmaq_f64(a2, vld1q_f64(pm + 4), va);
                            a3 = vfmaq_f64(a3, vld1q_f64(pm + 6), va);
                        }
                    }
                    vst1q_f64(row_i + j, a0);
                    vst1q_f64(row_i + j + 2, a1);
                    vst1q_f64(row_i + j + 4, a2);
                    vst1q_f64(row_i + j + 6, a3);
                }
                for (; j + 4 <= K; j += 4) {
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    float64x2_t a1 = vdupq_n_f64(0.0);
                    for (size_t lag = 1; lag <= lmax; ++lag) {
                        const double *th_prev = w.theta_r + (h - lag) * K * K;
                        const double *b_lag = w.B_r + ((lag - 1) * K) * K + i;
                        for (size_t m = 0; m < K; ++m) {
                            float64x2_t va = vdupq_n_f64(b_lag[m * K]);
                            const double *pm = th_prev + m * K + j;
                            a0 = vfmaq_f64(a0, vld1q_f64(pm), va);
                            a1 = vfmaq_f64(a1, vld1q_f64(pm + 2), va);
                        }
                    }
                    vst1q_f64(row_i + j, a0);
                    vst1q_f64(row_i + j + 2, a1);
                }
                for (; j + 2 <= K; j += 2) {
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    for (size_t lag = 1; lag <= lmax; ++lag) {
                        const double *th_prev = w.theta_r + (h - lag) * K * K;
                        const double *b_lag = w.B_r + ((lag - 1) * K) * K + i;
                        for (size_t m = 0; m < K; ++m) {
                            a0 = vfmaq_f64(a0, vld1q_f64(th_prev + m * K + j), vdupq_n_f64(b_lag[m * K]));
                        }
                    }
                    vst1q_f64(row_i + j, a0);
                }
                for (; j < K; ++j) {
                    double acc = 0.0;
                    for (size_t lag = 1; lag <= lmax; ++lag) {
                        const double *th_prev = w.theta_r + (h - lag) * K * K;
                        for (size_t m = 0; m < K; ++m) {
                            acc += w.B_r[((lag - 1) * K + m) * K + i] * th_prev[m * K + j];
                        }
                    }
                    row_i[j] = acc;
                }
            }
        }
        for (size_t s = 0; s < n_irf_series; ++s) {
            if (!is_finite_f64(w.theta_r[s])) return 12;
            w.irf_draws[s * n_draws + r] = w.theta_r[s];
        }

        memcpy(w.y_hist, Y_raw + (T - p) * K, p * K * sizeof(double));
        for (size_t h = 0; h < H_fcst; ++h) {
            for (size_t j = 0; j < K; ++j) w.eps_r[j] = prng_normal(&rng);
            size_t cur = p + h;
            double *yp = w.y_hist + cur * K;
            memcpy(yp, w.B_r + (K * p) * K, K * sizeof(double));
            for (size_t lag = 1; lag <= p; ++lag) {
                const double *yl = w.y_hist + (cur - lag) * K;
                for (size_t m = 0; m < K; ++m) {
                    axpy_pos_neon(yp, w.B_r + ((lag - 1) * K + m) * K, K, yl[m]);
                }
            }
            for (size_t j = 0; j < K; ++j) {
                yp[j] += dot_neon(w.P_r + j * K, w.eps_r, j + 1);
                if (!is_finite_f64(yp[j])) return 12;
                w.fcst_draws[(h * K + j) * n_draws + r] = yp[j];
            }
        }
    }

    for (size_t s = 0; s < n_irf_series; ++s) {
        if (summarize_series_neon(w.irf_draws + s * n_draws, n_draws, w.irf_bands + s * 6) != 0) return 12;
    }
    for (size_t s = 0; s < n_fcst_series; ++s) {
        if (summarize_series_neon(w.fcst_draws + s * n_draws, n_draws, w.fcst_bands + s * 6) != 0) return 12;
    }

    uint64_t t_end = read_cntvct();
    uint64_t grid_ticks = t_grid - t0;
    uint64_t sim_ticks = t_end - t_grid;
    uint64_t compute_ticks = t_end - t0;

    uint64_t *ohdr = (uint64_t *)out_buf;
    ohdr[0] = MAGIC_OUT;
    ohdr[1] = T_eff;
    ohdr[2] = K;
    ohdr[3] = p;
    ohdr[4] = M;
    ohdr[5] = n_grid;
    ohdr[6] = n_draws;
    ohdr[7] = H_irf;
    ohdr[8] = H_fcst;
    ohdr[9] = best_idx;
    memcpy(&ohdr[10], &best_log_ml, 8);
    memcpy(&ohdr[11], &d_post_best, 8);
    ohdr[12] = compute_ticks;
    ohdr[13] = cntfrq;
    ohdr[14] = grid_ticks;
    ohdr[15] = sim_ticks;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    if (write_all(ofd, out_buf, out_bytes) != 0) { close(ofd); return 5; }
    close(ofd);

    printf("bvar_c_simd: best_idx=%zu log_ml=%.9f compute_ms=%.6f (grid=%.6f sim=%.6f)\n",
           best_idx, best_log_ml,
           1000.0 * (double)compute_ticks / (double)cntfrq,
           1000.0 * (double)grid_ticks / (double)cntfrq,
           1000.0 * (double)sim_ticks / (double)cntfrq);

    munmap(mapped, fsize);
    return 0;
}
