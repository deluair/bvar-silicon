#!/usr/bin/env python3
"""Emit standalone raw ARM64+NEON Mach-O executable `dist/bvar_arm64` (zero clang/as/ld/libc/libm).

Bayesian Vector Autoregression (Litterman 1986; Banbura, Giannone & Reichlin 2010;
Giannone, Lenza & Primiceri 2015) emitted directly as raw 32-bit AArch64 + 128-bit NEON
FP64 SIMD machine-code bytes with direct macOS XNU kernel syscalls (`svc #0x80`) and
inline SHA-256 ad-hoc `LC_CODE_SIGNATURE`:

  1. Univariate AR(p) residual scale estimation (psi_i) via NEON dot/AXPY + Cholesky
  2. Exact Dummy-Observation Minnesota + Sum-of-Coefficients (mu) + Single-Unit-Root (delta)
     Conjugate Normal-Inverse-Wishart Posterior (B_post, S_post, Sigma_mean, Omega_post)
  3. Exact Closed-Form GLP (2015) Log Marginal Likelihood with zero-libm FP64 `ln`, `exp`,
     `lgamma` + Cholesky log-determinants across arbitrary hyperparameter grid (500 points)
  4. Exact Posterior Simulation (Matrix-Normal / Inverse-Wishart via SplitMix64-seeded
     xoshiro256**, NEON Marsaglia Polar normals, Marsaglia-Tsang exact Chi-squared &
     Bartlett Cholesky) computing posterior Cholesky IRFs & multi-step out-of-sample
     predictive density forecasts with exact equal-tailed 5th/16th/50th/84th/95th bands
     via O(n) iterative 3-way Dutch National Flag Quickselect.
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

MAGIC_IN = 0x4256415230303031
MAGIC_OUT = 0x425641524F555431

# Global context struct offsets (base pointer pinned in x28; 768 bytes allocated via SYS_mmap)
CTX_IN_PTR = 0
CTX_Y_RAW = 8
CTX_PRIOR_DELTA = 16
CTX_GRID = 24
CTX_OUT_PATH = 32
CTX_OUT_BUF = 40
CTX_OUT_BYTES = 48

CTX_T = 56
CTX_K = 64
CTX_P = 72
CTX_M = 80
CTX_T_EFF = 88
CTX_T_PAD = 96
CTX_N_GRID = 104
CTX_N_DRAWS = 112
CTX_H_IRF = 120
CTX_H_FCST = 128
CTX_SEED = 136
CTX_VC_INT = 144
CTX_D0 = 152
CTX_N_IRF_SER = 160
CTX_N_FCST_SER = 168

# Output array pointers (inside out_buf + 128)
CTX_PSI = 176
CTX_LOG_ML = 184
CTX_B_POST = 192
CTX_S_POST = 200
CTX_SIGMA_MEAN = 208
CTX_OMEGA_POST = 216
CTX_IRF_BANDS = 224
CTX_FCST_BANDS = 232

# Pre-allocated scratchpad pointers (inside single anonymous mmap arena)
CTX_YBAR0 = 240
CTX_X_COL = 248
CTX_Y_COL = 256
CTX_E_COL = 264
CTX_P_DATA = 272
CTX_Q_DATA = 280
CTX_P_SOC1 = 288
CTX_Q_SOC1 = 296
CTX_P_SUR1 = 304
CTX_Q_SUR1 = 312
CTX_OMEGA_INV = 320
CTX_V_MAT = 328
CTX_L_MAT = 336
CTX_R_MAT = 344
CTX_B_TMP = 352
CTX_PSI_TMP = 360
CTX_L_PSI = 368
CTX_L_INV = 376
CTX_U_V = 384
CTX_L_S_POST = 392
CTX_A_IW = 400
CTX_X_IW = 408
CTX_SIG_R = 416
CTX_P_R = 424
CTX_Z_B = 432
CTX_W_B = 440
CTX_B_R = 448
CTX_THETA_R = 456
CTX_Y_HIST = 464
CTX_EPS_R = 472
CTX_IRF_DRAWS = 480
CTX_FCST_DRAWS = 488
CTX_AR_G = 496
CTX_AR_L = 504
CTX_AR_RHS = 512
CTX_AR_BETA = 520
CTX_AR_E = 528
CTX_E_SUR = 536

# PRNG state & timing/results
CTX_RNG_S0 = 544
CTX_RNG_S1 = 552
CTX_RNG_S2 = 560
CTX_RNG_S3 = 568
CTX_RNG_HAS_SPARE = 576
CTX_RNG_SPARE = 584
CTX_BEST_IDX = 592
CTX_BEST_LML = 600
CTX_D_POST_BEST = 608
CTX_T0_TICKS = 616
CTX_T_GRID_TICKS = 624
CTX_T_END_TICKS = 632
CTX_CNTFRQ = 640
CTX_SIZE = 768


def _add_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_two", 2.0)
    asm.add_f64_const("c_neg_two", -2.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_third", 1.0 / 3.0)
    asm.add_f64_const("c_nine", 9.0)
    asm.add_f64_const("c_twelve", 12.0)
    asm.add_f64_const("c_mt_squeeze", 0.0331)
    asm.add_f64_const("c_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("c_inv_ln2", 1.0 / math.log(2.0))
    asm.add_f64_const("c_exp_hi", 709.78271289338397)
    asm.add_f64_const("c_exp_lo", -708.3964185322641)
    asm.add_f64_const("c_ln2_hi", 0.693147180369123816490)
    asm.add_f64_const("c_ln2_lo", 1.90821492927058770002e-10)
    asm.add_f64_const("c_ln_pi", math.log(math.pi))
    asm.add_f64_const("c_half_ln_2pi", 0.5 * math.log(2.0 * math.pi))
    asm.add_f64_const("c_inv2p53", 1.0 / 9007199254740992.0)
    asm.add_f64_const("c_1000", 1000.0)
    asm.add_f64_const("c_q05", 0.05)
    asm.add_f64_const("c_q16", 0.16)
    asm.add_f64_const("c_q50", 0.50)
    asm.add_f64_const("c_q84", 0.84)
    asm.add_f64_const("c_q95", 0.95)

    # Odd reciprocals for ln((1+z)/(1-z)) = 2*z*(1 + w/3 + w^2/5 + ... + w^8/17)
    log_recips = [1.0 / float(k) for k in (17, 15, 13, 11, 9, 7, 5, 3)]
    asm.add_rodata("tbl_log_recips", struct.pack("<8d", *log_recips), align=16)

    # Factorials 1/12! .. 1/2! for exp(r)
    exp_coeffs = [1.0 / float(math.factorial(k)) for k in range(12, 1, -1)]
    asm.add_rodata("tbl_exp_coeffs", struct.pack("<11d", *exp_coeffs), align=16)

    # Exact Bernoulli Stirling coefficients c6..c0 for lgamma(x) (x >= 12)
    lgamma_coeffs = [
        1.0 / 156.0,
        -691.0 / 360360.0,
        1.0 / 1188.0,
        -1.0 / 1680.0,
        1.0 / 1260.0,
        -1.0 / 360.0,
        1.0 / 12.0,
    ]
    asm.add_rodata("tbl_lgamma_coeffs", struct.pack("<7d", *lgamma_coeffs), align=16)


def emit_math_routines(asm: Arm64Asm) -> None:
    """Emit zero-libm FP64 _log_f64, _exp_f64, and _lgamma_f64 (<1e-15 accuracy)."""

    # ---------------- _log_f64: d0 (> 0) -> d0 = ln(d0) ----------------
    # Preserves x19-x28, d8-d15, FP, LR. Clobbers x9-x12, d0-d6.
    asm.label("_log_f64")
    asm.fmov_x_d(9, 0)
    asm.lsr_imm(10, 9, 52)
    asm.sub_imm(10, 10, 1023)  # x10 = unbiased signed exponent e
    asm.mov_imm64(11, 0x000FFFFFFFFFFFFF)
    asm.and_reg(9, 9, 11)
    asm.mov_imm64(11, 0x3FF0000000000000)
    asm.orr_reg(9, 9, 11)
    asm.fmov_d_x(1, 9)  # d1 = m in [1, 2)

    # Branchless range reduction: if m > sqrt(2), m *= 0.5 and e += 1
    asm.ldr_d_lit(2, "c_sqrt2")
    asm.ldr_d_lit(3, "c_half")
    asm.fmul_d(4, 1, 3)  # d4 = 0.5 * m
    asm.fcmp_d(1, 2)
    asm.fcsel_d(1, 4, 1, "gt")  # d1 = (m > sqrt(2)) ? 0.5*m : m
    asm.cset(11, "gt")
    asm.add(10, 10, 11)  # e += (m > sqrt(2))

    # z = (m - 1) / (m + 1), w = z * z
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(3, 1, 2)
    asm.fadd_d(4, 1, 2)
    asm.fdiv_d(2, 3, 4)  # d2 = z
    asm.fmul_d(3, 2, 2)  # d3 = w = z^2

    asm.adr(11, "tbl_log_recips")
    asm.ldr_d(4, 11, 0)  # d4 = 1/17
    for off in range(8, 64, 8):
        asm.ldr_d(5, 11, off)
        asm.fmadd_d(4, 4, 3, 5)
    asm.ldr_d_lit(5, "c_one")
    asm.fmadd_d(4, 4, 3, 5)  # 1 + w/3 + ... + w^8/17

    asm.ldr_d_lit(5, "c_two")
    asm.fmul_d(2, 2, 5)  # 2*z
    asm.fmul_d(4, 4, 2)  # ln(m)

    asm.scvtf_d_x(5, 10)  # (double)e
    asm.ldr_d_lit(6, "c_ln2_lo")
    asm.fmadd_d(4, 5, 6, 4)  # ln(m) + e * ln2_lo
    asm.ldr_d_lit(6, "c_ln2_hi")
    asm.fmadd_d(0, 5, 6, 4)  # e * ln2_hi + (ln(m) + e * ln2_lo)
    asm.ret()

    # ---------------- _exp_f64: d0 -> d0 = exp(d0) ----------------
    # Clamps overflow (> 709.78271289338397 -> +Inf) and underflow (< -708.3964185322641 -> 0.0)
    # so IEEE-754 exponent construction never wraps around.
    # Preserves x19-x28, d8-d15, FP, LR. Clobbers x9-x11, d0-d5.
    asm.label("_exp_f64")
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_exp_ret")  # NaN -> NaN
    asm.ldr_d_lit(1, "c_exp_hi")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_exp_inf")
    asm.ldr_d_lit(1, "c_exp_lo")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_exp_zero")

    asm.ldr_d_lit(1, "c_inv_ln2")
    asm.fmul_d(1, 0, 1)
    asm.frintn_d(2, 1)  # d2 = k (nearest integer in [-1022, 1024])
    asm.fcvtns_x_d(9, 2)  # x9 = k (int64)
    asm.ldr_d_lit(3, "c_ln2_hi")
    asm.fmsub_d(1, 2, 3, 0)  # d1 = x - k * ln2_hi
    asm.ldr_d_lit(3, "c_ln2_lo")
    asm.fmsub_d(1, 2, 3, 1)  # d1 = r = x - k * ln2

    # Horner: 1 + r*(1 + r*(1/2! + ... + r/12!))
    asm.adr(11, "tbl_exp_coeffs")
    asm.ldr_d(4, 11, 0)  # 1/12!
    for off in range(8, 88, 8):
        asm.ldr_d(5, 11, off)
        asm.fmadd_d(4, 4, 1, 5)
    asm.ldr_d_lit(5, "c_one")
    asm.fmadd_d(4, 4, 1, 5)  # 1 + r*(1/2 + ...)
    asm.fmadd_d(4, 4, 1, 5)  # 1 + r*(1 + ...)

    # Scale by 2^k via IEEE-754 exponent (split k == 1024 as 2 * 2^1023)
    asm.cmp_imm(9, 1023)
    asm.b_cond("le", "_exp_scale")
    asm.sub_imm(9, 9, 1)
    asm.fadd_d(4, 4, 4)
    asm.label("_exp_scale")
    asm.add_imm(9, 9, 1023)
    asm.lsl_imm(9, 9, 52)
    asm.fmov_d_x(3, 9)
    asm.fmul_d(0, 4, 3)
    asm.label("_exp_ret")
    asm.ret()

    asm.label("_exp_inf")
    asm.mov_imm64(9, 0x7FF0000000000000)
    asm.fmov_d_x(0, 9)
    asm.ret()

    asm.label("_exp_zero")
    asm.ldr_d_lit(0, "c_zero")
    asm.ret()

    # ---------------- _lgamma_f64: d0 (> 0) -> d0 = lgamma(d0) ----------------
    # Preserves x19-x28, d8-d15, FP, LR.
    asm.label("_lgamma_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.fmov_d(8, 0)  # d8 = x
    asm.ldr_d_lit(9, "c_one")  # d9 = prod = 1.0
    asm.ldr_d_lit(10, "c_twelve")
    asm.ldr_d_lit(11, "c_one")
    asm.label("_lg_shift_loop")
    asm.fcmp_d(8, 10)
    asm.b_cond("ge", "_lg_shift_done")
    asm.fmul_d(9, 9, 8)
    asm.fadd_d(8, 8, 11)
    asm.b("_lg_shift_loop")
    asm.label("_lg_shift_done")

    # ln(x)
    asm.fmov_d(0, 8)
    asm.bl("_log_f64")
    asm.fmov_d(10, 0)  # d10 = ln(x)

    # d11 = (x - 0.5) * ln(x) - x + 0.5 * ln(2*pi)
    asm.ldr_d_lit(1, "c_half")
    asm.fsub_d(2, 8, 1)
    asm.fmul_d(11, 2, 10)
    asm.fsub_d(11, 11, 8)
    asm.ldr_d_lit(1, "c_half_ln_2pi")
    asm.fadd_d(11, 11, 1)

    # Stirling tail: (1/x) * P(1/x^2)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 8)  # d1 = 1/x
    asm.fmul_d(2, 1, 1)  # d2 = 1/x^2
    asm.adr(11, "tbl_lgamma_coeffs")
    asm.ldr_d(3, 11, 0)  # c6
    for off in range(8, 56, 8):
        asm.ldr_d(4, 11, off)
        asm.fmadd_d(3, 3, 2, 4)
    asm.fmadd_d(11, 3, 1, 11)

    # Subtract ln(prod) if shifted (prod != 1.0)
    asm.ldr_d_lit(1, "c_one")
    asm.fcmp_d(9, 1)
    asm.b_cond("eq", "_lg_no_prod")
    asm.fmov_d(0, 9)
    asm.bl("_log_f64")
    asm.fsub_d(11, 11, 0)
    asm.label("_lg_no_prod")

    asm.fmov_d(0, 11)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_neon_vec_routines(asm: Arm64Asm) -> None:
    """Emit 128-bit NEON FP64 vector primitives handling arbitrary length n >= 0."""

    # _zero_mem(x0=ptr, x1=n_doubles)
    asm.label("_zero_mem")
    asm.movi_2d_zero(0)
    asm.label("_zm_loop4")
    asm.cmp_imm(1, 4)
    asm.b_cond("lt", "_zm_loop1")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 4)
    asm.b("_zm_loop4")
    asm.label("_zm_loop1")
    asm.cbz(1, "_zm_done")
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_zm_loop1")
    asm.label("_zm_done")
    asm.ret()

    # _copy_mem(x0=dst, x1=src, x2=n_doubles)
    asm.label("_copy_mem")
    asm.label("_cm_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lt", "_cm_loop1")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_cm_loop4")
    asm.label("_cm_loop1")
    asm.cbz(2, "_cm_done")
    asm.ldr_d_post(0, 1, 8)
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(2, 2, 1)
    asm.b("_cm_loop1")
    asm.label("_cm_done")
    asm.ret()

    # _dot_f64_neon(x0=a, x1=b, x2=n) -> d0
    # 4-wide (2-accumulator) bottom-tested NEON FP64 dot product (bit-identical reduction tree to dot_neon).
    asm.label("_dot_f64_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(9, 2, 2)  # n // 4
    asm.cbz(9, "_dot_tail2")
    asm.label("_dot_loop4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_dot_loop4")
    asm.label("_dot_tail2")
    asm.tbz(2, 1, "_dot_reduce")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.label("_dot_reduce")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(2, 0, "_dot_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.label("_dot_done")
    asm.ret()

    # _axpy_neg_f64_neon(x0=dst, x1=src, x2=n, d0=alpha)  dst -= alpha * src
    asm.label("_axpy_neg_f64_neon")
    asm.lsr_imm(9, 2, 2)
    asm.cbz(9, "_axn_tail2")
    asm.label("_axn_loop4")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmls_2d_elem0(2, 4, 0)
    asm.fmls_2d_elem0(3, 5, 0)
    asm.stp_q_post(2, 3, 0, 32)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_axn_loop4")
    asm.label("_axn_tail2")
    asm.tbz(2, 1, "_axn_tail1")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q_post(4, 1, 16)
    asm.fmls_2d_elem0(2, 4, 0)
    asm.str_q_post(2, 0, 16)
    asm.label("_axn_tail1")
    asm.tbz(2, 0, "_axn_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmsub_d(2, 4, 0, 2)
    asm.str_d(2, 0, 0)
    asm.label("_axn_done")
    asm.ret()

    # _axpy_pos_f64_neon(x0=dst, x1=src, x2=n, d0=alpha)  dst += alpha * src
    asm.label("_axpy_pos_f64_neon")
    asm.lsr_imm(9, 2, 2)
    asm.cbz(9, "_axp_tail2")
    asm.label("_axp_loop4")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d_elem0(2, 4, 0)
    asm.fmla_2d_elem0(3, 5, 0)
    asm.stp_q_post(2, 3, 0, 32)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_axp_loop4")
    asm.label("_axp_tail2")
    asm.tbz(2, 1, "_axp_tail1")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d_elem0(2, 4, 0)
    asm.str_q_post(2, 0, 16)
    asm.label("_axp_tail1")
    asm.tbz(2, 0, "_axp_done")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(2, 4, 0, 2)
    asm.str_d(2, 0, 0)
    asm.label("_axp_done")
    asm.ret()

    # _lincomb2_neon(x0=dst, x1=a, x2=b, x3=n, d0=wa, d1=wb)  dst = wa*a + wb*b
    asm.label("_lincomb2_neon")
    asm.dup_2d_elem0(2, 0)
    asm.dup_2d_elem0(3, 1)
    asm.label("_lc2_loop2")
    asm.cmp_imm(3, 2)
    asm.b_cond("lt", "_lc2_tail1")
    asm.ldr_q_post(4, 1, 16)
    asm.ldr_q_post(5, 2, 16)
    asm.fmul_2d(4, 4, 2)
    asm.fmla_2d(4, 5, 3)
    asm.str_q_post(4, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b("_lc2_loop2")
    asm.label("_lc2_tail1")
    asm.cbz(3, "_lc2_done")
    asm.ldr_d(4, 1, 0)
    asm.ldr_d(5, 2, 0)
    asm.fmul_d(4, 4, 0)
    asm.fmadd_d(4, 5, 1, 4)
    asm.str_d(4, 0, 0)
    asm.label("_lc2_done")
    asm.ret()

    # _vadd_inplace_neon(x0=dst, x1=src, x2=n)  dst += src
    asm.label("_vadd_inplace_neon")
    asm.label("_vai_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lt", "_vai_tail2")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_vai_loop4")
    asm.label("_vai_tail2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lt", "_vai_tail1")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(2, 1, 16)
    asm.fadd_2d(0, 0, 2)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.label("_vai_tail1")
    asm.cbz(2, "_vai_done")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.fadd_d(0, 0, 2)
    asm.str_d(0, 0, 0)
    asm.label("_vai_done")
    asm.ret()

    # _scale_vec_neon(x0=dst, x1=n, d0=scale)  dst *= scale
    asm.label("_scale_vec_neon")
    asm.dup_2d_elem0(1, 0)
    asm.label("_scv_loop2")
    asm.cmp_imm(1, 2)
    asm.b_cond("lt", "_scv_tail1")
    asm.ldr_q(2, 0, 0)
    asm.fmul_2d(2, 2, 1)
    asm.str_q_post(2, 0, 16)
    asm.sub_imm(1, 1, 2)
    asm.b("_scv_loop2")
    asm.label("_scv_tail1")
    asm.cbz(1, "_scv_done")
    asm.ldr_d(2, 0, 0)
    asm.fmul_d(2, 2, 0)
    asm.str_d(2, 0, 0)
    asm.label("_scv_done")
    asm.ret()


def emit_linalg_routines(asm: Arm64Asm) -> None:
    """Emit Cholesky factorization (with finite positive pivot guard), solve, and lower inverse."""

    # _cholesky_lower(x0=A, x1=L, x2=n) -> x0 (0=ok, 1=non-PD/NaN)
    # Strided row pointers (zero inner MULs) + bottom-tested 4-wide NEON dot product.
    asm.label("_cholesky_lower")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # A
    asm.mov(20, 1)  # L
    asm.mov(21, 2)  # n

    # Zero L
    asm.mov(0, 20)
    asm.mul(1, 21, 21)
    asm.bl("_zero_mem")

    asm.lsl_imm(24, 21, 3)  # row byte stride = n * 8
    asm.mov(15, 20)  # ptr_Li = &L[i*n]
    asm.mov(16, 19)  # ptr_Ai = &A[i*n]
    asm.movz(22, 0)  # i = 0
    asm.label("_chol_i")
    asm.cmp(22, 21)
    asm.b_cond("ge", "_chol_ok")

    asm.mov(17, 20)  # ptr_Lj = &L[j*n]
    asm.movz(23, 0)  # j = 0
    asm.label("_chol_j")
    asm.cbnz(23, "_chol_dot")
    # Fast path j == 0: s = A[i, 0] directly (skip dot product)
    asm.ldr_d(0, 16, 0)
    asm.b("_chol_check_diag")

    asm.label("_chol_dot")
    asm.mov(0, 15)  # &L[i*n]
    asm.mov(1, 17)  # &L[j*n]
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(9, 23, 2)  # j // 4
    asm.cbz(9, "_chol_k2")
    asm.label("_chol_k4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_chol_k4")
    asm.label("_chol_k2")
    asm.tbz(23, 1, "_chol_kred")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.label("_chol_kred")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(23, 0, "_chol_ksub")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.label("_chol_ksub")
    asm.ldr_d_reg_lsl3(1, 16, 23)  # A[i*n + j]
    asm.fsub_d(0, 1, 0)  # d0 = s

    asm.label("_chol_check_diag")
    asm.cmp(22, 23)
    asm.b_cond("ne", "_chol_offdiag")

    # Diagonal: check finite AND s > 0.0
    asm.fmov_x_d(9, 0)
    asm.ubfx(11, 9, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_chol_fail")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_chol_fail")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 15, 23)
    asm.b("_chol_i_next")

    asm.label("_chol_offdiag")
    asm.ldr_d_reg_lsl3(1, 17, 23)  # L[j*n + j]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 15, 23)
    asm.add(17, 17, 24)
    asm.add_imm(23, 23, 1)
    asm.b("_chol_j")

    asm.label("_chol_i_next")
    asm.add(15, 15, 24)
    asm.add(16, 16, 24)
    asm.add_imm(22, 22, 1)
    asm.b("_chol_i")

    asm.label("_chol_ok")
    asm.movz(0, 0)
    asm.b("_chol_ret")
    asm.label("_chol_fail")
    asm.movz(0, 1)
    asm.label("_chol_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _chol_solve_mat(x0=L, x1=R, x2=X, x3=n, x4=nrhs)
    # Register-resident 8-wide / 4-wide / 2-wide / 1-wide NEON solve (zero inner BL/MUL/store-forwarding!).
    asm.label("_chol_solve_mat")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # L
    asm.mov(20, 2)  # X
    asm.mov(21, 3)  # n
    asm.mov(22, 4)  # nrhs

    # Copy R -> X
    asm.mov(0, 20)
    # x1 is already R
    asm.mul(2, 21, 22)
    asm.bl("_copy_mem")

    asm.lsl_imm(23, 21, 3)  # L row byte stride = n * 8
    asm.lsl_imm(24, 22, 3)  # X row byte stride = nrhs * 8

    # Forward substitution: L Y = R
    asm.mov(11, 19)  # ptr_Li = &L[i*n]
    asm.mov(12, 20)  # ptr_Xi = &X[i*nrhs]
    asm.movz(10, 0)  # i = 0
    asm.label("_cs_fwd_i")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_cs_bwd_init")
    asm.ldr_d_reg_lsl3(1, 11, 10)  # L[i, i]
    asm.ldr_d_lit(17, "c_one")
    asm.fdiv_d(17, 17, 1)  # d17 = inv_d (preserved across v0..v7, v16)

    asm.movz(13, 0)  # c = 0
    # 8-wide column tile (keeps X[i, c..c+7] in v0..v3 across entire k loop!)
    asm.label("_csf_c8")
    asm.add_imm(9, 13, 8)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csf_c4")
    asm.add(14, 12, 13, shift_lsl=3)  # &X[i, c]
    asm.ldp_q(0, 1, 14, 0)
    asm.ldp_q(2, 3, 14, 32)
    asm.cbz(10, "_csf_c8_sc")
    asm.mov(0, 11)  # &L[i, 0]
    asm.add(1, 20, 13, shift_lsl=3)  # &X[0, c]
    asm.mov(2, 10)  # k_rem = i
    asm.label("_csf_c8_k")
    asm.ld1r_2d_post8(4, 0)
    asm.ldp_q(5, 6, 1, 0)
    asm.ldp_q(7, 16, 1, 32)
    asm.fmls_2d(0, 5, 4)
    asm.fmls_2d(1, 6, 4)
    asm.fmls_2d(2, 7, 4)
    asm.fmls_2d(3, 16, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csf_c8_k")
    asm.label("_csf_c8_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.fmul_2d_elem0(1, 1, 17)
    asm.fmul_2d_elem0(2, 2, 17)
    asm.fmul_2d_elem0(3, 3, 17)
    asm.stp_q(0, 1, 14, 0)
    asm.stp_q(2, 3, 14, 32)
    asm.add_imm(13, 13, 8)
    asm.b("_csf_c8")

    # 4-wide tail
    asm.label("_csf_c4")
    asm.add_imm(9, 13, 4)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csf_c2")
    asm.add(14, 12, 13, shift_lsl=3)
    asm.ldp_q(0, 1, 14, 0)
    asm.cbz(10, "_csf_c4_sc")
    asm.mov(0, 11)
    asm.add(1, 20, 13, shift_lsl=3)
    asm.mov(2, 10)
    asm.label("_csf_c4_k")
    asm.ld1r_2d_post8(4, 0)
    asm.ldp_q(5, 6, 1, 0)
    asm.fmls_2d(0, 5, 4)
    asm.fmls_2d(1, 6, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csf_c4_k")
    asm.label("_csf_c4_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.fmul_2d_elem0(1, 1, 17)
    asm.stp_q(0, 1, 14, 0)
    asm.add_imm(13, 13, 4)

    # 2-wide tail
    asm.label("_csf_c2")
    asm.add_imm(9, 13, 2)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csf_c1")
    asm.add(14, 12, 13, shift_lsl=3)
    asm.ldr_q(0, 14, 0)
    asm.cbz(10, "_csf_c2_sc")
    asm.mov(0, 11)
    asm.add(1, 20, 13, shift_lsl=3)
    asm.mov(2, 10)
    asm.label("_csf_c2_k")
    asm.ld1r_2d_post8(4, 0)
    asm.ldr_q(5, 1, 0)
    asm.fmls_2d(0, 5, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csf_c2_k")
    asm.label("_csf_c2_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.str_q(0, 14, 0)
    asm.add_imm(13, 13, 2)

    # 1-wide tail
    asm.label("_csf_c1")
    asm.cmp(13, 22)
    asm.b_cond("ge", "_cs_fwd_next")
    asm.ldr_d_reg_lsl3(0, 12, 13)
    asm.cbz(10, "_csf_c1_sc")
    asm.mov(0, 11)
    asm.add(1, 20, 13, shift_lsl=3)
    asm.mov(2, 10)
    asm.label("_csf_c1_k")
    asm.ldr_d_post(4, 0, 8)
    asm.ldr_d(5, 1, 0)
    asm.fmsub_d(0, 4, 5, 0)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csf_c1_k")
    asm.label("_csf_c1_sc")
    asm.fmul_d(0, 0, 17)
    asm.str_d_reg_lsl3(0, 12, 13)

    asm.label("_cs_fwd_next")
    asm.add(11, 11, 23)
    asm.add(12, 12, 24)
    asm.add_imm(10, 10, 1)
    asm.b("_cs_fwd_i")

    # Back substitution: L' X = Y
    asm.label("_cs_bwd_init")
    asm.sub_imm(10, 21, 1)  # i = n - 1
    asm.sub(11, 11, 23)  # &L[(n-1)*n]
    asm.sub(12, 12, 24)  # &X[(n-1)*nrhs]
    asm.movz(15, 0)  # k_cnt = (n - 1) - i
    asm.label("_cs_bwd_i")
    asm.ldr_d_reg_lsl3(1, 11, 10)  # L[i, i]
    asm.ldr_d_lit(17, "c_one")
    asm.fdiv_d(17, 17, 1)  # d17 = inv_d
    asm.add(16, 11, 23)
    asm.add(16, 16, 10, shift_lsl=3)  # &L[(i+1)*n + i]
    asm.add(17, 12, 24)  # &X[(i+1)*nrhs]

    asm.movz(13, 0)  # c = 0
    # 8-wide column tile
    asm.label("_csb_c8")
    asm.add_imm(9, 13, 8)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csb_c4")
    asm.add(14, 12, 13, shift_lsl=3)
    asm.ldp_q(0, 1, 14, 0)
    asm.ldp_q(2, 3, 14, 32)
    asm.cbz(15, "_csb_c8_sc")
    asm.mov(0, 16)
    asm.add(1, 17, 13, shift_lsl=3)
    asm.mov(2, 15)
    asm.label("_csb_c8_k")
    asm.ld1r_2d_post_reg(4, 0, 23)
    asm.ldp_q(5, 6, 1, 0)
    asm.ldp_q(7, 16, 1, 32)
    asm.fmls_2d(0, 5, 4)
    asm.fmls_2d(1, 6, 4)
    asm.fmls_2d(2, 7, 4)
    asm.fmls_2d(3, 16, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csb_c8_k")
    asm.label("_csb_c8_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.fmul_2d_elem0(1, 1, 17)
    asm.fmul_2d_elem0(2, 2, 17)
    asm.fmul_2d_elem0(3, 3, 17)
    asm.stp_q(0, 1, 14, 0)
    asm.stp_q(2, 3, 14, 32)
    asm.add_imm(13, 13, 8)
    asm.b("_csb_c8")

    # 4-wide tail
    asm.label("_csb_c4")
    asm.add_imm(9, 13, 4)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csb_c2")
    asm.add(14, 12, 13, shift_lsl=3)
    asm.ldp_q(0, 1, 14, 0)
    asm.cbz(15, "_csb_c4_sc")
    asm.mov(0, 16)
    asm.add(1, 17, 13, shift_lsl=3)
    asm.mov(2, 15)
    asm.label("_csb_c4_k")
    asm.ld1r_2d_post_reg(4, 0, 23)
    asm.ldp_q(5, 6, 1, 0)
    asm.fmls_2d(0, 5, 4)
    asm.fmls_2d(1, 6, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csb_c4_k")
    asm.label("_csb_c4_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.fmul_2d_elem0(1, 1, 17)
    asm.stp_q(0, 1, 14, 0)
    asm.add_imm(13, 13, 4)

    # 2-wide tail
    asm.label("_csb_c2")
    asm.add_imm(9, 13, 2)
    asm.cmp(9, 22)
    asm.b_cond("gt", "_csb_c1")
    asm.add(14, 12, 13, shift_lsl=3)
    asm.ldr_q(0, 14, 0)
    asm.cbz(15, "_csb_c2_sc")
    asm.mov(0, 16)
    asm.add(1, 17, 13, shift_lsl=3)
    asm.mov(2, 15)
    asm.label("_csb_c2_k")
    asm.ld1r_2d_post_reg(4, 0, 23)
    asm.ldr_q(5, 1, 0)
    asm.fmls_2d(0, 5, 4)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csb_c2_k")
    asm.label("_csb_c2_sc")
    asm.fmul_2d_elem0(0, 0, 17)
    asm.str_q(0, 14, 0)
    asm.add_imm(13, 13, 2)

    # 1-wide tail
    asm.label("_csb_c1")
    asm.cmp(13, 22)
    asm.b_cond("ge", "_cs_bwd_next")
    asm.ldr_d_reg_lsl3(0, 12, 13)
    asm.cbz(15, "_csb_c1_sc")
    asm.mov(0, 16)
    asm.add(1, 17, 13, shift_lsl=3)
    asm.mov(2, 15)
    asm.label("_csb_c1_k")
    asm.ldr_d(4, 0, 0)
    asm.ldr_d(5, 1, 0)
    asm.fmsub_d(0, 4, 5, 0)
    asm.add(0, 0, 23)
    asm.add(1, 1, 24)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_csb_c1_k")
    asm.label("_csb_c1_sc")
    asm.fmul_d(0, 0, 17)
    asm.str_d_reg_lsl3(0, 12, 13)

    asm.label("_cs_bwd_next")
    asm.cbz(10, "_cs_ret")
    asm.sub_imm(10, 10, 1)
    asm.sub(11, 11, 23)
    asm.sub(12, 12, 24)
    asm.add_imm(15, 15, 1)
    asm.b("_cs_bwd_i")

    asm.label("_cs_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _invert_lower(x0=L, x1=Linv, x2=n)
    asm.label("_invert_lower")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # L
    asm.mov(20, 1)  # Linv
    asm.mov(21, 2)  # n

    asm.mov(0, 20)
    asm.mul(1, 21, 21)
    asm.bl("_zero_mem")

    asm.movz(22, 0)  # i = 0
    asm.label("_inv_i")
    asm.cmp(22, 21)
    asm.b_cond("ge", "_inv_ret")
    asm.mul(9, 22, 21)
    asm.add(10, 9, 22)
    asm.ldr_d_reg_lsl3(1, 19, 10)  # L[i,i]
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(2, 2, 1)  # d2 = inv_d
    asm.str_d_reg_lsl3(2, 20, 10)  # Linv[i,i] = inv_d

    asm.movz(23, 0)  # j = 0
    asm.label("_inv_j")
    asm.cmp(23, 22)
    asm.b_cond("ge", "_inv_i_next")
    asm.ldr_d_lit(0, "c_zero")
    asm.mov(24, 23)  # k = j
    asm.label("_inv_k")
    asm.cmp(24, 22)
    asm.b_cond("ge", "_inv_k_done")
    asm.mul(9, 22, 21)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(3, 19, 9)  # L[i, k]
    asm.mul(10, 24, 21)
    asm.add(10, 10, 23)
    asm.ldr_d_reg_lsl3(4, 20, 10)  # Linv[k, j]
    asm.fmadd_d(0, 3, 4, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_inv_k")
    asm.label("_inv_k_done")
    asm.fneg_d(0, 0)
    asm.fmul_d(0, 0, 2)  # -s * inv_d
    asm.mul(9, 22, 21)
    asm.add(9, 9, 23)
    asm.str_d_reg_lsl3(0, 20, 9)
    asm.add_imm(23, 23, 1)
    asm.b("_inv_j")

    asm.label("_inv_i_next")
    asm.add_imm(22, 22, 1)
    asm.b("_inv_i")

    asm.label("_inv_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_prng_routines(asm: Arm64Asm) -> None:
    """Emit SplitMix64 + xoshiro256**, NEON Marsaglia Polar normals, and Marsaglia-Tsang Chi2."""

    # _splitmix64(x0=val) -> x0 (returns next SplitMix64 value; caller updates state)
    asm.label("_splitmix64_mix")
    asm.lsr_imm(9, 0, 30)
    asm.eor_reg(0, 0, 9)
    asm.mov_imm64(9, 0xBF58476D1CE4E5B9)
    asm.mul(0, 0, 9)
    asm.lsr_imm(9, 0, 27)
    asm.eor_reg(0, 0, 9)
    asm.mov_imm64(9, 0x94D049BB133111EB)
    asm.mul(0, 0, 9)
    asm.lsr_imm(9, 0, 31)
    asm.eor_reg(0, 0, 9)
    asm.ret()

    # _prng_seed(x0=seed) -> initializes ctx[CTX_RNG_S0..S3, HAS_SPARE]
    asm.label("_prng_seed")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.mov(19, 0)
    asm.mov_imm64(20, 0x9E3779B97F4A7C15)
    for off in (CTX_RNG_S0, CTX_RNG_S1, CTX_RNG_S2, CTX_RNG_S3):
        asm.add(19, 19, 20)
        asm.mov(0, 19)
        asm.bl("_splitmix64_mix")
        asm.str(0, 28, off)
    asm.movz(9, 0)
    asm.str(9, 28, CTX_RNG_HAS_SPARE)
    asm.str(9, 28, CTX_RNG_SPARE)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _xoshiro_next() -> x0  (clobbers x0-x5)
    asm.label("_xoshiro_next")
    asm.ldr(1, 28, CTX_RNG_S0)
    asm.ldr(2, 28, CTX_RNG_S1)
    asm.ldr(3, 28, CTX_RNG_S2)
    asm.ldr(4, 28, CTX_RNG_S3)
    # result = rotl64(s1 * 5, 7) * 9
    asm.add(0, 2, 2, shift_lsl=2)  # s1 * 5
    asm.ror_imm(0, 0, 57)  # rotl(7) = ror(57)
    asm.add(0, 0, 0, shift_lsl=3)  # * 9
    # t = s1 << 17
    asm.lsl_imm(5, 2, 17)
    asm.eor_reg(3, 3, 1)  # s2 ^= s0
    asm.eor_reg(4, 4, 2)  # s3 ^= s1
    asm.eor_reg(2, 2, 3)  # s1 ^= s2
    asm.eor_reg(1, 1, 4)  # s0 ^= s3
    asm.eor_reg(3, 3, 5)  # s2 ^= t
    asm.ror_imm(4, 4, 19)  # rotl(45) = ror(19)
    asm.str(1, 28, CTX_RNG_S0)
    asm.str(2, 28, CTX_RNG_S1)
    asm.str(3, 28, CTX_RNG_S2)
    asm.str(4, 28, CTX_RNG_S3)
    asm.ret()

    # _prng_uniform() -> d0 in [0, 1)
    asm.label("_prng_uniform")
    asm.stp_pre(FP, LR, SP, -16)
    asm.bl("_xoshiro_next")
    asm.lsr_imm(0, 0, 11)
    asm.ucvtf_d_x(0, 0)
    asm.ldr_d_lit(1, "c_inv2p53")
    asm.fmul_d(0, 0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _prng_normal() -> d0 ~ N(0, 1) via NEON 2-wide Marsaglia Polar (inlined xoshiro256**!)
    asm.label("_prng_normal")
    asm.ldr(9, 28, CTX_RNG_HAS_SPARE)
    asm.cbz(9, "_pn_draw")
    asm.movz(9, 0)
    asm.str(9, 28, CTX_RNG_HAS_SPARE)
    asm.ldr_d(0, 28, CTX_RNG_SPARE)
    asm.ret()

    asm.label("_pn_draw")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.str_d(10, SP, 16)

    # Keep xoshiro state s0..s3 register-resident in x1..x4 across reject loop!
    asm.ldr(1, 28, CTX_RNG_S0)
    asm.ldr(2, 28, CTX_RNG_S1)
    asm.ldr(3, 28, CTX_RNG_S2)
    asm.ldr(4, 28, CTX_RNG_S3)
    asm.ldr_d_lit(6, "c_inv2p53")
    asm.ldr_d_lit(7, "c_two")
    asm.ldr_d_lit(5, "c_one")

    asm.label("_pn_loop")
    # Inline xoshiro step 1 -> d8 = u1
    asm.add(0, 2, 2, shift_lsl=2)
    asm.ror_imm(0, 0, 57)
    asm.add(0, 0, 0, shift_lsl=3)
    asm.lsl_imm(9, 2, 17)
    asm.eor_reg(3, 3, 1)
    asm.eor_reg(4, 4, 2)
    asm.eor_reg(2, 2, 3)
    asm.eor_reg(1, 1, 4)
    asm.eor_reg(3, 3, 9)
    asm.ror_imm(4, 4, 19)
    asm.lsr_imm(0, 0, 11)
    asm.ucvtf_d_x(8, 0)
    asm.fmul_d(8, 8, 6)
    asm.fmul_d(8, 8, 7)
    asm.fsub_d(8, 8, 5)

    # Inline xoshiro step 2 -> d9 = u2
    asm.add(0, 2, 2, shift_lsl=2)
    asm.ror_imm(0, 0, 57)
    asm.add(0, 0, 0, shift_lsl=3)
    asm.lsl_imm(9, 2, 17)
    asm.eor_reg(3, 3, 1)
    asm.eor_reg(4, 4, 2)
    asm.eor_reg(2, 2, 3)
    asm.eor_reg(1, 1, 4)
    asm.eor_reg(3, 3, 9)
    asm.ror_imm(4, 4, 19)
    asm.lsr_imm(0, 0, 11)
    asm.ucvtf_d_x(9, 0)
    asm.fmul_d(9, 9, 6)
    asm.fmul_d(9, 9, 7)
    asm.fsub_d(9, 9, 5)

    # Pack [u1, u2] into v0, compute s = u1^2 + u2^2 via NEON fmul.2d + faddp.2d
    asm.fmov_d(0, 8)
    asm.ins_d_from_d0(0, 1, 9)
    asm.fmul_2d(1, 0, 0)
    asm.faddp_d(10, 1)  # d10 = s
    asm.fcmp_d_zero(10)
    asm.b_cond("le", "_pn_loop")
    asm.fcmp_d(10, 5)
    asm.b_cond("ge", "_pn_loop")

    # Save updated xoshiro state once
    asm.str(1, 28, CTX_RNG_S0)
    asm.str(2, 28, CTX_RNG_S1)
    asm.str(3, 28, CTX_RNG_S2)
    asm.str(4, 28, CTX_RNG_S3)

    # ln(s)
    asm.fmov_d(0, 10)
    asm.bl("_log_f64")
    # NEON 2-wide fac = sqrt(-2 * ln(s) / s), [z0, z1] = [u1, u2] * [fac, fac]
    asm.ldr_d_lit(1, "c_neg_two")
    asm.fmul_d(0, 0, 1)  # -2 * ln(s)
    asm.dup_2d_elem0(2, 0)  # [-2 ln s, -2 ln s]
    asm.dup_2d_elem0(3, 10)  # [s, s]
    asm.fdiv_2d(2, 2, 3)  # [-2 ln s / s, ...]
    asm.fsqrt_2d(2, 2)  # [fac, fac]
    asm.fmov_d(0, 8)
    asm.ins_d_from_d0(0, 1, 9)  # [u1, u2]
    asm.fmul_2d(0, 0, 2)  # [z0, z1]

    asm.umov_x_d1(9, 0)  # lane 1 raw bits -> spare
    asm.str(9, 28, CTX_RNG_SPARE)
    asm.movz(9, 1)
    asm.str(9, 28, CTX_RNG_HAS_SPARE)

    asm.ldr_d(10, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _prng_chisq(d0=dof >= 2) -> d0 ~ chi2(dof) via exact Marsaglia-Tsang (2000)
    asm.label("_prng_chisq")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 48)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)

    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(8, 0, 1)  # a = 0.5 * dof
    asm.ldr_d_lit(1, "c_third")
    asm.fsub_d(8, 8, 1)  # d8 = d = a - 1/3
    asm.ldr_d_lit(1, "c_nine")
    asm.fmul_d(9, 8, 1)
    asm.fsqrt_d(9, 9)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(9, 1, 9)  # d9 = c = 1 / sqrt(9*d)

    asm.label("_pc_loop")
    asm.bl("_prng_normal")
    asm.fmov_d(10, 0)  # d10 = z
    asm.ldr_d_lit(1, "c_one")
    asm.fmadd_d(11, 9, 10, 1)  # t = 1 + c*z
    asm.fcmp_d_zero(11)
    asm.b_cond("le", "_pc_loop")
    asm.fmul_d(1, 11, 11)
    asm.fmul_d(11, 1, 11)  # d11 = v = t^3

    asm.bl("_prng_uniform")
    asm.fmov_d(12, 0)  # d12 = u
    asm.fcmp_d_zero(12)
    asm.b_cond("le", "_pc_loop")

    # Fast squeeze: u < 1 - 0.0331 * z^4
    asm.fmul_d(13, 10, 10)  # d13 = z^2
    asm.fmul_d(1, 13, 13)  # z^4
    asm.ldr_d_lit(2, "c_mt_squeeze")
    asm.ldr_d_lit(3, "c_one")
    asm.fmsub_d(1, 2, 1, 3)  # 1 - 0.0331*z^4
    asm.fcmp_d(12, 1)
    asm.b_cond("lt", "_pc_accept")

    # Exact check: ln(u) < 0.5*z^2 + d*(1 - v + ln(v))
    asm.fmov_d(0, 12)
    asm.bl("_log_f64")
    asm.fmov_d(12, 0)  # d12 = ln(u)
    asm.fmov_d(0, 11)
    asm.bl("_log_f64")  # d0 = ln(v)
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(1, 1, 11)  # 1 - v
    asm.fadd_d(0, 0, 1)  # 1 - v + ln(v)
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(2, 2, 13)  # 0.5 * z^2
    asm.fmadd_d(0, 8, 0, 2)  # rhs
    asm.fcmp_d(12, 0)
    asm.b_cond("ge", "_pc_loop")

    asm.label("_pc_accept")
    asm.ldr_d_lit(1, "c_two")
    asm.fmul_d(0, 8, 11)  # d * v
    asm.fmul_d(0, 0, 1)  # 2 * d * v

    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 48)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_quickselect_routines(asm: Arm64Asm) -> None:
    """Emit O(n) iterative 3-way Dutch National Flag Quickselect + NEON mean/quantile summary."""

    # _qselect_f64(x0=arr, x1=lo, x2=hi, x3=k) -> d0 = a[k]
    asm.label("_qselect_f64")
    asm.label("_qs_outer")
    asm.cmp(1, 2)
    asm.b_cond("hs", "_qs_done")

    # mid = lo + ((hi - lo) >> 1)
    asm.sub(9, 2, 1)
    asm.lsr_imm(9, 9, 1)
    asm.add(9, 1, 9)
    asm.ldr_d_reg_lsl3(0, 0, 1)  # x = a[lo]
    asm.ldr_d_reg_lsl3(1, 0, 9)  # y = a[mid]
    asm.ldr_d_reg_lsl3(2, 0, 2)  # z = a[hi]
    # Branchless median-of-3 via min/max network:
    # (d0, d1) = minmax(d0, d1); d1 = min(d1, d2); pivot = max(d0, d1)
    asm.fcmp_d(0, 1)
    asm.fcsel_d(3, 0, 1, "le")  # min(x,y)
    asm.fcsel_d(4, 1, 0, "le")  # max(x,y)
    asm.fcmp_d(4, 2)
    asm.fcsel_d(4, 4, 2, "le")  # min(max(x,y), z)
    asm.fcmp_d(3, 4)
    asm.fcsel_d(5, 4, 3, "le")  # d5 = pivot = median(x, y, z)

    asm.mov(10, 1)  # lt = lo
    asm.mov(11, 1)  # i = lo
    asm.mov(12, 2)  # gt = hi
    asm.b("_qs_part_cmp")

    asm.label("_qs_lt")
    asm.ldr_d_reg_lsl3(1, 0, 10)
    asm.str_d_reg_lsl3(1, 0, 11)
    asm.str_d_reg_lsl3(0, 0, 10)
    asm.add_imm(10, 10, 1)
    asm.label("_qs_eq")
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 12)
    asm.b_cond("hi", "_qs_part_done")
    asm.label("_qs_part_cmp")
    asm.ldr_d_reg_lsl3(0, 0, 11)  # v = a[i]
    asm.fcmp_d(0, 5)
    asm.b_cond("mi", "_qs_lt")  # Strictly ordered < (never treats NaN as LT)
    asm.b_cond("le", "_qs_eq")  # == or NaN advances i; strictly ordered > falls through

    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.str_d_reg_lsl3(1, 0, 11)
    asm.str_d_reg_lsl3(0, 0, 12)
    asm.cbz(12, "_qs_part_done")
    asm.sub_imm(12, 12, 1)
    asm.cmp(11, 12)
    asm.b_cond("ls", "_qs_part_cmp")

    asm.label("_qs_part_done")
    asm.cmp(3, 10)
    asm.b_cond("lo", "_qs_go_left")
    asm.cmp(3, 12)
    asm.b_cond("hi", "_qs_go_right")
    asm.fmov_d(0, 5)
    asm.ret()

    asm.label("_qs_go_left")
    asm.cbz(10, "_qs_done")
    asm.sub_imm(2, 10, 1)
    asm.b("_qs_outer")

    asm.label("_qs_go_right")
    asm.add_imm(1, 12, 1)
    asm.b("_qs_outer")

    asm.label("_qs_done")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    asm.ret()

    # _lin_q_bound(x0=arr, x1=n, x2=lo_b, x3=hi_b, d0=q) -> d0=val, x0=idx
    asm.label("_lin_q_bound")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.sub_imm(SP, SP, 16)
    asm.stp_d(8, 9, SP, 0)

    asm.mov(19, 0)  # arr
    asm.mov(20, 1)  # n
    asm.mov(21, 3)  # hi_b

    asm.sub_imm(9, 20, 1)
    asm.ucvtf_d_x(1, 9)  # (double)(n-1)
    asm.fmul_d(1, 0, 1)  # pos
    asm.fcvtms_x_d(22, 1)  # idx = floor(pos)
    asm.ucvtf_d_x(2, 22)
    asm.fsub_d(8, 1, 2)  # d8 = frac

    asm.mov(0, 19)
    asm.mov(1, 2)  # lo_b
    asm.mov(2, 21)  # hi_b
    asm.mov(3, 22)  # idx
    asm.bl("_qselect_f64")
    asm.fmov_d(9, 0)  # d9 = v0

    # If frac == 0 or idx + 1 >= n -> return v0
    asm.fcmp_d_zero(8)
    asm.b_cond("eq", "_lqb_exact")
    asm.add_imm(9, 22, 1)
    asm.cmp(9, 20)
    asm.b_cond("hs", "_lqb_exact")

    # Scan minimum over a[idx+1 .. hi_b] (if idx+1 > hi_b, scan up to n-1)
    asm.mov(10, 21)
    asm.cmp(9, 10)
    asm.b_cond("ls", "_lqb_scan_start")
    asm.sub_imm(10, 20, 1)
    asm.label("_lqb_scan_start")
    asm.ldr_d_reg_lsl3(1, 19, 9)  # v1 = a[idx+1]
    asm.add_imm(9, 9, 1)
    asm.label("_lqb_scan")
    asm.cmp(9, 10)
    asm.b_cond("hi", "_lqb_interp")
    asm.ldr_d_reg_lsl3(2, 19, 9)
    asm.fcmp_d(2, 1)
    asm.fcsel_d(1, 2, 1, "lt")
    asm.add_imm(9, 9, 1)
    asm.b("_lqb_scan")

    asm.label("_lqb_interp")
    asm.fsub_d(1, 1, 9)  # v1 - v0
    asm.fmadd_d(9, 8, 1, 9)  # v0 + frac*(v1 - v0)

    asm.label("_lqb_exact")
    asm.fmov_d(0, 9)
    asm.mov(0, 22)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _summarize_series(x0=arr, x1=n, x2=out6)
    asm.label("_summarize_series")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # arr
    asm.mov(20, 1)  # n
    asm.mov(21, 2)  # out6

    # NEON 4-wide mean reduction
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(9, 19)
    asm.mov(10, 20)
    asm.label("_sum_l4")
    asm.cmp_imm(10, 4)
    asm.b_cond("lt", "_sum_l2")
    asm.ldp_q_post(2, 3, 9, 32)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 3)
    asm.sub_imm(10, 10, 4)
    asm.b("_sum_l4")
    asm.label("_sum_l2")
    asm.cmp_imm(10, 2)
    asm.b_cond("lt", "_sum_red")
    asm.ldr_q_post(2, 9, 16)
    asm.fadd_2d(0, 0, 2)
    asm.sub_imm(10, 10, 2)
    asm.label("_sum_red")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.cbz(10, "_sum_div")
    asm.ldr_d(2, 9, 0)
    asm.fadd_d(0, 0, 2)
    asm.label("_sum_div")
    asm.ucvtf_d_x(1, 20)
    asm.fdiv_d(0, 0, 1)
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_sum_mean_ok")
    emit_exit(asm, 12)
    asm.label("_sum_mean_ok")
    asm.str_d(0, 21, 40)  # out6[5] = mean

    asm.sub_imm(22, 20, 1)  # n - 1
    # p50 on [0, n-1] -> x23 = i50
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(2, 0)
    asm.mov(3, 22)
    asm.ldr_d_lit(0, "c_q50")
    asm.bl("_lin_q_bound")
    asm.str_d(0, 21, 16)  # out6[2] = p50
    asm.mov(23, 0)  # i50

    # p16 on [0, min(i50+1, n-1)] -> x24 = i16
    asm.add_imm(3, 23, 1)
    asm.cmp(3, 22)
    asm.csel(3, 3, 22, "ls")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(2, 0)
    asm.ldr_d_lit(0, "c_q16")
    asm.bl("_lin_q_bound")
    asm.str_d(0, 21, 8)  # out6[1] = p16
    asm.mov(24, 0)  # i16

    # p05 on [0, min(i16+1, n-1)]
    asm.add_imm(3, 24, 1)
    asm.cmp(3, 22)
    asm.csel(3, 3, 22, "ls")
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(2, 0)
    asm.ldr_d_lit(0, "c_q05")
    asm.bl("_lin_q_bound")
    asm.str_d(0, 21, 0)  # out6[0] = p05

    # p84 on [i50, n-1] -> x24 = i84
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(2, 23)
    asm.mov(3, 22)
    asm.ldr_d_lit(0, "c_q84")
    asm.bl("_lin_q_bound")
    asm.str_d(0, 21, 24)  # out6[3] = p84
    asm.mov(24, 0)  # i84

    # p95 on [i84, n-1]
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(2, 24)
    asm.mov(3, 22)
    asm.ldr_d_lit(0, "c_q95")
    asm.bl("_lin_q_bound")
    asm.str_d(0, 21, 32)  # out6[4] = p95

    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_add_prior_and_dummy_rss(asm: Arm64Asm) -> None:
    """Helper subroutine _add_prior_dummy_rss(d0=w_soc, d1=w_sur, x0=has_soc, x1=has_sur).

    Adds (B_tmp - B0)' Omega_0^{-1} (B_tmp - B0) + w_soc * RSS_soc(B_tmp) + w_sur * RSS_sur(B_tmp)
    into lower triangle of Psi_tmp (K x K), then symmetrizes Psi_tmp.
    """
    asm.label("_add_prior_dummy_rss")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.str_d(10, SP, 16)

    asm.fmov_d(8, 0)  # d8 = w_soc
    asm.fmov_d(9, 1)  # d9 = w_sur
    asm.mov(25, 0)  # x25 = has_soc
    asm.mov(26, 1)  # x26 = has_sur

    asm.ldr(19, 28, CTX_K)  # K
    asm.ldr(20, 28, CTX_M)  # M
    asm.ldr(21, 28, CTX_B_TMP)  # B_tmp
    asm.ldr(22, 28, CTX_PSI_TMP)  # Psi_tmp

    # 1. Prior quadratic form: sum_{m=0..M-1} omega_inv[m] * dB[m,a] * dB[m,b]
    asm.ldr(23, 28, CTX_OMEGA_INV)
    asm.ldr(24, 28, CTX_PRIOR_DELTA)
    asm.movz(0, 0)  # m = 0
    asm.label("_pdr_m")
    asm.cmp(0, 20)
    asm.b_cond("ge", "_pdr_soc")
    asm.ldr_d_reg_lsl3(0, 23, 0)  # oi = omega_inv[m]
    asm.mul(1, 0, 19)  # m*K
    asm.movz(2, 0)  # a = 0
    asm.label("_pdr_a")
    asm.cmp(2, 19)
    asm.b_cond("ge", "_pdr_m_next")
    asm.add(3, 1, 2)
    asm.ldr_d_reg_lsl3(1, 21, 3)  # B_tmp[m,a]
    asm.cmp(0, 2)
    asm.b_cond("ne", "_pdr_da_ok")
    asm.ldr_d_reg_lsl3(2, 24, 2)
    asm.fsub_d(1, 1, 2)
    asm.label("_pdr_da_ok")
    asm.fmul_d(1, 1, 0)  # oida = oi * da
    asm.mul(4, 2, 19)  # a*K
    asm.movz(5, 0)  # b = 0
    asm.label("_pdr_b")
    asm.cmp(5, 2)
    asm.b_cond("gt", "_pdr_a_next")
    asm.add(6, 1, 5)
    asm.ldr_d_reg_lsl3(2, 21, 6)  # B_tmp[m,b]
    asm.cmp(0, 5)
    asm.b_cond("ne", "_pdr_db_ok")
    asm.ldr_d_reg_lsl3(3, 24, 5)
    asm.fsub_d(2, 2, 3)
    asm.label("_pdr_db_ok")
    asm.add(7, 4, 5)  # a*K + b
    asm.ldr_d_reg_lsl3(3, 22, 7)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 22, 7)
    asm.add_imm(5, 5, 1)
    asm.b("_pdr_b")
    asm.label("_pdr_a_next")
    asm.add_imm(2, 2, 1)
    asm.b("_pdr_a")
    asm.label("_pdr_m_next")
    asm.add_imm(0, 0, 1)
    asm.b("_pdr_m")

    # 2. BGR (2010) eq. (9) SOC dummy residuals (K rows): diag(delta_i * ybar0_i) / mu
    asm.label("_pdr_soc")
    asm.cbz(25, "_pdr_sur")
    asm.ldr(23, 28, CTX_YBAR0)
    asm.ldr(24, 28, CTX_P)  # p
    asm.ldr(14, 28, CTX_PRIOR_DELTA)
    asm.ldr(15, 28, CTX_E_SUR)  # reuse e_sur[K] scratch for row i residuals ea[0..K-1]!
    asm.movz(0, 0)  # i = 0
    asm.label("_soc_i")
    asm.cmp(0, 19)
    asm.b_cond("ge", "_pdr_sur")
    asm.ldr_d_reg_lsl3(10, 23, 0)  # ybar0[i]
    asm.ldr_d_reg_lsl3(0, 14, 0)  # prior_delta[i]
    asm.fmul_d(10, 10, 0)  # d10 = delta_i * ybar0[i]
    # Compute ea[a] = ((i==a ? 1 : 0) - sum_{lag=0..p-1} B_tmp[(lag*K+i)*K + a]) * (delta_i * ybar0[i])
    asm.movz(1, 0)  # a = 0
    asm.label("_soc_ea_a")
    asm.cmp(1, 19)
    asm.b_cond("ge", "_soc_outer")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(2, 0)  # lag = 0
    asm.label("_soc_lag")
    asm.cmp(2, 24)
    asm.b_cond("ge", "_soc_lag_done")
    asm.mul(3, 2, 19)
    asm.add(3, 3, 0)  # lag*K + i
    asm.mul(3, 3, 19)
    asm.add(3, 3, 1)  # (lag*K+i)*K + a
    asm.ldr_d_reg_lsl3(1, 21, 3)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(2, 2, 1)
    asm.b("_soc_lag")
    asm.label("_soc_lag_done")
    asm.ldr_d_lit(1, "c_zero")
    asm.ldr_d_lit(2, "c_one")
    asm.cmp(0, 1)
    asm.fcsel_d(1, 2, 1, "eq")
    asm.fsub_d(0, 1, 0)
    asm.fmul_d(0, 0, 10)  # ea
    asm.str_d_reg_lsl3(0, 15, 1)
    asm.add_imm(1, 1, 1)
    asm.b("_soc_ea_a")

    # Outer product Psi_tmp[a, b] += w_soc * ea[a] * ea[b]
    asm.label("_soc_outer")
    asm.movz(1, 0)  # a = 0
    asm.label("_soc_oa")
    asm.cmp(1, 19)
    asm.b_cond("ge", "_soc_i_next")
    asm.ldr_d_reg_lsl3(0, 15, 1)
    asm.fmul_d(0, 0, 8)  # w_soc * ea[a]
    asm.mul(3, 1, 19)
    asm.movz(2, 0)  # b = 0
    asm.label("_soc_ob")
    asm.cmp(2, 1)
    asm.b_cond("gt", "_soc_oa_next")
    asm.ldr_d_reg_lsl3(1, 15, 2)
    asm.add(4, 3, 2)
    asm.ldr_d_reg_lsl3(2, 22, 4)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 22, 4)
    asm.add_imm(2, 2, 1)
    asm.b("_soc_ob")
    asm.label("_soc_oa_next")
    asm.add_imm(1, 1, 1)
    asm.b("_soc_oa")

    asm.label("_soc_i_next")
    asm.add_imm(0, 0, 1)
    asm.b("_soc_i")

    # 3. SUR dummy residual (1 row) if has_sur != 0
    asm.label("_pdr_sur")
    asm.cbz(26, "_pdr_sym")
    asm.ldr(23, 28, CTX_YBAR0)
    asm.ldr(24, 28, CTX_P)
    asm.ldr(15, 28, CTX_E_SUR)
    asm.mul(14, 19, 24)  # K*p

    asm.movz(0, 0)  # a = 0
    asm.label("_sur_a")
    asm.cmp(0, 19)
    asm.b_cond("ge", "_sur_outer")
    asm.mul(1, 14, 19)
    asm.add(1, 1, 0)
    asm.ldr_d_reg_lsl3(0, 21, 1)  # pred = B_tmp[K*p, a]
    asm.movz(2, 0)  # lag = 0
    asm.label("_sur_lag")
    asm.cmp(2, 24)
    asm.b_cond("ge", "_sur_lag_done")
    asm.movz(3, 0)  # j = 0
    asm.label("_sur_j")
    asm.cmp(3, 19)
    asm.b_cond("ge", "_sur_lag_next")
    asm.ldr_d_reg_lsl3(1, 23, 3)  # ybar0[j]
    asm.mul(4, 2, 19)
    asm.add(4, 4, 3)
    asm.mul(4, 4, 19)
    asm.add(4, 4, 0)
    asm.ldr_d_reg_lsl3(2, 21, 4)  # B_tmp[(lag*K+j)*K + a]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(3, 3, 1)
    asm.b("_sur_j")
    asm.label("_sur_lag_next")
    asm.add_imm(2, 2, 1)
    asm.b("_sur_lag")
    asm.label("_sur_lag_done")
    asm.ldr_d_reg_lsl3(1, 23, 0)  # ybar0[a]
    asm.fsub_d(0, 1, 0)  # e_sur[a] = ybar0[a] - pred
    asm.str_d_reg_lsl3(0, 15, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_sur_a")

    asm.label("_sur_outer")
    asm.movz(0, 0)  # a = 0
    asm.label("_sur_oa")
    asm.cmp(0, 19)
    asm.b_cond("ge", "_pdr_sym")
    asm.ldr_d_reg_lsl3(0, 15, 0)
    asm.fmul_d(0, 0, 9)  # w_sur * e_sur[a]
    asm.mul(2, 0, 19)
    asm.movz(1, 0)  # b = 0
    asm.label("_sur_ob")
    asm.cmp(1, 0)
    asm.b_cond("gt", "_sur_oa_next")
    asm.ldr_d_reg_lsl3(1, 15, 1)
    asm.add(3, 2, 1)
    asm.ldr_d_reg_lsl3(2, 22, 3)
    asm.fmadd_d(2, 0, 1, 2)
    asm.str_d_reg_lsl3(2, 22, 3)
    asm.add_imm(1, 1, 1)
    asm.b("_sur_ob")
    asm.label("_sur_oa_next")
    asm.add_imm(0, 0, 1)
    asm.b("_sur_oa")

    # 4. Symmetrize Psi_tmp[a, b] = Psi_tmp[b, a] for b > a
    asm.label("_pdr_sym")
    asm.movz(0, 0)
    asm.label("_psym_a")
    asm.cmp(0, 19)
    asm.b_cond("ge", "_pdr_ret")
    asm.add_imm(1, 0, 1)
    asm.label("_psym_b")
    asm.cmp(1, 19)
    asm.b_cond("ge", "_psym_a_next")
    asm.mul(2, 1, 19)
    asm.add(2, 2, 0)  # b*K + a
    asm.ldr_d_reg_lsl3(0, 22, 2)
    asm.mul(3, 0, 19)
    asm.add(3, 3, 1)  # a*K + b
    asm.str_d_reg_lsl3(0, 22, 3)
    asm.add_imm(1, 1, 1)
    asm.b("_psym_b")
    asm.label("_psym_a_next")
    asm.add_imm(0, 0, 1)
    asm.b("_psym_a")

    asm.label("_pdr_ret")
    asm.ldr_d(10, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_eval_grid_point(asm: Arm64Asm) -> None:
    """Emit _eval_grid_point(d0=lam, d1=alpha, d2=mu, d3=delta_sur, x0=save_post) -> x0=err, d0=lml, d1=d_post."""
    asm.label("_eval_grid_point")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    # Save args: d8=lam, d9=alpha, d10=w_soc, d11=w_sur, x27=save_post (wait: save x27!)
    asm.stp_pre(27, 28, SP, -16)  # keep SP 16-byte aligned, save x27
    asm.mov(27, 0)  # x27 = save_posterior
    asm.fmov_d(8, 0)  # lam
    asm.fmov_d(9, 1)  # alpha

    # Compute w_soc, has_soc (x25) and w_sur, has_sur (x26)
    asm.movz(25, 0)
    asm.ldr_d_lit(10, "c_zero")
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_eg_no_soc")
    asm.movz(25, 1)
    asm.fmul_d(4, 2, 2)
    asm.ldr_d_lit(5, "c_one")
    asm.fdiv_d(10, 5, 4)  # d10 = w_soc = 1 / mu^2
    asm.label("_eg_no_soc")

    asm.movz(26, 0)
    asm.ldr_d_lit(11, "c_zero")
    asm.fcmp_d_zero(3)
    asm.b_cond("le", "_eg_no_sur")
    asm.movz(26, 1)
    asm.fmul_d(4, 3, 3)
    asm.ldr_d_lit(5, "c_one")
    asm.fdiv_d(11, 5, 4)  # d11 = w_sur = 1 / delta_sur^2
    asm.label("_eg_no_sur")

    asm.ldr(19, 28, CTX_K)  # K
    asm.ldr(20, 28, CTX_P)  # p
    asm.ldr(21, 28, CTX_M)  # M

    # 1. Fill omega_inv[0..M-1]
    asm.fmul_d(4, 8, 8)
    asm.ldr_d_lit(5, "c_one")
    asm.fdiv_d(8, 5, 4)  # d8 = inv_lam2 = 1 / lam^2
    asm.ldr(22, 28, CTX_OMEGA_INV)
    asm.ldr(23, 28, CTX_PSI)

    asm.movz(24, 1)  # lag = 1..p
    asm.label("_eg_om_lag")
    asm.cmp(24, 20)
    asm.b_cond("gt", "_eg_om_int")
    asm.ldr_d_lit(0, "c_one")
    asm.cmp_imm(24, 1)
    asm.b_cond("eq", "_eg_om_pow_ok")
    asm.ucvtf_d_x(0, 24)
    asm.bl("_log_f64")
    asm.fmul_d(0, 0, 9)  # alpha * ln(lag)
    asm.bl("_exp_f64")
    asm.label("_eg_om_pow_ok")
    asm.fmul_d(0, 0, 8)  # scale = lag^alpha / lam^2
    asm.sub_imm(9, 24, 1)
    asm.mul(9, 9, 19)  # (lag-1)*K
    asm.movz(10, 0)  # j = 0..K-1
    asm.label("_eg_om_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_eg_om_lag_next")
    asm.ldr_d_reg_lsl3(1, 23, 10)  # psi[j]
    asm.fmul_d(1, 1, 0)
    asm.add(11, 9, 10)
    asm.str_d_reg_lsl3(1, 22, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_eg_om_j")
    asm.label("_eg_om_lag_next")
    asm.add_imm(24, 24, 1)
    asm.b("_eg_om_lag")

    asm.label("_eg_om_int")
    asm.ldr_d(1, 28, CTX_VC_INT)
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(0, 0, 1)
    asm.mul(9, 19, 20)  # K*p
    asm.str_d_reg_lsl3(0, 22, 9)

    # Compute d_pr (d8) and d_post (d9) (reusing d8, d9 now that lam/alpha are done!)
    asm.ldr(9, 28, CTX_D0)
    asm.cbz(25, "_eg_td_nosoc")
    asm.add(9, 9, 19)
    asm.label("_eg_td_nosoc")
    asm.add(9, 9, 26)  # d_pr_int = d0 + T_d
    asm.ucvtf_d_x(8, 9)  # d8 = d_pr
    asm.ldr(10, 28, CTX_T_EFF)
    asm.add(9, 9, 10)
    asm.ucvtf_d_x(9, 9)  # d9 = d_post

    # 2. V_pr^{-1} = w_soc * P_soc1 + w_sur * P_sur1 + diag(omega_inv)
    asm.ldr(0, 28, CTX_V_MAT)
    asm.ldr(1, 28, CTX_P_SOC1)
    asm.ldr(2, 28, CTX_P_SUR1)
    asm.mul(3, 21, 21)
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 11)
    asm.bl("_lincomb2_neon")

    asm.ldr(9, 28, CTX_V_MAT)
    asm.movz(10, 0)
    asm.label("_eg_vpr_diag")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_eg_rpr")
    asm.mul(11, 10, 21)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_eg_vpr_diag")

    # R_pr = w_soc * Q_soc1 + w_sur * Q_sur1 + omega_inv * B0
    asm.label("_eg_rpr")
    asm.ldr(0, 28, CTX_R_MAT)
    asm.ldr(1, 28, CTX_Q_SOC1)
    asm.ldr(2, 28, CTX_Q_SUR1)
    asm.mul(3, 21, 19)
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 11)
    asm.bl("_lincomb2_neon")

    asm.ldr(9, 28, CTX_R_MAT)
    asm.ldr(12, 28, CTX_PRIOR_DELTA)
    asm.movz(10, 0)
    asm.label("_eg_rpr_b0")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_eg_chol_vpr")
    asm.mul(11, 10, 19)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 9, 11)
    asm.ldr_d_reg_lsl3(1, 22, 10)
    asm.ldr_d_reg_lsl3(2, 12, 10)
    asm.fmadd_d(0, 1, 2, 0)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_eg_rpr_b0")

    # Cholesky(V_pr^{-1}) -> logdet_Vpr_half (d12)
    asm.label("_eg_chol_vpr")
    asm.ldr(0, 28, CTX_V_MAT)
    asm.ldr(1, 28, CTX_L_MAT)
    asm.mov(2, 21)
    asm.bl("_cholesky_lower")
    asm.cbnz(0, "_eg_fail")

    asm.ldr_d_lit(12, "c_zero")
    asm.movz(24, 0)
    asm.ldr(22, 28, CTX_L_MAT)
    asm.label("_eg_ld_vpr")
    asm.cmp(24, 21)
    asm.b_cond("ge", "_eg_solve_bpr")
    asm.mul(9, 24, 21)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.bl("_log_f64")
    asm.fadd_d(12, 12, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_ld_vpr")

    asm.label("_eg_solve_bpr")
    asm.ldr(0, 28, CTX_L_MAT)
    asm.ldr(1, 28, CTX_R_MAT)
    asm.ldr(2, 28, CTX_B_TMP)
    asm.mov(3, 21)
    asm.mov(4, 19)
    asm.bl("_chol_solve_mat")

    # Psi_pr = diag(psi) + prior_dummy_rss(B_pr)
    asm.ldr(0, 28, CTX_PSI_TMP)
    asm.mul(1, 19, 19)
    asm.bl("_zero_mem")
    asm.ldr(9, 28, CTX_PSI_TMP)
    asm.movz(10, 0)
    asm.label("_eg_ppr_init")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_eg_ppr_rss")
    asm.mul(11, 10, 19)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 23, 10)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_eg_ppr_init")

    asm.label("_eg_ppr_rss")
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 11)
    asm.mov(0, 25)
    asm.mov(1, 26)
    asm.bl("_add_prior_dummy_rss")

    asm.ldr(0, 28, CTX_PSI_TMP)
    asm.ldr(1, 28, CTX_L_PSI)
    asm.mov(2, 19)
    asm.bl("_cholesky_lower")
    asm.cbnz(0, "_eg_fail")

    # logdet_Ppr_half -> d13
    asm.ldr_d_lit(13, "c_zero")
    asm.movz(24, 0)
    asm.ldr(22, 28, CTX_L_PSI)
    asm.label("_eg_ld_ppr")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_eg_vpost")
    asm.mul(9, 24, 19)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.bl("_log_f64")
    asm.fadd_d(13, 13, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_ld_ppr")

    # 3. Full posterior: V_post^{-1} += P_data, R_post += Q_data
    asm.label("_eg_vpost")
    asm.ldr(0, 28, CTX_V_MAT)
    asm.ldr(1, 28, CTX_P_DATA)
    asm.mul(2, 21, 21)
    asm.bl("_vadd_inplace_neon")

    asm.ldr(0, 28, CTX_R_MAT)
    asm.ldr(1, 28, CTX_Q_DATA)
    asm.mul(2, 21, 19)
    asm.bl("_vadd_inplace_neon")

    asm.ldr(0, 28, CTX_V_MAT)
    asm.ldr(1, 28, CTX_L_MAT)
    asm.mov(2, 21)
    asm.bl("_cholesky_lower")
    asm.cbnz(0, "_eg_fail")

    # logdet_Vpost_half -> d14
    asm.ldr_d_lit(14, "c_zero")
    asm.movz(24, 0)
    asm.ldr(22, 28, CTX_L_MAT)
    asm.label("_eg_ld_vpost")
    asm.cmp(24, 21)
    asm.b_cond("ge", "_eg_solve_bpost")
    asm.mul(9, 24, 21)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.bl("_log_f64")
    asm.fadd_d(14, 14, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_ld_vpost")

    asm.label("_eg_solve_bpost")
    asm.ldr(0, 28, CTX_L_MAT)
    asm.ldr(1, 28, CTX_R_MAT)
    asm.ldr(2, 28, CTX_B_TMP)
    asm.mov(3, 21)
    asm.mov(4, 19)
    asm.bl("_chol_solve_mat")

    # Data residuals E_col = Y_col - X_col * B_post (NEON axpy_neg)
    asm.ldr(22, 28, CTX_T_PAD)
    asm.movz(24, 0)  # j = 0..K-1
    asm.label("_eg_res_j")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_eg_ete")
    asm.mul(9, 24, 22)
    asm.ldr(0, 28, CTX_E_COL)
    asm.add(0, 0, 9, shift_lsl=3)
    asm.ldr(1, 28, CTX_Y_COL)
    asm.add(1, 1, 9, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_copy_mem")

    asm.movz(20, 0)  # m = 0..M-1 (reuse x20 transiently; restore CTX_P if needed)
    asm.label("_eg_res_m")
    asm.cmp(20, 21)
    asm.b_cond("ge", "_eg_res_j_next")
    asm.mul(9, 20, 19)
    asm.add(9, 9, 24)
    asm.ldr(10, 28, CTX_B_TMP)
    asm.ldr_d_reg_lsl3(0, 10, 9)  # B_post[m, j]
    asm.mul(9, 24, 22)
    asm.ldr(0, 28, CTX_E_COL)
    asm.add(0, 0, 9, shift_lsl=3)
    asm.mul(10, 20, 22)
    asm.ldr(1, 28, CTX_X_COL)
    asm.add(1, 1, 10, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_axpy_neg_f64_neon")
    asm.add_imm(20, 20, 1)
    asm.b("_eg_res_m")
    asm.label("_eg_res_j_next")
    asm.add_imm(24, 24, 1)
    asm.b("_eg_res_j")

    # Psi_post lower = E'E + diag(psi) + prior_dummy_rss(B_post)
    asm.label("_eg_ete")
    asm.ldr(0, 28, CTX_PSI_TMP)
    asm.mul(1, 19, 19)
    asm.bl("_zero_mem")

    asm.movz(24, 0)  # a = 0..K-1
    asm.label("_eg_ete_a")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_eg_ppost_rss")
    asm.movz(20, 0)  # b = 0..a
    asm.label("_eg_ete_b")
    asm.cmp(20, 24)
    asm.b_cond("gt", "_eg_ete_diag")
    asm.ldr(9, 28, CTX_E_COL)
    asm.mul(10, 24, 22)
    asm.add(0, 9, 10, shift_lsl=3)
    asm.mul(11, 20, 22)
    asm.add(1, 9, 11, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 24, 19)
    asm.add(9, 9, 20)
    asm.ldr(10, 28, CTX_PSI_TMP)
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.add_imm(20, 20, 1)
    asm.b("_eg_ete_b")

    asm.label("_eg_ete_diag")
    asm.mul(9, 24, 19)
    asm.add(9, 9, 24)
    asm.ldr(10, 28, CTX_PSI_TMP)
    asm.ldr_d_reg_lsl3(0, 10, 9)
    asm.ldr_d_reg_lsl3(1, 23, 24)  # psi[a]
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_ete_a")

    asm.label("_eg_ppost_rss")
    asm.fmov_d(0, 10)
    asm.fmov_d(1, 11)
    asm.mov(0, 25)
    asm.mov(1, 26)
    asm.bl("_add_prior_dummy_rss")

    asm.ldr(0, 28, CTX_PSI_TMP)
    asm.ldr(1, 28, CTX_L_PSI)
    asm.mov(2, 19)
    asm.bl("_cholesky_lower")
    asm.cbnz(0, "_eg_fail")

    # logdet_Ppost_half -> d15
    asm.ldr_d_lit(15, "c_zero")
    asm.movz(24, 0)
    asm.ldr(22, 28, CTX_L_PSI)
    asm.label("_eg_ld_ppost")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_eg_lml")
    asm.mul(9, 24, 19)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.bl("_log_f64")
    asm.fadd_d(15, 15, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_ld_ppost")

    # 4. Exact closed-form log marginal likelihood!
    # lml = -0.5*T_eff*K*ln(pi) + sum_j [lgamma((d_post-j)/2) - lgamma((d_pr-j)/2)]
    #       - K*(d14 - d12) + d_pr*d13 - d_post*d15
    asm.label("_eg_lml")
    asm.ldr(9, 28, CTX_T_EFF)
    asm.mul(9, 9, 19)
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, "c_ln_pi")
    asm.fmul_d(0, 0, 1)
    asm.fneg_d(10, 0)  # d10 = -0.5*T_eff*K*ln(pi) (reusing d10, d11 now!)

    asm.fsub_d(1, 14, 12)  # logdet_Vpost_half - logdet_Vpr_half
    asm.ucvtf_d_x(2, 19)
    asm.fmsub_d(10, 2, 1, 10)  # -= K * (...)
    asm.fmadd_d(10, 8, 13, 10)  # += d_pr * logdet_Ppr_half
    asm.fmsub_d(10, 9, 15, 10)  # -= d_post * logdet_Ppost_half

    # Multivariate log-gamma difference
    asm.movz(24, 0)  # j = 0..K-1
    asm.label("_eg_lg_j")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_eg_lml_check")
    asm.ucvtf_d_x(1, 24)
    asm.fsub_d(0, 9, 1)  # d_post - j
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(0, 0, 2)
    asm.bl("_lgamma_f64")
    asm.fadd_d(10, 10, 0)

    asm.ucvtf_d_x(1, 24)
    asm.fsub_d(0, 8, 1)  # d_pr - j
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(0, 0, 2)
    asm.bl("_lgamma_f64")
    asm.fsub_d(10, 10, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_eg_lg_j")

    asm.label("_eg_lml_check")
    # Guard finiteness of log_ml (d10)
    asm.fmov_x_d(9, 10)
    asm.ubfx(11, 9, 52, 11)
    asm.cmp_imm(11, 0x7FF)
    asm.b_cond("eq", "_eg_fail")

    # If save_posterior == 1 (x27 != 0), save B_post, S_post, L_S_post, Sigma_mean, U_V, Omega_post
    asm.cbz(27, "_eg_ok")

    asm.ldr(0, 28, CTX_B_POST)
    asm.ldr(1, 28, CTX_B_TMP)
    asm.mul(2, 21, 19)
    asm.bl("_copy_mem")

    asm.ldr(0, 28, CTX_S_POST)
    asm.ldr(1, 28, CTX_PSI_TMP)
    asm.mul(2, 19, 19)
    asm.bl("_copy_mem")

    asm.ldr(0, 28, CTX_L_S_POST)
    asm.ldr(1, 28, CTX_L_PSI)
    asm.mul(2, 19, 19)
    asm.bl("_copy_mem")

    asm.ldr(0, 28, CTX_SIGMA_MEAN)
    asm.ldr(1, 28, CTX_S_POST)
    asm.mul(2, 19, 19)
    asm.bl("_copy_mem")
    asm.ucvtf_d_x(1, 19)
    asm.fsub_d(1, 9, 1)
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(1, 1, 2)  # d_post - K - 1
    asm.fdiv_d(0, 2, 1)
    asm.ldr(0, 28, CTX_SIGMA_MEAN)
    asm.mul(1, 19, 19)
    asm.bl("_scale_vec_neon")

    # L_inv = L_mat^{-1}
    asm.ldr(0, 28, CTX_L_MAT)
    asm.ldr(1, 28, CTX_L_INV)
    asm.mov(2, 21)
    asm.bl("_invert_lower")

    # U_V = L_inv' (transpose M x M)
    asm.ldr(22, 28, CTX_L_INV)
    asm.ldr(23, 28, CTX_U_V)
    asm.movz(24, 0)
    asm.label("_eg_uv_i")
    asm.cmp(24, 21)
    asm.b_cond("ge", "_eg_omega")
    asm.movz(20, 0)
    asm.label("_eg_uv_j")
    asm.cmp(20, 21)
    asm.b_cond("ge", "_eg_uv_i_next")
    asm.mul(9, 20, 21)
    asm.add(9, 9, 24)
    asm.ldr_d_reg_lsl3(0, 22, 9)
    asm.mul(10, 24, 21)
    asm.add(10, 10, 20)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(20, 20, 1)
    asm.b("_eg_uv_j")
    asm.label("_eg_uv_i_next")
    asm.add_imm(24, 24, 1)
    asm.b("_eg_uv_i")

    # Omega_post = U_V * U_V' (NEON dot)
    asm.label("_eg_omega")
    asm.ldr(22, 28, CTX_OMEGA_POST)
    asm.movz(24, 0)  # i = 0..M-1
    asm.label("_eg_om_i")
    asm.cmp(24, 21)
    asm.b_cond("ge", "_eg_ok")
    asm.movz(20, 0)  # j = 0..i
    asm.label("_eg_om_j2")
    asm.cmp(20, 24)
    asm.b_cond("gt", "_eg_om_i_next")
    # kstart = i (since j <= i)
    asm.mul(9, 24, 21)
    asm.add(9, 9, 24)
    asm.add(0, 23, 9, shift_lsl=3)
    asm.mul(10, 20, 21)
    asm.add(10, 10, 24)
    asm.add(1, 23, 10, shift_lsl=3)
    asm.sub(2, 21, 24)
    asm.bl("_dot_f64_neon")
    asm.mul(9, 24, 21)
    asm.add(9, 9, 20)
    asm.str_d_reg_lsl3(0, 22, 9)
    asm.mul(10, 20, 21)
    asm.add(10, 10, 24)
    asm.str_d_reg_lsl3(0, 22, 10)
    asm.add_imm(20, 20, 1)
    asm.b("_eg_om_j2")
    asm.label("_eg_om_i_next")
    asm.add_imm(24, 24, 1)
    asm.b("_eg_om_i")

    asm.label("_eg_ok")
    asm.fmov_d(0, 10)  # log_ml
    asm.fmov_d(1, 9)  # d_post
    asm.movz(0, 0)
    asm.b("_eg_ret")

    asm.label("_eg_fail")
    asm.movz(0, 1)

    asm.label("_eg_ret")
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_d(14, 15, SP, 48)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_stage3_posterior_sim(asm: Arm64Asm) -> None:
    """Emit Stage 3+4: exact NIW posterior simulation (Bartlett IW + Matrix-Normal + IRFs + Forecasts + Quantiles)."""
    asm.label("_run_posterior_sim")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)

    asm.ldr(0, 28, CTX_SEED)
    asm.bl("_prng_seed")

    asm.ldr(19, 28, CTX_K)  # K
    asm.ldr(20, 28, CTX_M)  # M
    asm.ldr(21, 28, CTX_N_DRAWS)  # n_draws
    asm.ldr_d(8, 28, CTX_D_POST_BEST)  # d8 = d_post_best

    asm.movz(22, 0)  # r = 0..n_draws-1
    asm.label("_sim_r")
    asm.cmp(22, 21)
    asm.b_cond("ge", "_sim_quantiles")

    # ---- 3a. Bartlett lower-triangular A_iw ----
    asm.ldr(0, 28, CTX_A_IW)
    asm.mul(1, 19, 19)
    asm.bl("_zero_mem")

    asm.ldr(23, 28, CTX_A_IW)
    asm.movz(24, 0)  # i = 0..K-1
    asm.label("_iw_i")
    asm.cmp(24, 19)
    asm.b_cond("ge", "_iw_solve")
    asm.ucvtf_d_x(1, 24)
    asm.fsub_d(0, 8, 1)  # d_post - i
    asm.bl("_prng_chisq")
    asm.fsqrt_d(0, 0)
    asm.mul(9, 24, 19)
    asm.add(9, 9, 24)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.movz(25, 0)  # j = 0..i-1
    asm.label("_iw_j")
    asm.cmp(25, 24)
    asm.b_cond("ge", "_iw_i_next")
    asm.bl("_prng_normal")
    asm.mul(9, 24, 19)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(25, 25, 1)
    asm.b("_iw_j")
    asm.label("_iw_i_next")
    asm.add_imm(24, 24, 1)
    asm.b("_iw_i")

    # Solve A_iw * X_iw = L_S_post' (forward substitution across K cols)
    asm.label("_iw_solve")
    asm.ldr(24, 28, CTX_X_IW)
    asm.ldr(25, 28, CTX_L_S_POST)
    asm.movz(26, 0)  # i = 0..K-1
    asm.label("_iws_i")
    asm.cmp(26, 19)
    asm.b_cond("ge", "_iw_sig")
    asm.mul(9, 26, 19)
    asm.add(10, 24, 9, shift_lsl=3)  # &X_iw[i*K]
    # Init row i with (L_S_post')[i, c] = (c >= i) ? L_S_post[c*K + i] : 0
    asm.movz(11, 0)
    asm.ldr_d_lit(0, "c_zero")
    asm.label("_iws_init")
    asm.cmp(11, 19)
    asm.b_cond("ge", "_iws_k_init")
    asm.cmp(11, 26)
    asm.b_cond("lt", "_iws_iz")
    asm.mul(12, 11, 19)
    asm.add(12, 12, 26)
    asm.ldr_d_reg_lsl3(1, 25, 12)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.b("_iws_inext")
    asm.label("_iws_iz")
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.label("_iws_inext")
    asm.add_imm(11, 11, 1)
    asm.b("_iws_init")

    asm.label("_iws_k_init")
    asm.movz(27, 0)  # k = 0..i-1
    asm.label("_iws_k")
    asm.cmp(27, 26)
    asm.b_cond("ge", "_iws_div")
    asm.mul(9, 26, 19)
    asm.add(9, 9, 27)
    asm.ldr_d_reg_lsl3(0, 23, 9)  # A_iw[i,k]
    asm.mul(9, 26, 19)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mul(10, 27, 19)
    asm.add(1, 24, 10, shift_lsl=3)
    asm.mov(2, 19)
    asm.bl("_axpy_neg_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_iws_k")

    asm.label("_iws_div")
    asm.mul(9, 26, 19)
    asm.add(9, 9, 26)
    asm.ldr_d_reg_lsl3(1, 23, 9)
    asm.ldr_d_lit(0, "c_one")
    asm.fdiv_d(0, 0, 1)
    asm.mul(9, 26, 19)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mov(1, 19)
    asm.bl("_scale_vec_neon")
    asm.add_imm(26, 26, 1)
    asm.b("_iws_i")

    # Sig_r = X_iw' * X_iw
    asm.label("_iw_sig")
    asm.ldr(23, 28, CTX_SIG_R)
    asm.movz(25, 0)  # a = 0..K-1
    asm.label("_sig_a")
    asm.cmp(25, 19)
    asm.b_cond("ge", "_iw_chol")
    asm.movz(26, 0)  # b = 0..a
    asm.label("_sig_b")
    asm.cmp(26, 25)
    asm.b_cond("gt", "_sig_a_next")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(27, 0)  # k = 0..K-1
    asm.label("_sig_k")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_sig_k_done")
    asm.mul(9, 27, 19)
    asm.add(10, 9, 25)
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.add(11, 9, 26)
    asm.ldr_d_reg_lsl3(2, 24, 11)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(27, 27, 1)
    asm.b("_sig_k")
    asm.label("_sig_k_done")
    asm.mul(9, 25, 19)
    asm.add(9, 9, 26)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(10, 26, 19)
    asm.add(10, 10, 25)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(26, 26, 1)
    asm.b("_sig_b")
    asm.label("_sig_a_next")
    asm.add_imm(25, 25, 1)
    asm.b("_sig_a")

    # P_r = chol(Sig_r)
    asm.label("_iw_chol")
    asm.ldr(0, 28, CTX_SIG_R)
    asm.ldr(1, 28, CTX_P_R)
    asm.mov(2, 19)
    asm.bl("_cholesky_lower")
    asm.cbz(0, "_sim_zb")
    emit_exit(asm, 12)

    # ---- 3b. Matrix-Normal B_r = B_post + (U_V * Z_B) * P_r' ----
    asm.label("_sim_zb")
    asm.ldr(23, 28, CTX_Z_B)
    asm.mul(24, 20, 19)  # M*K
    asm.movz(25, 0)
    asm.label("_zb_loop")
    asm.cmp(25, 24)
    asm.b_cond("ge", "_sim_wb")
    asm.bl("_prng_normal")
    asm.str_d_reg_lsl3(0, 23, 25)
    asm.add_imm(25, 25, 1)
    asm.b("_zb_loop")

    # W_B = U_V * Z_B (register-tiled 8/4/2/1 cols with ld1r.2d + strided pointers, zero inner MUL!)
    asm.label("_sim_wb")
    asm.ldr(24, 28, CTX_W_B)
    asm.ldr(25, 28, CTX_U_V)
    asm.lsl_imm(15, 19, 3)  # K * 8 bytes (Z_B & W_B row stride)
    asm.lsl_imm(14, 20, 3)  # M * 8 bytes (U_V row stride)
    asm.add_imm(14, 14, 8)  # (M + 1) * 8 bytes (steps U_V[m, m] -> U_V[m+1, m+1])
    asm.mov(10, 24)  # &W_B[m*K]
    asm.mov(11, 25)  # &U_V[m*M + m]
    asm.mov(9, 23)  # &Z_B[m*K]
    asm.mov(8, 20)  # q_cnt = M - m
    asm.movz(26, 0)  # m = 0..M-1
    asm.label("_wb_m")
    asm.cmp(26, 20)
    asm.b_cond("ge", "_sim_br")

    asm.movz(27, 0)  # c = 0..K-1
    # 8-wide tile (4 independent NEON accumulators v0..v3 -> single pass for K=8!)
    asm.label("_wb_c8")
    asm.add_imm(12, 27, 8)
    asm.cmp(12, 19)
    asm.b_cond("gt", "_wb_c4")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)
    asm.mov(3, 11)  # &U_V[m, m]
    asm.add(4, 9, 27, shift_lsl=3)  # &Z_B[m, c]
    asm.mov(12, 8)  # q_rem = M - m
    asm.label("_wb_c8_q")
    asm.ld1r_2d_post8(4, 3)
    asm.ldp_q(5, 6, 4, 0)
    asm.ldp_q(7, 16, 4, 32)
    asm.fmla_2d(0, 5, 4)
    asm.fmla_2d(1, 6, 4)
    asm.fmla_2d(2, 7, 4)
    asm.fmla_2d(3, 16, 4)
    asm.add(4, 4, 15)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_wb_c8_q")
    asm.add(13, 10, 27, shift_lsl=3)
    asm.stp_q(0, 1, 13, 0)
    asm.stp_q(2, 3, 13, 32)
    asm.add_imm(27, 27, 8)
    asm.b("_wb_c8")

    # 4-wide tail
    asm.label("_wb_c4")
    asm.add_imm(12, 27, 4)
    asm.cmp(12, 19)
    asm.b_cond("gt", "_wb_c2")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.mov(3, 11)
    asm.add(4, 9, 27, shift_lsl=3)
    asm.mov(12, 8)
    asm.label("_wb_c4_q")
    asm.ld1r_2d_post8(2, 3)
    asm.ldp_q(3, 4, 4, 0)
    asm.fmla_2d(0, 3, 2)
    asm.fmla_2d(1, 4, 2)
    asm.add(4, 4, 15)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_wb_c4_q")
    asm.add(13, 10, 27, shift_lsl=3)
    asm.stp_q(0, 1, 13, 0)
    asm.add_imm(27, 27, 4)

    # 2-wide tail
    asm.label("_wb_c2")
    asm.add_imm(12, 27, 2)
    asm.cmp(12, 19)
    asm.b_cond("gt", "_wb_c1")
    asm.movi_2d_zero(0)
    asm.mov(3, 11)
    asm.add(4, 9, 27, shift_lsl=3)
    asm.mov(12, 8)
    asm.label("_wb_c2_q")
    asm.ld1r_2d_post8(2, 3)
    asm.ldr_q(3, 4, 0)
    asm.fmla_2d(0, 3, 2)
    asm.add(4, 4, 15)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_wb_c2_q")
    asm.add(13, 10, 27, shift_lsl=3)
    asm.str_q(0, 13, 0)
    asm.add_imm(27, 27, 2)

    # 1-wide tail
    asm.label("_wb_c1")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_wb_m_next")
    asm.ldr_d_lit(0, "c_zero")
    asm.mov(3, 11)
    asm.add(4, 9, 27, shift_lsl=3)
    asm.mov(12, 8)
    asm.label("_wb_c1_q")
    asm.ldr_d_post(2, 3, 8)
    asm.ldr_d(3, 4, 0)
    asm.fmadd_d(0, 2, 3, 0)
    asm.add(4, 4, 15)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_wb_c1_q")
    asm.str_d_reg_lsl3(0, 10, 27)

    asm.label("_wb_m_next")
    asm.add(10, 10, 15)
    asm.add(11, 11, 14)
    asm.add(9, 9, 15)
    asm.sub_imm(8, 8, 1)
    asm.add_imm(26, 26, 1)
    asm.b("_wb_m")

    # B_r[m, c] = B_post[m, c] + dot(W_B[m, 0..c], P_r[c, 0..c]) (4-wide 2-acc NEON + strided ptrs!)
    asm.label("_sim_br")
    asm.ldr(11, 28, CTX_B_POST)  # &B_post[m*K]
    asm.ldr(12, 28, CTX_W_B)  # &W_B[m*K]
    asm.ldr(25, 28, CTX_P_R)  # P_r base
    asm.ldr(13, 28, CTX_B_R)  # &B_r[m*K]
    asm.lsl_imm(14, 19, 3)  # K * 8 bytes
    asm.movz(27, 0)  # m = 0..M-1
    asm.label("_br_m")
    asm.cmp(27, 20)
    asm.b_cond("ge", "_sim_irf")
    asm.mov(10, 25)  # &P_r[c*K]
    asm.movz(15, 0)  # c = 0..K-1
    asm.label("_br_c")
    asm.mov(0, 12)  # &W_B[m*K]
    asm.mov(1, 10)  # &P_r[c*K]
    asm.add_imm(2, 15, 1)  # len = c + 1
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(9, 2, 2)  # len // 4
    asm.cbz(9, "_br_k2")
    asm.label("_br_k4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_br_k4")
    asm.label("_br_k2")
    asm.tbz(2, 1, "_br_kred")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 2, 4)
    asm.label("_br_kred")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.tbz(2, 0, "_br_kdone")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(4, 1, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.label("_br_kdone")
    asm.ldr_d_reg_lsl3(1, 11, 15)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 13, 15)
    asm.add(10, 10, 14)
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 19)
    asm.b_cond("lt", "_br_c")
    asm.add(11, 11, 14)
    asm.add(12, 12, 14)
    asm.add(13, 13, 14)
    asm.add_imm(27, 27, 1)
    asm.b("_br_m")

    # ---- 3c. Cholesky IRFs Theta_h (register-tiled 8/4/2/1-wide NEON, ld1r.2d, zero inner MUL!) ----
    asm.label("_sim_irf")
    asm.ldr(0, 28, CTX_THETA_R)
    asm.ldr(1, 28, CTX_P_R)
    asm.mul(2, 19, 19)
    asm.bl("_copy_mem")

    asm.ldr(23, 28, CTX_THETA_R)
    asm.ldr(24, 28, CTX_B_R)
    asm.ldr(25, 28, CTX_H_IRF)
    asm.mul(7, 19, 19)
    asm.lsl_imm(7, 7, 3)  # slab_stride = K * K * 8 bytes
    asm.lsl_imm(15, 19, 3)  # row_stride = K * 8 bytes
    asm.mov(5, 23)  # &theta_r[(h-1)*K*K]
    asm.add(6, 23, 7)  # &theta_r[h*K*K]
    asm.movz(26, 1)  # h = 1..H_irf
    asm.label("_irf_h")
    asm.cmp(26, 25)
    asm.b_cond("gt", "_irf_store")

    # lmax = min(h, p) in x8
    asm.ldr(8, 28, CTX_P)
    asm.cmp(26, 8)
    asm.csel(8, 26, 8, "lt")

    asm.mov(9, 6)  # row_i = &theta_r[h, i, 0]
    asm.mov(0, 24)  # b_col_i = &B_r[0, 0, i]
    asm.movz(27, 0)  # i = 0..K-1
    asm.label("_irf_i")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_irf_h_next")

    asm.movz(10, 0)  # j = 0..K-1
    # 8-wide NEON tile (4 accumulators v0..v3 live across ALL lag=1..lmax & m=0..K-1 -> 1 pass for K=8!)
    asm.label("_irf_j8")
    asm.add_imm(11, 10, 8)
    asm.cmp(11, 19)
    asm.b_cond("gt", "_irf_j4")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)
    asm.add(12, 5, 10, shift_lsl=3)  # &theta_r[h-1, 0, j]
    asm.mov(13, 0)  # &B_r[0, 0, i]
    asm.mov(11, 8)  # lag_rem = lmax
    asm.label("_irf_j8_lag")
    asm.mov(3, 12)
    asm.mov(4, 13)
    asm.mov(14, 19)  # m_rem = K
    asm.label("_irf_j8_m")
    asm.ld1r_2d_post_reg(4, 4, 15)
    asm.ldp_q(5, 6, 3, 0)
    asm.ldp_q(7, 16, 3, 32)
    asm.fmla_2d(0, 5, 4)
    asm.fmla_2d(1, 6, 4)
    asm.fmla_2d(2, 7, 4)
    asm.fmla_2d(3, 16, 4)
    asm.add(3, 3, 15)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_irf_j8_m")
    asm.sub(12, 12, 7)
    asm.add(13, 13, 7)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_irf_j8_lag")
    asm.add(11, 9, 10, shift_lsl=3)
    asm.stp_q(0, 1, 11, 0)
    asm.stp_q(2, 3, 11, 32)
    asm.add_imm(10, 10, 8)
    asm.b("_irf_j8")

    # 4-wide tail
    asm.label("_irf_j4")
    asm.add_imm(11, 10, 4)
    asm.cmp(11, 19)
    asm.b_cond("gt", "_irf_j2")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.add(12, 5, 10, shift_lsl=3)
    asm.mov(13, 0)
    asm.mov(11, 8)
    asm.label("_irf_j4_lag")
    asm.mov(3, 12)
    asm.mov(4, 13)
    asm.mov(14, 19)
    asm.label("_irf_j4_m")
    asm.ld1r_2d_post_reg(2, 4, 15)
    asm.ldp_q(3, 4, 3, 0)
    asm.fmla_2d(0, 3, 2)
    asm.fmla_2d(1, 4, 2)
    asm.add(3, 3, 15)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_irf_j4_m")
    asm.sub(12, 12, 7)
    asm.add(13, 13, 7)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_irf_j4_lag")
    asm.add(11, 9, 10, shift_lsl=3)
    asm.stp_q(0, 1, 11, 0)
    asm.add_imm(10, 10, 4)

    # 2-wide tail
    asm.label("_irf_j2")
    asm.add_imm(11, 10, 2)
    asm.cmp(11, 19)
    asm.b_cond("gt", "_irf_j1")
    asm.movi_2d_zero(0)
    asm.add(12, 5, 10, shift_lsl=3)
    asm.mov(13, 0)
    asm.mov(11, 8)
    asm.label("_irf_j2_lag")
    asm.mov(3, 12)
    asm.mov(4, 13)
    asm.mov(14, 19)
    asm.label("_irf_j2_m")
    asm.ld1r_2d_post_reg(2, 4, 15)
    asm.ldr_q(3, 3, 0)
    asm.fmla_2d(0, 3, 2)
    asm.add(3, 3, 15)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_irf_j2_m")
    asm.sub(12, 12, 7)
    asm.add(13, 13, 7)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_irf_j2_lag")
    asm.add(11, 9, 10, shift_lsl=3)
    asm.str_q(0, 11, 0)
    asm.add_imm(10, 10, 2)

    # 1-wide tail
    asm.label("_irf_j1")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_irf_i_next")
    asm.ldr_d_lit(0, "c_zero")
    asm.add(12, 5, 10, shift_lsl=3)
    asm.mov(13, 0)
    asm.mov(11, 8)
    asm.label("_irf_j1_lag")
    asm.mov(3, 12)
    asm.mov(4, 13)
    asm.mov(14, 19)
    asm.label("_irf_j1_m")
    asm.ldr_d(2, 4, 0)
    asm.ldr_d(3, 3, 0)
    asm.fmadd_d(0, 2, 3, 0)
    asm.add(4, 4, 15)
    asm.add(3, 3, 15)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_irf_j1_m")
    asm.sub(12, 12, 7)
    asm.add(13, 13, 7)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_irf_j1_lag")
    asm.str_d_reg_lsl3(0, 9, 10)

    asm.label("_irf_i_next")
    asm.add(9, 9, 15)
    asm.add_imm(0, 0, 8)
    asm.add_imm(27, 27, 1)
    asm.b("_irf_i")

    asm.label("_irf_h_next")
    asm.add(5, 5, 7)
    asm.add(6, 6, 7)
    asm.add_imm(26, 26, 1)
    asm.b("_irf_h")

    # Scatter theta_r[0..n_irf_ser-1] into irf_draws[s * n_draws + r] with strict finiteness guard
    asm.label("_irf_store")
    asm.ldr(9, 28, CTX_N_IRF_SER)
    asm.ldr(10, 28, CTX_IRF_DRAWS)
    asm.add(10, 10, 22, shift_lsl=3)  # &irf_draws[0*n_draws + r]
    asm.lsl_imm(11, 21, 3)  # stride = n_draws * 8
    asm.movz(12, 0)
    asm.label("_irf_st_loop")
    asm.cmp(12, 9)
    asm.b_cond("ge", "_sim_fcst")
    asm.ldr_d_reg_lsl3(0, 23, 12)
    asm.fmov_x_d(13, 0)
    asm.ubfx(14, 13, 52, 11)
    asm.cmp_imm(14, 0x7FF)
    asm.b_cond("eq", "_sim_nonfinite_fail")
    asm.str_d(0, 10, 0)
    asm.add(10, 10, 11)
    asm.add_imm(12, 12, 1)
    asm.b("_irf_st_loop")

    # ---- 3d. Multi-step out-of-sample predictive density forecasts ----
    asm.label("_sim_fcst")
    asm.ldr(9, 28, CTX_T)
    asm.ldr(10, 28, CTX_P)
    asm.sub(9, 9, 10)  # T - p
    asm.mul(9, 9, 19)  # (T - p) * K
    asm.ldr(1, 28, CTX_Y_RAW)
    asm.add(1, 1, 9, shift_lsl=3)
    asm.ldr(0, 28, CTX_Y_HIST)
    asm.mul(2, 10, 19)  # p * K
    asm.bl("_copy_mem")

    asm.ldr(23, 28, CTX_Y_HIST)
    asm.ldr(24, 28, CTX_B_R)
    asm.ldr(25, 28, CTX_H_FCST)
    asm.movz(26, 0)  # h = 0..H_fcst-1
    asm.label("_fc_h")
    asm.cmp(26, 25)
    asm.b_cond("ge", "_sim_r_next")

    # Draw eps_r[0..K-1] ~ N(0, 1)
    asm.ldr(14, 28, CTX_EPS_R)
    asm.movz(27, 0)
    asm.label("_fc_eps")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_fc_pred")
    asm.bl("_prng_normal")
    asm.ldr(14, 28, CTX_EPS_R)
    asm.str_d_reg_lsl3(0, 14, 27)
    asm.add_imm(27, 27, 1)
    asm.b("_fc_eps")

    asm.label("_fc_pred")
    # cur = p + h; yp = &y_hist[cur * K]; init with intercept B_r[(K*p)*K]
    asm.ldr(9, 28, CTX_P)
    asm.add(10, 9, 26)  # cur = p + h
    asm.mul(10, 10, 19)
    asm.add(0, 23, 10, shift_lsl=3)  # yp
    asm.mul(11, 19, 9)  # K*p
    asm.mul(11, 11, 19)
    asm.add(1, 24, 11, shift_lsl=3)
    asm.mov(2, 19)
    asm.bl("_copy_mem")

    # Add lag contributions using _axpy_pos_f64_neon
    asm.movz(27, 1)  # lag = 1..p
    asm.label("_fc_lag")
    asm.ldr(9, 28, CTX_P)
    asm.cmp(27, 9)
    asm.b_cond("gt", "_fc_shock")
    asm.add(10, 9, 26)  # cur
    asm.sub(11, 10, 27)  # cur - lag
    asm.mul(11, 11, 19)  # (cur - lag)*K
    asm.movz(15, 0)  # m = 0..K-1
    asm.label("_fc_m")
    asm.cmp(15, 19)
    asm.b_cond("ge", "_fc_lag_next")
    asm.add(12, 11, 15)
    asm.ldr_d_reg_lsl3(0, 23, 12)  # y_hist[cur-lag, m]
    asm.ldr(9, 28, CTX_P)
    asm.add(10, 9, 26)
    asm.mul(10, 10, 19)
    asm.add(0, 23, 10, shift_lsl=3)  # yp
    asm.sub_imm(13, 27, 1)
    asm.mul(13, 13, 19)
    asm.add(13, 13, 15)
    asm.mul(13, 13, 19)
    asm.add(1, 24, 13, shift_lsl=3)  # &B_r[((lag-1)*K + m)*K]
    asm.mov(2, 19)
    asm.bl("_axpy_pos_f64_neon")
    asm.add_imm(15, 15, 1)
    asm.b("_fc_m")
    asm.label("_fc_lag_next")
    asm.add_imm(27, 27, 1)
    asm.b("_fc_lag")

    # Add P_r * eps_r and scatter to fcst_draws
    asm.label("_fc_shock")
    asm.movz(27, 0)  # j = 0..K-1
    asm.label("_fc_sh_j")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_fc_h_next")
    asm.ldr(9, 28, CTX_P_R)
    asm.mul(10, 27, 19)
    asm.add(0, 9, 10, shift_lsl=3)  # &P_r[j*K]
    asm.ldr(1, 28, CTX_EPS_R)
    asm.add_imm(2, 27, 1)  # j + 1
    asm.bl("_dot_f64_neon")  # d0 = shock
    asm.ldr(9, 28, CTX_P)
    asm.add(10, 9, 26)  # cur
    asm.mul(10, 10, 19)
    asm.add(10, 10, 27)
    asm.ldr_d_reg_lsl3(1, 23, 10)
    asm.fadd_d(0, 0, 1)
    asm.fmov_x_d(13, 0)
    asm.ubfx(14, 13, 52, 11)
    asm.cmp_imm(14, 0x7FF)
    asm.b_cond("eq", "_sim_nonfinite_fail")
    asm.str_d_reg_lsl3(0, 23, 10)
    # fcst_draws[(h * K + j) * n_draws + r] = yp[j]
    asm.mul(11, 26, 19)
    asm.add(11, 11, 27)
    asm.mul(11, 11, 21)
    asm.add(11, 11, 22)
    asm.ldr(12, 28, CTX_FCST_DRAWS)
    asm.str_d_reg_lsl3(0, 12, 11)
    asm.add_imm(27, 27, 1)
    asm.b("_fc_sh_j")

    asm.label("_sim_nonfinite_fail")
    emit_exit(asm, 12)

    asm.label("_fc_h_next")
    asm.add_imm(26, 26, 1)
    asm.b("_fc_h")

    asm.label("_sim_r_next")
    asm.add_imm(22, 22, 1)
    asm.b("_sim_r")

    # ---- Stage 4: Exact equal-tailed quantiles (p05, p16, p50, p84, p95, mean) ----
    asm.label("_sim_quantiles")
    asm.ldr(23, 28, CTX_N_IRF_SER)
    asm.ldr(24, 28, CTX_IRF_DRAWS)
    asm.ldr(25, 28, CTX_IRF_BANDS)
    asm.movz(26, 0)
    asm.label("_q_irf_loop")
    asm.cmp(26, 23)
    asm.b_cond("ge", "_q_fcst_init")
    asm.mul(9, 26, 21)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mov(1, 21)
    asm.movz(10, 6)
    asm.mul(10, 26, 10)
    asm.add(2, 25, 10, shift_lsl=3)
    asm.bl("_summarize_series")
    asm.add_imm(26, 26, 1)
    asm.b("_q_irf_loop")

    asm.label("_q_fcst_init")
    asm.ldr(23, 28, CTX_N_FCST_SER)
    asm.ldr(24, 28, CTX_FCST_DRAWS)
    asm.ldr(25, 28, CTX_FCST_BANDS)
    asm.movz(26, 0)
    asm.label("_q_fcst_loop")
    asm.cmp(26, 23)
    asm.b_cond("ge", "_sim_ret")
    asm.mul(9, 26, 21)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mov(1, 21)
    asm.movz(10, 6)
    asm.mul(10, 26, 10)
    asm.add(2, 25, 10, shift_lsl=3)
    asm.bl("_summarize_series")
    asm.add_imm(26, 26, 1)
    asm.b("_q_fcst_loop")

    asm.label("_sim_ret")
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_entry_and_pipeline(asm: Arm64Asm) -> None:
    """Emit _main entry point: CLI/input validation, arena mmap, Stage 1-4, file write, summary."""
    asm.label("_main")
    # Save argc (x0), argv (x1) -> check argc == 3
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_write_literal(asm, "str_usage", b"Usage: bvar_arm64 <bvar_input.bin> <bvar_output.bin>\n")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1] (input path)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (output path)

    # Allocate 768-byte context struct via anonymous SYS_mmap -> x28
    asm.mov_imm64(1, CTX_SIZE)
    emit_mmap_anon(asm, 1, 28, err_code=6)
    asm.str(20, 28, CTX_OUT_PATH)

    # Open, lseek, validate >= 128 bytes, mmap input file RO
    asm.mov(0, 19)
    asm.movz(1, 128)
    asm.bl("_open_mmap_ro")
    asm.mov(19, 0)  # x19 = mapped input ptr
    asm.mov(20, 1)  # x20 = file_size
    asm.str(19, 28, CTX_IN_PTR)

    # Validate 128-byte header (magic + tight overflow-safe bounds!)
    asm.ldr(9, 19, 0)
    asm.mov_imm64(10, MAGIC_IN)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_bad_hdr")

    asm.ldr(21, 19, 8)  # T
    asm.ldr(22, 19, 16)  # K
    asm.ldr(23, 19, 24)  # p
    asm.ldr(24, 19, 32)  # n_grid
    asm.ldr(25, 19, 40)  # n_draws
    asm.ldr(26, 19, 48)  # H_irf
    asm.ldr(27, 19, 56)  # H_fcst

    # 1 <= K <= 32
    asm.cbz(22, "_bad_hdr")
    asm.cmp_imm(22, 32)
    asm.b_cond("hi", "_bad_hdr")
    # 1 <= p <= 16
    asm.cbz(23, "_bad_hdr")
    asm.cmp_imm(23, 16)
    asm.b_cond("hi", "_bad_hdr")
    # T > 2*p + 1 and T <= 100_000
    asm.lsl_imm(9, 23, 1)
    asm.add_imm(9, 9, 1)
    asm.cmp(21, 9)
    asm.b_cond("ls", "_bad_hdr")
    asm.mov_imm64(9, 100_000)
    asm.cmp(21, 9)
    asm.b_cond("hi", "_bad_hdr")
    # 1 <= n_grid <= 10_000
    asm.cbz(24, "_bad_hdr")
    asm.mov_imm64(9, 10_000)
    asm.cmp(24, 9)
    asm.b_cond("hi", "_bad_hdr")
    # 1 <= n_draws <= 100_000
    asm.cbz(25, "_bad_hdr")
    asm.mov_imm64(9, 100_000)
    asm.cmp(25, 9)
    asm.b_cond("hi", "_bad_hdr")
    # H_irf <= 200, 1 <= H_fcst <= 100
    asm.cmp_imm(26, 200)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(27, "_bad_hdr")
    asm.cmp_imm(27, 100)
    asm.b_cond("hi", "_bad_hdr")

    # seed, vc_intercept (finite > 0), 2 <= d0_extra <= 1000
    asm.ldr(9, 19, 64)
    asm.str(9, 28, CTX_SEED)
    asm.ldr_d(0, 19, 72)
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_bad_hdr")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_bad_hdr")
    asm.str_d(0, 28, CTX_VC_INT)

    asm.ldr(9, 19, 80)  # d0_extra
    asm.cmp_imm(9, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(9, 1000)
    asm.b_cond("hi", "_bad_hdr")
    asm.add(9, 9, 22)  # d0 = K + d0_extra
    asm.str(9, 28, CTX_D0)

    # Exact overflow-free expected payload size: 128 + (T*K + K + n_grid*4) * 8
    asm.mul(9, 21, 22)  # T*K
    asm.add(9, 9, 22)  # + K
    asm.add(9, 9, 24, shift_lsl=2)  # + n_grid*4
    asm.lsl_imm(9, 9, 3)  # * 8
    asm.add_imm(9, 9, 128)
    asm.cmp(20, 9)
    asm.b_cond("ne", "_bad_hdr")

    # Store dimensions in ctx
    asm.str(21, 28, CTX_T)
    asm.str(22, 28, CTX_K)
    asm.str(23, 28, CTX_P)
    asm.str(24, 28, CTX_N_GRID)
    asm.str(25, 28, CTX_N_DRAWS)
    asm.str(26, 28, CTX_H_IRF)
    asm.str(27, 28, CTX_H_FCST)

    asm.mul(9, 22, 23)
    asm.add_imm(9, 9, 1)  # M = K*p + 1
    asm.str(9, 28, CTX_M)
    asm.sub(10, 21, 23)  # T_eff = T - p
    asm.str(10, 28, CTX_T_EFF)
    asm.add_imm(11, 10, 3)
    asm.mov_imm64(12, ~3 & 0xFFFFFFFFFFFFFFFF)
    asm.and_reg(11, 11, 12)  # T_pad = (T_eff + 3) & ~3
    asm.str(11, 28, CTX_T_PAD)

    asm.add_imm(12, 26, 1)
    asm.mul(12, 12, 22)
    asm.mul(12, 12, 22)
    asm.str(12, 28, CTX_N_IRF_SER)
    asm.mul(13, 27, 22)
    asm.str(13, 28, CTX_N_FCST_SER)

    # Set payload pointers
    asm.add_imm(9, 19, 128)  # Y_raw
    asm.str(9, 28, CTX_Y_RAW)
    asm.mul(10, 21, 22)
    asm.add(10, 9, 10, shift_lsl=3)  # prior_delta
    asm.str(10, 28, CTX_PRIOR_DELTA)
    asm.add(11, 10, 22, shift_lsl=3)  # grid
    asm.str(11, 28, CTX_GRID)

    # Scan ALL input doubles for finiteness!
    asm.mul(12, 21, 22)
    asm.add(12, 12, 22)
    asm.add(12, 12, 24, shift_lsl=2)  # total doubles
    asm.mov(13, 9)  # cursor = Y_raw
    asm.label("_scan_fin")
    asm.cbz(12, "_scan_grid")
    asm.ldr(14, 13, 0)
    asm.ubfx(15, 14, 52, 11)
    asm.cmp_imm(15, 0x7FF)
    asm.b_cond("eq", "_bad_val")
    asm.add_imm(13, 13, 8)
    asm.sub_imm(12, 12, 1)
    asm.b("_scan_fin")

    # Validate grid rows: lam > 0, alp >= 0, mu >= 0, dsur >= 0
    asm.label("_scan_grid")
    asm.mov(12, 24)
    asm.mov(13, 11)  # grid ptr
    asm.label("_sg_loop")
    asm.cbz(12, "_alloc_arena")
    asm.ldr_d(0, 13, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_bad_val")
    asm.ldr_d(0, 13, 8)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_bad_val")
    asm.ldr_d(0, 13, 16)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_bad_val")
    asm.ldr_d(0, 13, 24)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_bad_val")
    asm.add_imm(13, 13, 32)
    asm.sub_imm(12, 12, 1)
    asm.b("_sg_loop")

    asm.label("_bad_hdr")
    emit_exit(asm, 10)
    asm.label("_bad_val")
    emit_exit(asm, 11)

    # ---------------- Pre-allocate Output + Scratch Arena BEFORE CNTVCT_EL0 ----------------
    asm.label("_alloc_arena")
    # Compute exact output size in bytes:
    # 128 + (K + n_grid + M*K + 2*K*K + M*M + n_irf_ser*6 + n_fcst_ser*6) * 8
    asm.ldr(19, 28, CTX_K)
    asm.ldr(20, 28, CTX_M)
    asm.ldr(21, 28, CTX_T_PAD)
    asm.ldr(22, 28, CTX_N_GRID)
    asm.ldr(23, 28, CTX_N_DRAWS)

    asm.mov(9, 19)  # K
    asm.add(9, 9, 22)  # + n_grid
    asm.mul(10, 20, 19)
    asm.add(9, 9, 10)  # + M*K
    asm.mul(10, 19, 19)
    asm.add(9, 9, 10, shift_lsl=1)  # + 2*K*K
    asm.mul(10, 20, 20)
    asm.add(9, 9, 10)  # + M*M
    asm.ldr(10, 28, CTX_N_IRF_SER)
    asm.ldr(11, 28, CTX_N_FCST_SER)
    asm.add(10, 10, 11)
    asm.movz(11, 6)
    asm.mul(10, 10, 11)
    asm.add(9, 9, 10)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 128)
    asm.str(9, 28, CTX_OUT_BYTES)

    emit_mmap_anon(asm, 9, 24, err_code=6)
    asm.str(24, 28, CTX_OUT_BUF)
    asm.add_imm(24, 24, 128)

    def _carve(dst_ctx_off: int, count_reg: int) -> None:
        """Store current cursor x24 into ctx[dst_ctx_off], advance x24 by count_reg*8."""
        asm.str(24, 28, dst_ctx_off)
        asm.add(24, 24, count_reg, shift_lsl=3)

    _carve(CTX_PSI, 19)
    _carve(CTX_LOG_ML, 22)
    asm.mul(9, 20, 19)
    _carve(CTX_B_POST, 9)
    asm.mul(9, 19, 19)
    _carve(CTX_S_POST, 9)
    _carve(CTX_SIGMA_MEAN, 9)
    asm.mul(9, 20, 20)
    _carve(CTX_OMEGA_POST, 9)
    asm.ldr(9, 28, CTX_N_IRF_SER)
    asm.movz(10, 6)
    asm.mul(9, 9, 10)
    _carve(CTX_IRF_BANDS, 9)
    asm.ldr(9, 28, CTX_N_FCST_SER)
    asm.mul(9, 9, 10)
    _carve(CTX_FCST_BANDS, 9)

    # Compute total scratch arena size (16-byte aligned slots, generous & exact):
    # Each block rounded up to multiple of 2 doubles (16 bytes) for NEON alignment
    def _add_slot_size(acc_reg: int, cnt_reg: int) -> None:
        asm.add_imm(14, cnt_reg, 1)
        asm.mov_imm64(15, ~1 & 0xFFFFFFFFFFFFFFFF)
        asm.and_reg(14, 14, 15)
        asm.add(acc_reg, acc_reg, 14)

    asm.movz(25, 0)  # total scratch doubles
    asm.mul(9, 20, 21)  # M*T_pad (X_col)
    _add_slot_size(25, 9)
    asm.mul(9, 19, 21)  # K*T_pad (Y_col, E_col)
    _add_slot_size(25, 9)
    _add_slot_size(25, 9)
    asm.mul(9, 20, 20)  # M*M x 7 (P_data, P_soc1, P_sur1, V_mat, L_mat, L_inv, U_V)
    for _ in range(7):
        _add_slot_size(25, 9)
    asm.mul(9, 20, 19)  # M*K x 8 (Q_data, Q_soc1, Q_sur1, R_mat, B_tmp, Z_B, W_B, B_r)
    for _ in range(8):
        _add_slot_size(25, 9)
    asm.mul(9, 19, 19)  # K*K x 7 (Psi_tmp, L_Psi, L_S_post, A_iw, X_iw, Sig_r, P_r)
    for _ in range(7):
        _add_slot_size(25, 9)
    asm.ldr(9, 28, CTX_N_IRF_SER)  # theta_r
    _add_slot_size(25, 9)
    asm.mul(9, 9, 23)  # irf_draws
    _add_slot_size(25, 9)
    asm.ldr(9, 28, CTX_N_FCST_SER)
    asm.mul(9, 9, 23)  # fcst_draws
    _add_slot_size(25, 9)
    asm.ldr(9, 28, CTX_P)
    asm.ldr(10, 28, CTX_H_FCST)
    asm.add(9, 9, 10)
    asm.mul(9, 9, 19)  # y_hist
    _add_slot_size(25, 9)
    # Small buffers: ybar0(K), omega_inv(M), eps_r(K), e_sur(K), ar_G/L/rhs/beta/e
    _add_slot_size(25, 19)  # ybar0
    _add_slot_size(25, 20)  # omega_inv
    _add_slot_size(25, 19)  # eps_r
    _add_slot_size(25, 19)  # e_sur
    asm.ldr(9, 28, CTX_P)
    asm.add_imm(9, 9, 1)  # mp = p+1
    asm.mul(10, 9, 9)  # mp*mp
    _add_slot_size(25, 10)  # ar_G
    _add_slot_size(25, 10)  # ar_L
    _add_slot_size(25, 9)  # ar_rhs
    _add_slot_size(25, 9)  # ar_beta
    _add_slot_size(25, 21)  # ar_e (T_pad)
    asm.add_imm(25, 25, 64)  # guard padding

    asm.lsl_imm(9, 25, 3)  # bytes
    emit_mmap_anon(asm, 9, 24, err_code=6)

    def _carve16(dst_ctx_off: int, cnt_reg: int) -> None:
        asm.str(24, 28, dst_ctx_off)
        asm.add_imm(14, cnt_reg, 1)
        asm.mov_imm64(15, ~1 & 0xFFFFFFFFFFFFFFFF)
        asm.and_reg(14, 14, 15)
        asm.add(24, 24, 14, shift_lsl=3)

    asm.mul(9, 20, 21)
    _carve16(CTX_X_COL, 9)
    asm.mul(9, 19, 21)
    _carve16(CTX_Y_COL, 9)
    _carve16(CTX_E_COL, 9)
    asm.mul(9, 20, 20)
    for off in (CTX_P_DATA, CTX_P_SOC1, CTX_P_SUR1, CTX_V_MAT, CTX_L_MAT, CTX_L_INV, CTX_U_V):
        _carve16(off, 9)
    asm.mul(9, 20, 19)
    for off in (CTX_Q_DATA, CTX_Q_SOC1, CTX_Q_SUR1, CTX_R_MAT, CTX_B_TMP, CTX_Z_B, CTX_W_B, CTX_B_R):
        _carve16(off, 9)
    asm.mul(9, 19, 19)
    for off in (CTX_PSI_TMP, CTX_L_PSI, CTX_L_S_POST, CTX_A_IW, CTX_X_IW, CTX_SIG_R, CTX_P_R):
        _carve16(off, 9)
    asm.ldr(9, 28, CTX_N_IRF_SER)
    _carve16(CTX_THETA_R, 9)
    asm.mul(9, 9, 23)
    _carve16(CTX_IRF_DRAWS, 9)
    asm.ldr(9, 28, CTX_N_FCST_SER)
    asm.mul(9, 9, 23)
    _carve16(CTX_FCST_DRAWS, 9)
    asm.ldr(9, 28, CTX_P)
    asm.ldr(10, 28, CTX_H_FCST)
    asm.add(9, 9, 10)
    asm.mul(9, 9, 19)
    _carve16(CTX_Y_HIST, 9)
    _carve16(CTX_YBAR0, 19)
    _carve16(CTX_OMEGA_INV, 20)
    _carve16(CTX_EPS_R, 19)
    _carve16(CTX_E_SUR, 19)
    asm.ldr(9, 28, CTX_P)
    asm.add_imm(9, 9, 1)
    asm.mul(10, 9, 9)
    _carve16(CTX_AR_G, 10)
    _carve16(CTX_AR_L, 10)
    _carve16(CTX_AR_RHS, 9)
    _carve16(CTX_AR_BETA, 9)
    _carve16(CTX_AR_E, 21)

    # ---------------- START CNTVCT_EL0 COMPUTE TIMER ----------------
    asm.mrs_cntfrq(9)
    asm.str(9, 28, CTX_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 28, CTX_T0_TICKS)

    # ---------------- Stage 1: ybar0, X_col, Y_col, AR(p) psi, P/Q_data, P/Q_soc1, P/Q_sur1 ----------------
    asm.ldr(19, 28, CTX_K)
    asm.ldr(20, 28, CTX_P)
    asm.ldr(21, 28, CTX_T_EFF)
    asm.ldr(22, 28, CTX_T_PAD)
    asm.ldr(23, 28, CTX_Y_RAW)

    # ybar0[j] = mean(Y_raw[0..p-1, j])
    asm.ldr(24, 28, CTX_YBAR0)
    asm.ucvtf_d_x(2, 20)  # (double)p
    asm.movz(9, 0)  # j = 0..K-1
    asm.label("_s1_yb_j")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_s1_ycol")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(10, 0)  # t = 0..p-1
    asm.label("_s1_yb_t")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_s1_yb_st")
    asm.mul(11, 10, 19)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(1, 23, 11)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.b("_s1_yb_t")
    asm.label("_s1_yb_st")
    asm.fdiv_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 24, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_s1_yb_j")

    # Y_col[j * T_pad + t] = Y_raw[(t + p) * K + j]
    asm.label("_s1_ycol")
    asm.ldr(24, 28, CTX_Y_COL)
    asm.movz(9, 0)  # j
    asm.label("_s1_yc_j")
    asm.cmp(9, 19)
    asm.b_cond("ge", "_s1_xcol")
    asm.mul(12, 9, 22)
    asm.add(12, 24, 12, shift_lsl=3)
    asm.movz(10, 0)  # t
    asm.label("_s1_yc_t")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_s1_yc_j_next")
    asm.add(11, 10, 20)  # t + p
    asm.mul(11, 11, 19)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(0, 23, 11)
    asm.str_d_reg_lsl3(0, 12, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_s1_yc_t")
    asm.label("_s1_yc_j_next")
    asm.add_imm(9, 9, 1)
    asm.b("_s1_yc_j")

    # X_col[((lag-1)*K + j) * T_pad + t] = Y_raw[(t + p - lag) * K + j]
    asm.label("_s1_xcol")
    asm.ldr(24, 28, CTX_X_COL)
    asm.movz(9, 1)  # lag = 1..p
    asm.label("_s1_xc_lag")
    asm.cmp(9, 20)
    asm.b_cond("gt", "_s1_xint")
    asm.movz(10, 0)  # j = 0..K-1
    asm.label("_s1_xc_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_s1_xc_lag_next")
    asm.sub_imm(11, 9, 1)
    asm.mul(11, 11, 19)
    asm.add(11, 11, 10)
    asm.mul(11, 11, 22)
    asm.add(12, 24, 11, shift_lsl=3)  # dst col
    asm.movz(13, 0)  # t = 0..T_eff-1
    asm.label("_s1_xc_t")
    asm.cmp(13, 21)
    asm.b_cond("ge", "_s1_xc_j_next")
    asm.add(14, 13, 20)
    asm.sub(14, 14, 9)
    asm.mul(14, 14, 19)
    asm.add(14, 14, 10)
    asm.ldr_d_reg_lsl3(0, 23, 14)
    asm.str_d_reg_lsl3(0, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.b("_s1_xc_t")
    asm.label("_s1_xc_j_next")
    asm.add_imm(10, 10, 1)
    asm.b("_s1_xc_j")
    asm.label("_s1_xc_lag_next")
    asm.add_imm(9, 9, 1)
    asm.b("_s1_xc_lag")

    # Intercept column K*p = 1.0
    asm.label("_s1_xint")
    asm.mul(9, 19, 20)
    asm.mul(9, 9, 22)
    asm.add(12, 24, 9, shift_lsl=3)
    asm.ldr_d_lit(0, "c_one")
    asm.movz(10, 0)
    asm.label("_s1_xint_t")
    asm.cmp(10, 21)
    asm.b_cond("ge", "_s1_arp")
    asm.str_d_reg_lsl3(0, 12, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_s1_xint_t")

    # Univariate AR(p) with intercept -> psi[i]
    asm.label("_s1_arp")
    asm.add_imm(25, 20, 1)  # mp = p + 1
    asm.movz(26, 0)  # i = 0..K-1
    asm.label("_arp_i")
    asm.cmp(26, 19)
    asm.b_cond("ge", "_s1_gram")

    # Build ar_G (mp x mp) and ar_rhs (mp)
    asm.movz(27, 0)  # a = 0..mp-1
    asm.label("_arp_a")
    asm.cmp(27, 25)
    asm.b_cond("ge", "_arp_solve")
    # col_a = (a < p) ? a*K + i : K*p
    asm.mul(9, 27, 19)
    asm.add(9, 9, 26)
    asm.mul(10, 19, 20)
    asm.cmp(27, 20)
    asm.csel(9, 9, 10, "lt")
    asm.mul(9, 9, 22)
    asm.add(0, 24, 9, shift_lsl=3)  # &X_col[col_a]
    asm.ldr(10, 28, CTX_Y_COL)
    asm.mul(11, 26, 22)
    asm.add(1, 10, 11, shift_lsl=3)  # &Y_col[i]
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")
    asm.ldr(10, 28, CTX_AR_RHS)
    asm.str_d_reg_lsl3(0, 10, 27)

    asm.movz(15, 0)  # b = 0..a
    asm.label("_arp_b")
    asm.cmp(15, 27)
    asm.b_cond("gt", "_arp_a_next")
    asm.mul(9, 27, 19)
    asm.add(9, 9, 26)
    asm.mul(10, 19, 20)
    asm.cmp(27, 20)
    asm.csel(9, 9, 10, "lt")
    asm.mul(9, 9, 22)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mul(11, 15, 19)
    asm.add(11, 11, 26)
    asm.cmp(15, 20)
    asm.csel(11, 11, 10, "lt")
    asm.mul(11, 11, 22)
    asm.add(1, 24, 11, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")
    asm.ldr(10, 28, CTX_AR_G)
    asm.mul(11, 27, 25)
    asm.add(11, 11, 15)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.mul(12, 15, 25)
    asm.add(12, 12, 27)
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.add_imm(15, 15, 1)
    asm.b("_arp_b")
    asm.label("_arp_a_next")
    asm.add_imm(27, 27, 1)
    asm.b("_arp_a")

    asm.label("_arp_solve")
    asm.ldr(0, 28, CTX_AR_G)
    asm.ldr(1, 28, CTX_AR_L)
    asm.mov(2, 25)
    asm.bl("_cholesky_lower")
    asm.cbz(0, "_arp_chol_ok")
    emit_exit(asm, 12)
    asm.label("_arp_chol_ok")
    asm.ldr(0, 28, CTX_AR_L)
    asm.ldr(1, 28, CTX_AR_RHS)
    asm.ldr(2, 28, CTX_AR_BETA)
    asm.mov(3, 25)
    asm.movz(4, 1)
    asm.bl("_chol_solve_mat")

    # ar_e = Y_col[i] - sum_a ar_beta[a] * X_col[col_a]
    asm.ldr(0, 28, CTX_AR_E)
    asm.ldr(1, 28, CTX_Y_COL)
    asm.mul(9, 26, 22)
    asm.add(1, 1, 9, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_copy_mem")

    asm.movz(27, 0)
    asm.label("_arp_res")
    asm.cmp(27, 25)
    asm.b_cond("ge", "_arp_sse")
    asm.ldr(10, 28, CTX_AR_BETA)
    asm.ldr_d_reg_lsl3(0, 10, 27)
    asm.mul(9, 27, 19)
    asm.add(9, 9, 26)
    asm.mul(10, 19, 20)
    asm.cmp(27, 20)
    asm.csel(9, 9, 10, "lt")
    asm.mul(9, 9, 22)
    asm.add(1, 24, 9, shift_lsl=3)
    asm.ldr(0, 28, CTX_AR_E)
    asm.mov(2, 22)
    asm.bl("_axpy_neg_f64_neon")
    asm.add_imm(27, 27, 1)
    asm.b("_arp_res")

    asm.label("_arp_sse")
    asm.ldr(0, 28, CTX_AR_E)
    asm.mov(1, 0)
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")  # sse
    asm.sub(9, 21, 25)  # T_eff - (p + 1)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)  # psi[i]
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_arp_fail")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_arp_fail")
    asm.ldr(10, 28, CTX_PSI)
    asm.str_d_reg_lsl3(0, 10, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_arp_i")
    asm.label("_arp_fail")
    emit_exit(asm, 12)

    # Full Data Gram: P_data = X'X (M x M), Q_data = X'Y (M x K)
    asm.label("_s1_gram")
    asm.ldr(25, 28, CTX_M)  # M
    asm.movz(26, 0)  # a = 0..M-1
    asm.label("_gram_a")
    asm.cmp(26, 25)
    asm.b_cond("ge", "_s1_dummies")
    asm.movz(27, 0)  # b = 0..a
    asm.label("_gram_b")
    asm.cmp(27, 26)
    asm.b_cond("gt", "_gram_q_init")
    asm.mul(9, 26, 22)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.mul(10, 27, 22)
    asm.add(1, 24, 10, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")
    asm.ldr(10, 28, CTX_P_DATA)
    asm.mul(11, 26, 25)
    asm.add(11, 11, 27)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.mul(12, 27, 25)
    asm.add(12, 12, 26)
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.add_imm(27, 27, 1)
    asm.b("_gram_b")

    asm.label("_gram_q_init")
    asm.movz(27, 0)  # j = 0..K-1
    asm.label("_gram_q")
    asm.cmp(27, 19)
    asm.b_cond("ge", "_gram_a_next")
    asm.mul(9, 26, 22)
    asm.add(0, 24, 9, shift_lsl=3)
    asm.ldr(10, 28, CTX_Y_COL)
    asm.mul(11, 27, 22)
    asm.add(1, 10, 11, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_dot_f64_neon")
    asm.ldr(10, 28, CTX_Q_DATA)
    asm.mul(11, 26, 19)
    asm.add(11, 11, 27)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(27, 27, 1)
    asm.b("_gram_q")

    asm.label("_gram_a_next")
    asm.add_imm(26, 26, 1)
    asm.b("_gram_a")

    # Precompute unit BGR (2010) eq. (9) SOC (diag(delta_i * ybar0_i)) and SUR Gram matrices
    asm.label("_s1_dummies")
    asm.ldr(23, 28, CTX_YBAR0)
    asm.ldr(24, 28, CTX_P_SOC1)
    asm.ldr(26, 28, CTX_Q_SOC1)
    asm.ldr(27, 28, CTX_PRIOR_DELTA)
    asm.movz(9, 0)  # l1 = 0..p-1
    asm.label("_dum_l1")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_dum_sur")
    asm.movz(10, 0)  # l2 = 0..p-1
    asm.label("_dum_l2")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_dum_qsoc")
    asm.movz(11, 0)  # i = 0..K-1
    asm.label("_dum_i1")
    asm.cmp(11, 19)
    asm.b_cond("ge", "_dum_l2_next")
    asm.ldr_d_reg_lsl3(0, 23, 11)
    asm.ldr_d_reg_lsl3(1, 27, 11)
    asm.fmul_d(0, 0, 1)  # delta_i * ybar0[i]
    asm.fmul_d(0, 0, 0)  # (delta_i * ybar0[i])^2
    asm.mul(12, 9, 19)
    asm.add(12, 12, 11)
    asm.mul(12, 12, 25)  # (l1*K + i)*M
    asm.mul(13, 10, 19)
    asm.add(13, 13, 11)
    asm.add(12, 12, 13)
    asm.str_d_reg_lsl3(0, 24, 12)
    asm.add_imm(11, 11, 1)
    asm.b("_dum_i1")
    asm.label("_dum_l2_next")
    asm.add_imm(10, 10, 1)
    asm.b("_dum_l2")

    asm.label("_dum_qsoc")
    asm.movz(11, 0)
    asm.label("_dum_i2")
    asm.cmp(11, 19)
    asm.b_cond("ge", "_dum_l1_next")
    asm.ldr_d_reg_lsl3(0, 23, 11)
    asm.ldr_d_reg_lsl3(1, 27, 11)
    asm.fmul_d(0, 0, 1)  # delta_i * ybar0[i]
    asm.fmul_d(0, 0, 0)  # (delta_i * ybar0[i])^2
    asm.mul(12, 9, 19)
    asm.add(12, 12, 11)
    asm.mul(12, 12, 19)
    asm.add(12, 12, 11)
    asm.str_d_reg_lsl3(0, 26, 12)
    asm.add_imm(11, 11, 1)
    asm.b("_dum_i2")
    asm.label("_dum_l1_next")
    asm.add_imm(9, 9, 1)
    asm.b("_dum_l1")

    # SUR Gram: vsur = [ybar0, ..., ybar0, 1.0] (stored transiently in omega_inv!)
    asm.label("_dum_sur")
    asm.ldr(24, 28, CTX_OMEGA_INV)  # transient vsur[M]
    asm.movz(9, 0)  # lag = 0..p-1
    asm.label("_sur_v_l")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_sur_v_int")
    asm.movz(10, 0)
    asm.label("_sur_v_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_sur_v_lnext")
    asm.ldr_d_reg_lsl3(0, 23, 10)
    asm.mul(11, 9, 19)
    asm.add(11, 11, 10)
    asm.str_d_reg_lsl3(0, 24, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_sur_v_j")
    asm.label("_sur_v_lnext")
    asm.add_imm(9, 9, 1)
    asm.b("_sur_v_l")

    asm.label("_sur_v_int")
    asm.mul(9, 19, 20)
    asm.ldr_d_lit(0, "c_one")
    asm.str_d_reg_lsl3(0, 24, 9)

    asm.ldr(26, 28, CTX_P_SUR1)
    asm.ldr(27, 28, CTX_Q_SUR1)
    asm.movz(9, 0)  # a = 0..M-1
    asm.label("_dsur_a")
    asm.cmp(9, 25)
    asm.b_cond("ge", "_stage2_grid")
    asm.ldr_d_reg_lsl3(0, 24, 9)  # vsur[a]
    asm.mul(12, 9, 25)
    asm.movz(10, 0)  # b = 0..M-1
    asm.label("_dsur_b")
    asm.cmp(10, 25)
    asm.b_cond("ge", "_dsur_q")
    asm.ldr_d_reg_lsl3(1, 24, 10)
    asm.fmul_d(1, 0, 1)
    asm.add(13, 12, 10)
    asm.str_d_reg_lsl3(1, 26, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_dsur_b")

    asm.label("_dsur_q")
    asm.mul(12, 9, 19)
    asm.movz(10, 0)  # j = 0..K-1
    asm.label("_dsur_j")
    asm.cmp(10, 19)
    asm.b_cond("ge", "_dsur_a_next")
    asm.ldr_d_reg_lsl3(1, 23, 10)
    asm.fmul_d(1, 0, 1)
    asm.add(13, 12, 10)
    asm.str_d_reg_lsl3(1, 27, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_dsur_j")

    asm.label("_dsur_a_next")
    asm.add_imm(9, 9, 1)
    asm.b("_dsur_a")

    # ---------------- Stage 2: 500-Point Exact GLP (2015) Marginal Likelihood Grid ----------------
    asm.label("_stage2_grid")
    asm.ldr(19, 28, CTX_N_GRID)
    asm.ldr(20, 28, CTX_GRID)
    asm.ldr(21, 28, CTX_LOG_ML)
    asm.movz(22, 0)  # g = 0..n_grid-1
    asm.movz(23, 0)  # best_idx = 0

    asm.label("_s2_loop")
    asm.cmp(22, 19)
    asm.b_cond("ge", "_s2_best")
    asm.lsl_imm(9, 22, 5)  # g * 32 bytes
    asm.add(9, 20, 9)
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 9, 8)
    asm.ldr_d(2, 9, 16)
    asm.ldr_d(3, 9, 24)
    asm.movz(0, 0)  # save_posterior = 0
    asm.bl("_eval_grid_point")
    asm.cbz(0, "_s2_ok")
    emit_exit(asm, 12)

    asm.label("_s2_ok")
    asm.str_d_reg_lsl3(0, 21, 22)  # log_ml[g]
    asm.cbz(22, "_s2_upd")
    asm.fcmp_d(0, 8)
    asm.b_cond("le", "_s2_next")
    asm.label("_s2_upd")
    asm.fmov_d(8, 0)  # best_log_ml
    asm.mov(23, 22)  # best_idx
    asm.label("_s2_next")
    asm.add_imm(22, 22, 1)
    asm.b("_s2_loop")

    # Re-evaluate at best_idx with save_posterior = 1
    asm.label("_s2_best")
    asm.str(23, 28, CTX_BEST_IDX)
    asm.lsl_imm(9, 23, 5)
    asm.add(9, 20, 9)
    asm.ldr_d(0, 9, 0)
    asm.ldr_d(1, 9, 8)
    asm.ldr_d(2, 9, 16)
    asm.ldr_d(3, 9, 24)
    asm.movz(0, 1)  # save_posterior = 1
    asm.bl("_eval_grid_point")
    asm.cbz(0, "_s2_done")
    emit_exit(asm, 12)

    asm.label("_s2_done")
    asm.str_d(0, 28, CTX_BEST_LML)
    asm.str_d(1, 28, CTX_D_POST_BEST)

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 28, CTX_T_GRID_TICKS)

    # ---------------- Stage 3 & 4: Posterior Simulation & Exact Quantiles ----------------
    asm.bl("_run_posterior_sim")

    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 28, CTX_T_END_TICKS)

    # ---------------- Pack 128-Byte Output Header & Write File ----------------
    asm.ldr(19, 28, CTX_OUT_BUF)
    asm.mov_imm64(9, MAGIC_OUT)
    asm.str(9, 19, 0)
    asm.ldr(9, 28, CTX_T_EFF)
    asm.str(9, 19, 8)
    asm.ldr(9, 28, CTX_K)
    asm.str(9, 19, 16)
    asm.ldr(9, 28, CTX_P)
    asm.str(9, 19, 24)
    asm.ldr(9, 28, CTX_M)
    asm.str(9, 19, 32)
    asm.ldr(9, 28, CTX_N_GRID)
    asm.str(9, 19, 40)
    asm.ldr(9, 28, CTX_N_DRAWS)
    asm.str(9, 19, 48)
    asm.ldr(9, 28, CTX_H_IRF)
    asm.str(9, 19, 56)
    asm.ldr(9, 28, CTX_H_FCST)
    asm.str(9, 19, 64)
    asm.ldr(9, 28, CTX_BEST_IDX)
    asm.str(9, 19, 72)
    asm.ldr_d(0, 28, CTX_BEST_LML)
    asm.str_d(0, 19, 80)
    asm.ldr_d(0, 28, CTX_D_POST_BEST)
    asm.str_d(0, 19, 88)

    asm.ldr(9, 28, CTX_T0_TICKS)
    asm.ldr(10, 28, CTX_T_GRID_TICKS)
    asm.ldr(11, 28, CTX_T_END_TICKS)
    asm.sub(12, 11, 9)  # compute_ticks
    asm.sub(13, 10, 9)  # grid_ticks
    asm.sub(14, 11, 10)  # sim_ticks
    asm.str(12, 19, 96)
    asm.ldr(15, 28, CTX_CNTFRQ)
    asm.str(15, 19, 104)
    asm.str(13, 19, 112)
    asm.str(14, 19, 120)

    asm.ldr(0, 28, CTX_OUT_PATH)
    asm.mov(1, 19)
    asm.ldr(2, 28, CTX_OUT_BYTES)
    asm.bl("_write_file")

    # Print concise stdout summary (NaN/Inf-guarded _print_f64 + _print_u64)
    emit_write_literal(asm, "str_p1", b"bvar_arm64: best_idx=")
    asm.ldr(0, 28, CTX_BEST_IDX)
    asm.bl("_print_u64")
    emit_write_literal(asm, "str_p2", b" log_ml=")
    asm.ldr_d(0, 28, CTX_BEST_LML)
    asm.bl("_print_f64")
    emit_write_literal(asm, "str_p3", b" compute_ms=")
    asm.ldr(9, 28, CTX_T_END_TICKS)
    asm.ldr(10, 28, CTX_T0_TICKS)
    asm.sub(9, 9, 10)
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d_lit(1, "c_1000")
    asm.fmul_d(0, 0, 1)
    asm.ldr(11, 28, CTX_CNTFRQ)
    asm.ucvtf_d_x(2, 11)
    asm.fdiv_d(0, 0, 2)
    asm.bl("_print_f64")
    emit_print_newline(asm, "str_nl")
    emit_exit(asm, 0)


def build() -> dict:
    asm = Arm64Asm()
    _add_constants(asm)
    emit_entry_and_pipeline(asm)
    emit_math_routines(asm)
    emit_neon_vec_routines(asm)
    emit_linalg_routines(asm)
    emit_prng_routines(asm)
    emit_quickselect_routines(asm)
    emit_add_prior_and_dummy_rss(asm)
    emit_eval_grid_point(asm)
    emit_stage3_posterior_sim(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    out_path = ROOT / "dist" / "bvar_arm64"
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="bvar_arm64")
    return info


if __name__ == "__main__":
    meta = build()
    print(json.dumps(meta, indent=2))
