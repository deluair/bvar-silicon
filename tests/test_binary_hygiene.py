"""Gate 3: Binary hygiene, codesign, full-disassembly NEON/reg-31 audit, manifest & zero-leak scan."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "bvar_arm64"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
FETCH_SCRIPT = ROOT / "scripts" / "fetch_data.py"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAIL_DOMAINS = {"users.noreply.github.com"}
SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)

NEON_FP64_ARITH_RE = re.compile(
    r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp)\.2d\b"
)
NEON_VEC_OP_RE = re.compile(
    r"\b(fmla|fmls|fmul|fadd|fsub|fdiv|fsqrt|fabs|fmax|fmin|fmaxp|faddp|"
    r"dup|fcmge|fcmeq|bsl|fcvtns|scvtf|shl|ushr|add|sub|and|orr|eor|mov|ins|umov)\.(2d|16b|d)\b"
)
REG31_RE = re.compile(r"\b(sp|xzr|wsp|wzr)\b")
ALLOWED_REG31_INSN_RE = re.compile(
    r"^((stp|ldp|str|ldr)\s+[^\[\n]+\[sp(?:,\s*#-?0x[0-9a-f]+)?\](?:!|,\s*#0x[0-9a-f]+)?$"
    r"|(sub|add)\s+sp,\s*sp,\s*#0x[0-9a-f]+$"
    r"|add\s+x\d+,\s*sp,\s*#0x[0-9a-f]+)$"
)
UNSAFE_FMAXNM_RE = re.compile(r"\bf(max|min)nm\b")

TEXT_SUFFIXES = {".py", ".c", ".h", ".m", ".sh", ".md", ".json", ".csv", ".txt", ".toml", ".yml", ".yaml"}


def test_binary_exists_and_under_64kib() -> None:
    assert BIN_PATH.is_file(), f"Missing binary: {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B outside (4096, 65536]"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(BIN_PATH)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed rc={proc.returncode}:\n{proc.stderr}"
    assert proc.stdout.strip() == "", f"Found undefined libc/libm symbols:\n{proc.stdout}"


def test_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], check=False, capture_output=True, text=True)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"codesign -vvv failed:\n{combined}"
    assert "valid on disk" in combined
    assert "satisfies its Designated Requirement" in combined


def test_full_disassembly_neon_reg31_and_syscalls() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_PATH)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", ln)]
    assert len(insn_lines) >= 2000, f"Unexpectedly small instruction stream: {len(insn_lines)}"
    full_insns = "\n".join(insn_lines)

    # Zero invalid .long encodings
    assert ".long" not in full_insns, "Found invalid .long encoding in disassembly"

    # Genuine 128-bit NEON FP64 arithmetic & vector opcodes
    for mnemonic in ("fmla.2d", "fmls.2d", "fmul.2d", "fadd.2d", "fdiv.2d", "fsqrt.2d", "faddp.2d", "dup.2d"):
        assert mnemonic in dis, f"Missing expected NEON FP64 opcode: {mnemonic}"
    fp64_arith_ops = NEON_FP64_ARITH_RE.findall(dis)
    vec_ops = NEON_VEC_OP_RE.findall(dis)
    assert len(fp64_arith_ops) >= 35, f"Expected >= 35 NEON FP64 arithmetic opcodes, found {len(fp64_arith_ops)}"
    assert len(vec_ops) >= 50, f"Expected >= 50 NEON vector opcodes, found {len(vec_ops)}"

    # Direct XNU syscalls + monotonic CNTVCT_EL0 / CNTFRQ_EL0 hardware timer
    assert "svc\t#0x80" in dis or "svc #0x80" in dis, "Missing direct XNU svc #0x80 syscall"
    assert "CNTVCT_EL0" in dis and "CNTFRQ_EL0" in dis, "Missing CNTVCT_EL0/CNTFRQ_EL0 timer reads"

    # Full-disassembly register-31 audit: EVERY instruction referencing sp/xzr/wsp/wzr must be
    # a strictly valid stack-frame save/restore, stack pointer adjustment, or stack buffer address.
    bad_reg31: list[str] = []
    for ln in insn_lines:
        body = ln.split(None, 2)[2].strip()
        if REG31_RE.search(body) and not ALLOWED_REG31_INSN_RE.match(body):
            bad_reg31.append(ln)
    assert not bad_reg31, "Unexpected register-31 (sp/xzr/wsp/wzr) instruction(s):\n" + "\n".join(bad_reg31)
    assert not UNSAFE_FMAXNM_RE.search(full_insns), "Unsafe NaN-swallowing fmaxnm/fminnm found"


def test_no_private_paths_emails_secrets_or_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    if wf_dir.exists():
        assert not [p for p in wf_dir.iterdir() if p.is_file()], "Forbidden .github/workflows present"

    leaks: list[str] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {".git", "dist", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in rel.parts):
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES and p.name != ".gitattributes":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if p.resolve() == pathlib.Path(__file__).resolve() and (
                "PRIVATE_PATH_RE" in line or "EMAIL_RE" in line or "ALLOWED_EMAIL_DOMAINS" in line or "SECRET_RE" in line
            ):
                continue
            if PRIVATE_PATH_RE.search(line):
                leaks.append(f"PATH {rel}:{lineno}")
            for em in EMAIL_RE.findall(line):
                domain = em.rsplit("@", 1)[-1].lower()
                if domain not in ALLOWED_EMAIL_DOMAINS:
                    leaks.append(f"EMAIL {rel}:{lineno}: {em}")
            if SECRET_RE.search(line):
                leaks.append(f"SECRET {rel}:{lineno}")
    assert not leaks, "Hygiene leaks detected:\n" + "\n".join(leaks)


def test_manifest_sha256_integrity_and_cache_idempotency() -> None:
    before_bytes = MANIFEST_PATH.read_bytes()
    m = json.loads(before_bytes.decode("utf-8"))
    assert m["data_provenance"] == "PRIMARY_SOURCE_FRED"
    assert "Canonical" not in m["dataset"]
    assert len(m["sources"]) == 8
    assert len(m["citations"]) >= 6
    for sid, info in m["sources"].items():
        raw_p = ROOT / info["raw_file"]
        assert raw_p.is_file(), f"Missing raw FRED CSV for {sid}"
        raw_b = raw_p.read_bytes()
        assert b"\r\n" not in raw_b, f"CRLF detected in {raw_p}"
        assert len(raw_b) == info["bytes"]
        assert hashlib.sha256(raw_b).hexdigest() == info["sha256"]
    for key in ("csv", "binary"):
        info = m["outputs"][key]
        out_p = ROOT / info["path"]
        assert out_p.is_file(), f"Missing output {key}: {out_p}"
        out_b = out_p.read_bytes()
        if key == "csv":
            assert b"\r\n" not in out_b, f"CRLF detected in {out_p}"
        assert len(out_b) == info["bytes"]
        assert hashlib.sha256(out_b).hexdigest() == info["sha256"]

    # Re-running fetch_data.py without --refetch must NOT rewrite retrieved_utc or manifest bytes
    proc = subprocess.run([sys.executable, str(FETCH_SCRIPT)], check=True, capture_output=True, text=True)
    assert proc.returncode == 0
    after_bytes = MANIFEST_PATH.read_bytes()
    assert after_bytes == before_bytes, "fetch_data.py mutated data/manifest.json (e.g. retrieved_utc) on cache hit"
