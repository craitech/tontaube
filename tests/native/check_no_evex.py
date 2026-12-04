"""Disassembly gate of the Turbo CPU engine (turbo/engine/): a binary built without -march must contain no EVEX-encoded
instruction (AVX-512, AVX-512VL on ymm / xmm, k registers) outside the functions that carry the TT_AVX512 target
attribute, so that it runs on a CPU without AVX-512 up to the point where the run-time check has chosen a kernel family.
Those functions are the x86_avx512 namespace of turbo/engine/tt_engine.cpp (the only place the attribute is used;
this script checks that with the source) and, in a binary that contains Flash's decoder (turbo_dev), the kernel
namespaces kern::avx512 and kern::vnni256 of tontaube/native/kern/ (every one of them is opened inside a
KERN_TARGET_BEGIN region of an AVX-512 target and called only after kern::has_avx512() / has_vnni256()).

    python tests/native/check_no_evex.py BINARY [--source turbo/engine]

Exit status 0: no EVEX instruction outside the allowed functions (the numbers are printed; with --require-evex the
allowed functions must contain some, which proves the scan sees them); 1: a violation (each is listed); 2: not usable.
An instruction is EVEX-encoded when its first byte (after the legacy prefixes) is 0x62: that byte is the BOUND opcode
in 32-bit code and the EVEX prefix in 64-bit code, so no ambiguity.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ALLOWED = re.compile(r"\bx86_avx512::|\bkern::(avx512|vnni256|avx512bf16)::")                 # demangled symbol names (clones such as .constprop.0 keep the prefix)
LEGACY = {"66", "f2", "f3", "2e", "3e", "26", "36", "64", "65", "67", "f0"}
FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\t((?:[0-9a-f]{2} )+)\s*\t?(.*)$")


def avx512_users(source: Path) -> list:
    """The files under `source` that mention TT_AVX512 other than the macro's definition and its one use for X_ATTR."""
    found = []
    for p in sorted(source.glob("*")):
        if p.suffix not in (".cpp", ".h", ".inc"):
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "TT_AVX512" in line and not re.search(r"#define (TT_AVX512|X_ATTR TT_AVX512)\b", line):
                found.append(f"{p.name}:{n}: {line.strip()}")
    return found


def scan(binary: str):
    """(instructions, [(function, address, text)] of every EVEX instruction) of `binary`."""
    out = subprocess.run(["objdump", "-d", "-C", "-w", binary],
                         capture_output=True, text=True, check=True).stdout
    func, n, evex = None, 0, []
    for line in out.splitlines():
        m = FUNC.match(line)
        if m:
            func = m.group(1)
            continue
        m = INSN.match(line)
        if not m or func is None:
            continue
        n += 1
        b = m.group(2).split()
        i = 0
        while i < len(b) and b[i] in LEGACY:
            i += 1
        if i < len(b) and b[i] == "62":
            evex.append((func, m.group(1), m.group(3).strip()))
    return n, evex


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary")
    ap.add_argument("--source", default=str(Path(__file__).resolve().parents[2] / "turbo" / "engine"),
                    help="folder with the sources (default: turbo/engine)")
    ap.add_argument("--require-evex", action="store_true", help="fail unless the allowed functions do contain EVEX instructions")
    a = ap.parse_args()
    users = avx512_users(Path(a.source))
    if users:
        print("TT_AVX512 is used outside the x86_avx512 namespace's macro; the allowed set below is not complete:", *users, sep="\n  ")
        return 2
    n, evex = scan(a.binary)
    if n == 0:
        print("no instructions found: is objdump installed and is the file an x86-64 binary?")
        return 2
    bad = [e for e in evex if not ALLOWED.search(e[0])]
    ok = len(evex) - len(bad)
    print(f"{a.binary}: {n} instructions, {len(evex)} EVEX-encoded: {ok} in AVX-512 target functions (allowed), {len(bad)} elsewhere")
    for f, addr, text in bad[:20]:
        print(f"  VIOLATION {addr} in {f}: {text}")
    if bad:
        return 1
    if a.require_evex and ok == 0:
        print("no EVEX instruction in the allowed functions: the scan does not see them")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
