"""Two stations' dumps of the same mismatching call (lockstep.py: ls-dump-A-sSTEP-tTAG.bin and the B one), compared row
by row: which rows differ, and whether they are real rows of the step or padding rows of a CUDA graph's padded batch
(real rows of the call: the step's real rows less the call's first row, at most the call's rows). Standard library
only. Exit status 0 when only padding rows differ (the checksum's alarm was false), 1 when a real row differs.
   python3 -I lsdump.py A.bin B.bin"""
import struct
import sys

MAGIC = 0x4C53444D50
FIELDS = ("magic", "seq", "rows_in_call", "real_rows_in_step", "row0", "rows_dumped", "peer_cks0", "peer_cks1",
          "own_cks0", "own_cks1", "cols")


def load(path: str):
    raw = open(path, "rb").read()
    hd = dict(zip(FIELDS, struct.unpack_from("<11Q", raw, 0)))
    if hd["magic"] != MAGIC:
        raise SystemExit(f"{path}: not a lockstep dump (magic {hd['magic']:#x})")
    n = hd["rows_dumped"] * hd["cols"]
    words = struct.unpack_from(f"<{n}H", raw, 128)
    return hd, words


def bf16(w: int) -> float:
    return struct.unpack("<f", struct.pack("<I", w << 16))[0]


def main() -> int:
    (ha, wa), (hb, wb) = load(sys.argv[1]), load(sys.argv[2])
    for k in ("seq", "rows_in_call", "real_rows_in_step", "row0", "cols"):
        if ha[k] != hb[k]:
            print(f"the dumps differ in {k}: A {ha[k]}, B {hb[k]} (not the same call?)")
    seq = ha["seq"]
    cols = ha["cols"]
    rows = min(ha["rows_dumped"], hb["rows_dumped"])
    real = max(0, min(ha["rows_in_call"], ha["real_rows_in_step"] - ha["row0"]))
    print(f"step {seq >> 8}, layer tag {seq & 255}: a call of {ha['rows_in_call']} rows from row {ha['row0']} of a step "
          f"with {ha['real_rows_in_step']} real rows -> {real} real rows in the call; {rows} rows dumped, {cols} columns")
    print(f"checksums: A {ha['own_cks0']:#x}/{ha['own_cks1']:#x} (B saw {hb['peer_cks0']:#x}/{hb['peer_cks1']:#x}); "
          f"B {hb['own_cks0']:#x}/{hb['own_cks1']:#x} (A saw {ha['peer_cks0']:#x}/{ha['peer_cks1']:#x})")
    bad_real, bad_pad = [], []
    for r in range(rows):
        a, b = wa[r * cols:(r + 1) * cols], wb[r * cols:(r + 1) * cols]
        if a == b:
            continue
        diff = [i for i in range(cols) if a[i] != b[i]]
        md = max(abs(bf16(a[i]) - bf16(b[i])) for i in diff)
        (bad_real if r < real else bad_pad).append((r, len(diff), md))
    for name, lst in (("real", bad_real), ("padding", bad_pad)):
        if lst:
            print(f"{name} rows that differ: " + ", ".join(f"row {r} ({n} of {cols} values, max |diff| {md:.3g})"
                                                         for r, n, md in lst))
        else:
            print(f"{name} rows that differ: none")
    if rows < ha["rows_in_call"]:
        print(f"(rows {rows}..{ha['rows_in_call'] - 1} were not dumped)")
    print("VERDICT: " + ("a real row differs" if bad_real else
                         "only padding rows differ (a false alarm)" if bad_pad else "no dumped row differs"))
    return 1 if bad_real else 0


if __name__ == "__main__":
    sys.exit(main())
