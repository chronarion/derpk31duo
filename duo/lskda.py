"""K31_LS_KDA_HEADS' stamps (lockstep.py stamps_k: DUMP_DIR/ls-kda-ROLE.bin, one snapshot every few seconds; docs/kda-heads.md):
per station, over the latched (layer, forward) rows: how long o_proj waited for the peer's rows after its own half, and
what it would have had to spare.
   python3 -I duo/lskda.py ls-kda-A.bin [ls-kda-B.bin]"""
import struct
import sys


def rows(path):
    out, seen = [], set()
    with open(path, "rb") as f:
        while True:
            hd = f.read(24)
            if len(hd) < 24:
                return out
            _, n, c = struct.unpack("<dqq", hd)
            data = f.read(8 * n * c)
            if len(data) < 8 * n * c:
                return out
            v = struct.unpack(f"<{n * c}q", data)
            for i in range(n):
                r = v[i * c:(i + 1) * c]
                if r[5] and (i, r[5]) not in seen:
                    seen.add((i, r[5]))
                    out.append((i, r))


def pct(v, *ps):
    v = sorted(v)
    return " / ".join(f"{v[min(len(v) - 1, int(p / 100 * len(v)))]:.1f}" for p in ps)


for path in sys.argv[1:]:
    start, own, seen, own_last, end, ring, last, rlast = ([] for _ in range(8))
    for i, r in rows(path):
        s, o, p, ol, e, q, rg = r[:7]
        if not (s < o <= p < e) or e - s > 400_000 or not 0 < s - rg < 400_000 and rg >= s + 400_000:
            continue                              # (a snapshot taken while the row was being written)
        own.append((o - s) / 1e3)
        seen.append((p - o) / 1e3)
        end.append((e - s) / 1e3)
        if abs(p - rg) < 400_000:
            ring.append((p - rg) / 1e3)
            if p <= r[7] < p + 400_000:
                rlast.append((r[7] - rg) / 1e3)
        if p <= r[7] < p + 400_000:
            last.append((r[7] - p) / 1e3)
    if not own:
        print(f"{path}: no rows")
        continue
    n = len(own)
    print(f"{path}: {n} o_proj calls (p10 / p50 / p90 / p99 us)")
    print(f"  own half (block 0)                {pct(own, 10, 50, 90, 99)}")
    print(f"  waited for the peer's rows        {pct(seen, 10, 50, 90, 99)}; mean {sum(seen) / n:.1f}; at once (< 1.5 us) "
          f"in {100 * sum(x < 1.5 for x in seen) / n:.0f}%")
    print(f"  own rows sent -> the peer's seen  {pct(ring, 10, 50, 90, 99) if ring else '-'}")
    if last:                                      # (the rows cross in six messages: the line above is the first's)
        print(f"  ... its last message's            {pct(rlast, 10, 50, 90, 99)}; {pct(last, 10, 50, 90, 99)} after the first's")
    print(f"  o_proj in all                     {pct(end, 10, 50, 90, 99)}")
