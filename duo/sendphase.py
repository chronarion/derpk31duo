"""The band send's and the RTX's points in the lockstep's phase stamps (lockstep.py PCOLS >= 32: K31_LS_STAMPS=1 on a tree
whose send stamps them, 12-17): per layer group, us p50 (p10, p90) after h ready, then the steps between them. Standard
library only.

Columns (GPU global timer, ns, unless said): [0] h ready, [17] the merged kernel's latent rows out, [20] the front's
picks, [21] its word, [22] the band hint out, [23] its early word (K31_FRONT_EARLY: the send then waits for it, not [21]);
the send's [14] rows stored, fenced and announced (K31_BAND_ROWS_EARLY: [28] is then the work list's alone),
[24] word seen, [25] plan done, [26] latent rows seen, [27] the
two sides joined, [28] the header and rows stored and fenced, [29] the tag out; [1] the finish's start (MegaMoE has
ended), [2] the RTX's answer known; [30] / [31] the RTX's own times of the call, in its own clock, ns after it saw the
tag: released (the request copied) | first worker at work << 32, last sum stored | done << 32.
  the crossings = (answer known - tag out) - (the RTX's tag seen -> done): the tag's way to the RTX's poller plus the
  done tag's way back to the finish (the two clocks never mix); the RTX's own steps (released -> first worker,
  released -> done, sum stored -> done) and picks -> answer known (also where the finish waited) are each call's
  differences (window QSENDW)
   python3 -I sendphase.py ls-phase-A.bin [ls-phase-B.bin ...] [CALLS=8]"""
import re
import struct
import sys

HDR = struct.Struct("<dqq")


def rows_of(path, calls):
    raw = open(path, "rb").read()
    off, seen, out = 0, set(), []
    while off + HDR.size <= len(raw):
        _, rows, cols = HDR.unpack_from(raw, off)
        off += HDR.size
        v = struct.unpack_from("<%dq" % (rows * cols), raw, off)
        off += rows * cols * 8
        if cols < 32:
            raise SystemExit(f"{path}: {cols} columns a row: a tree without the send's stamps (PCOLS 32)")
        for r in range(rows):
            row = v[r * cols:(r + 1) * cols]
            layer, call = divmod(r, calls)
            if call or layer == 0 or row[0] <= 0 or row[15] <= 0 or (row[15], layer) in seen:
                continue
            seen.add((row[15], layer))
            out.append((layer, row))
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def f(xs):
    return f"{q(xs, .5):6.1f} ({q(xs, .1):6.1f}, {q(xs, .9):6.1f})" + (f" n={len(xs)}" if xs else " n=0")


def lo32(v):
    return v & 0xFFFFFFFF


def hi32(v):
    return (v >> 32) & 0xFFFFFFFF


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("CALLS=")]
    calls = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("CALLS=")), "8"))
    if not args:
        raise SystemExit(__doc__)
    for path in args:
        recs = rows_of(path, calls)
        m = re.search(r"ls-phase-([A-H])", path)
        print(f"SEND {path}: station {m.group(1) if m else '?'}, {len(recs)} layer rows (call 0, distinct sequences)")
        for g, lo, hi in (("1-35", 1, 35), ("36-92", 36, 92), ("all", 1, 92)):
            sel = [row for L, row in recs if lo <= L <= hi]
            sent = [row for row in sel if row[29] > 0 and row[24] > 0]

            def after_h(i, rows=sel):
                return [(row[i] - row[0]) / 1e3 for row in rows if row[i] > 0]

            def gap(i, j, rows=sent):
                return [(row[j] - row[i]) / 1e3 for row in rows if row[i] > 0 and row[j] > 0]

            print(f"SEND {g}: {len(sel)} rows, {len(sent)} with a tag; us after h ready, p50 (p10, p90):")
            for name, i in (("latent rows out [17]", 17), ("picks [20]", 20), ("front's word [21]", 21),
                            ("hint out [22]", 22), ("early word out [23]", 23), ("send: word seen [24]", 24),
                            ("send: plan done [25]", 25), ("send: rows announced [14]", 14),
                            ("send: rows seen [26]", 26), ("send: joined [27]", 27), ("send: stored, fenced [28]", 28),
                            ("send: tag out [29]", 29), ("finish start [1]", 1), ("answer known [2]", 2)):
                print(f"   {name:28s} {f(after_h(i))}")
            print(f"   the steps (us):")
            early = [row for row in sent if row[23] > 0]          # K31_FRONT_EARLY: the send waited for [23], not [21]
            if early:
                print(f"   picks -> early word          {f(gap(20, 23, early))}   (K31_FRONT_EARLY, {len(early)} rows)")
                print(f"   early word -> seen           {f(gap(23, 24, early))}")
                print(f"   early word -> front's word   {f(gap(23, 21, early))}   (the lead the send got)")
            rowse = [row for row in sent if row[14] > 0]          # K31_BAND_ROWS_EARLY: the rows stored and announced
            if rowse:
                print(f"   rows seen -> announced       {f(gap(26, 14, rowse))}   (K31_BAND_ROWS_EARLY, {len(rowse)} rows)")
                print(f"   announced -> tag out         {f(gap(14, 29, rowse))}   (the RTX's time to copy them first)")
            print(f"   word -> seen                 {f(gap(21, 24))}")
            print(f"   seen -> plan done            {f(gap(24, 25))}")
            print(f"   rows out -> rows seen        {f(gap(17, 26))}")
            later = [(row[27] - max(row[25], row[26])) / 1e3 for row in sent if row[25] > 0 and row[26] > 0]
            print(f"   the later side -> joined     {f(later)}   (the rows' side last in "
                  f"{sum(1 for row in sent if row[26] > row[25])} of {len(sent)})")
            print(f"   joined -> stored, fenced     {f(gap(27, 28))}")
            print(f"   fenced -> tag out            {f(gap(28, 29))}")
            print(f"   word -> tag out              {f(gap(21, 29))}")
            print(f"   hint out -> tag out          {f(gap(22, 29))}   (the hint's lead on the call)")
            rtx = [row for row in sent if row[2] > 0 and row[31] > 0]
            print(f"   RTX: seen -> released        {f([lo32(row[30]) / 1e3 for row in rtx])}")
            print(f"   RTX: seen -> first worker    {f([hi32(row[30]) / 1e3 for row in rtx])}")
            print(f"   RTX: seen -> sum stored      {f([lo32(row[31]) / 1e3 for row in rtx])}")
            print(f"   RTX: seen -> done            {f([hi32(row[31]) / 1e3 for row in rtx])}")
            # (window QSENDW: the RTX's own steps, each call's difference in its own clock)
            print(f"   RTX: released -> first worker {f([(hi32(row[30]) - lo32(row[30])) / 1e3 for row in rtx])}")
            print(f"   RTX: released -> done        {f([(hi32(row[31]) - lo32(row[30])) / 1e3 for row in rtx])}")
            print(f"   RTX: sum stored -> done      {f([(hi32(row[31]) - lo32(row[31])) / 1e3 for row in rtx])}")
            print(f"   tag out -> answer known      {f(gap(29, 2, rtx))}")
            print(f"   the crossings                {f([((row[2] - row[29]) - hi32(row[31])) / 1e3 for row in rtx])}")
            waited = [row for row in rtx if 0 < row[1] < row[2]]
            print(f"   picks -> answer known        {f(gap(20, 2, rtx))}")
            print(f"   ... where the finish waited  {f(gap(20, 2, waited))}   ({len(waited)} of {len(rtx)} calls)")
            mw = sum(max(0, row[2] - row[1]) for row in sel if row[1] > 0 and row[2] > 0) / 1e3 / max(1, len(sel))
            print(f"   the finish's wait ([2] - [1], >= 0) mean {mw:.2f}   ({mw * (hi - lo + 1) / 1e3:.3f} ms a step over "
                  f"{hi - lo + 1} layers)")


if __name__ == "__main__":
    main()
