"""MM-D's task table (docs/mmd-design.md, section 3): the layout that MegaMoE's decode build reads
(overlay/megamoe_k31_mmd, namespace k31mmd in its scheduler header) and unitk writes, with a torch reference that
defines it. unitk's Triton writer (P1) must give these bytes exactly; tests/test_mm_d_cpu.py checks the reference
against the served kernel's semantics (what the index half gives each consumer).

One table per call, from the call's MegaMoE row ids [T, 16] (-1: cut or padded) and weights [T, 16] (the floats unitk
writes to the index half):
  0     n, T, D, seq      u32 x 4: entries (distinct rows), tokens, entries on staging rows (row < num_host), a counter
  16    tok_slots[16]     u16: token t's picks with a row (bit k)
  48    fresh             u32: 1 when written for a call; the kernel's SM 0 clears it at the call's end, so a call
                          whose path wrote no table finds 0 and runs K2's code instead of a stale table
  52    late              u32: staged-last (K31_MM_D_LATE, docs/mmd-design.md 9): the last `late` entries are staging rows
                          (row < late_ns) that the stager may still be copying; 0 = off
  56    go                u32: the stager writes the call counter here after its own dependency wait (MegaMoE's start)
  60    ready             u32: ... and here when every record of the call is in its rows (the late entries' tasks)
  64    rm[256]           u32: entry i's row (bits 0-15) and its tokens (bits 16-31)
  1088  slots[256]        u64: entry i, token t's top-k slot in bits 4t..4t+3 (where its token bit is set)
  3200  w[256][16]        f32: entry i, token t's weight; 0 where t is not routed to the entry, and for t >= T
Entries in ascending row order: the order in which the served kernel's counts number the pool blocks. Staged-last
(late_ns > 0): the rows >= late_ns ascending, then the rows < late_ns ascending (the staging rows go last).
"""
import torch

TOK_SLOTS_OFF, FRESH_OFF, RM_OFF, SLOTS_OFF, W_OFF = 16, 48, 64, 1088, 3200
LATE_OFF, GO_OFF, READY_OFF = 52, 56, 60
CONSUMED_OFF = 64                       # in the MM-D part's static words: the last call counter MegaMoE started on
STAGER_SMS_OFF = 68                     # ...: the late stager's grid (MegaMoE's fair wave leaves its SMs out)
FALLBACK_OFF = 72                       # ...: staged-last calls that found no fresh go and waited for the grid
MAX_ENTRIES, MAX_TOKENS = 256, 16
TABLE_BYTES = 19712
PART_OFFSET = 256 + 160 * 128           # k31x.EXT_BYTES: the K31X block's MM-D part
STATIC_BYTES = 1024                     # the part's static words and prebuilt maps (docs/mmd-design.md, 4.4)
TABLE_OFFSET = PART_OFFSET + STATIC_BYTES
FLAG = 16                               # K31X flags bit (k31x.MMD): this layer's calls come with tables
assert W_OFF + MAX_ENTRIES * MAX_TOKENS * 4 <= TABLE_BYTES and TABLE_BYTES % 128 == 0


def build(rows: torch.Tensor, w: torch.Tensor, num_host: int, seq: int = 0, late_ns: int = 0) -> torch.Tensor:
    """The table (uint8 [TABLE_BYTES], on rows' device) for one call: rows int [T, 16], w float32 [T, 16]. late_ns > 0:
    staged-last, the entries on rows < late_ns (the staging rows) last, counted in `late`."""
    T, K = rows.shape
    assert K == 16 and 1 <= T <= MAX_TOKENS and w.shape == rows.shape and w.dtype == torch.float32
    rows, w = rows.cpu().to(torch.int64), w.cpu()
    tbl = torch.zeros(TABLE_BYTES, dtype=torch.uint8)
    present = sorted({int(r) for r in rows.flatten().tolist() if r >= 0})
    if late_ns > 0:                                   # the HBM rows first, the staging rows last (each ascending)
        present = [r for r in present if r >= late_ns] + [r for r in present if r < late_ns]
    n = len(present)
    assert n <= MAX_ENTRIES and all(r < 65536 for r in present)
    entry = {r: i for i, r in enumerate(present)}
    rm = [r for r in present]
    slots = [0] * n
    wt = torch.zeros((MAX_ENTRIES, MAX_TOKENS), dtype=torch.float32)
    tok = [0] * MAX_TOKENS
    for t in range(T):
        for k in range(K):
            r = int(rows[t, k])
            if r < 0:
                continue
            i = entry[r]
            assert not (rm[i] >> 16) & (1 << t), f"token {t} picks row {r} twice"
            rm[i] |= 1 << (16 + t)
            slots[i] |= k << (4 * t)
            wt[i, t] = w[t, k]
            tok[t] |= 1 << k
    hdr = torch.tensor([n, T, sum(1 for r in present if r < num_host), seq & 0xFFFFFFFF], dtype=torch.int64)
    tbl[0:16] = hdr.to(torch.int32).view(torch.uint8)
    tbl[TOK_SLOTS_OFF:TOK_SLOTS_OFF + 32] = torch.tensor(tok, dtype=torch.int32).to(torch.int16).view(torch.uint8)
    tbl[FRESH_OFF:FRESH_OFF + 4] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    tbl[LATE_OFF:LATE_OFF + 4] = torch.tensor([sum(1 for r in present if r < late_ns)], dtype=torch.int32).view(
        torch.uint8)
    if n:
        tbl[RM_OFF:RM_OFF + 4 * n] = torch.tensor(rm, dtype=torch.int64).to(torch.int32).view(torch.uint8)
        tbl[SLOTS_OFF:SLOTS_OFF + 8 * n] = torch.tensor([s - (1 << 64) if s >= 1 << 63 else s for s in slots],
                                                        dtype=torch.int64).view(torch.uint8)
    tbl[W_OFF:W_OFF + 4 * MAX_ENTRIES * MAX_TOKENS] = wt.flatten().view(torch.uint8)
    return tbl


def parse(tbl: torch.Tensor) -> dict:
    """The table's fields (python values; w as float32 [n, 16])."""
    t = tbl.cpu()
    n, T, D, seq = [int(v) & 0xFFFFFFFF for v in t[0:16].view(torch.int32).tolist()]
    tok = [int(v) & 0xFFFF for v in t[TOK_SLOTS_OFF:TOK_SLOTS_OFF + 32].view(torch.int16).tolist()]
    rm = [int(v) & 0xFFFFFFFF for v in t[RM_OFF:RM_OFF + 4 * n].view(torch.int32).tolist()]
    sl = [int(v) & 0xFFFFFFFFFFFFFFFF for v in t[SLOTS_OFF:SLOTS_OFF + 8 * n].view(torch.int64).tolist()]
    w = t[W_OFF:W_OFF + 4 * MAX_ENTRIES * MAX_TOKENS].view(torch.float32).view(MAX_ENTRIES, MAX_TOKENS)[:n].clone()
    fresh = int(t[FRESH_OFF:FRESH_OFF + 4].view(torch.int32))
    late, go, ready = [int(v) & 0xFFFFFFFF for v in t[LATE_OFF:LATE_OFF + 12].view(torch.int32).tolist()]
    return {"n": n, "T": T, "D": D, "seq": seq, "fresh": fresh, "late": late, "go": go, "ready": ready,
            "tok_slots": tok, "rows": [v & 0xFFFF for v in rm],
            "masks": [v >> 16 for v in rm], "slots": sl, "w": w}
