"""2.0 (B: the head's last unchecked messages; G's start-up line) on the CPU, without a GPU:
  1. duo/vsx.cu read from the source: the single digest's 48-byte trailer (the verdict word, K31_VERIFY1=2's path G:
     seq last, at +40), the descriptor's and the doorbell's length with it, its receivers' polls, the digest of the very
     units the receiver copies out, the meta word mixed in alike on both sides; path G's message by chunks (12-19
     evening): each block's chunk sums stored in the message, no sums across blocks on either side, the host's words
     read by one more block, the tail after the counter and seq last, the receiver's compare where it copies and its
     count once a message, the layout alike on both sides; the status words and the faults' numbers vsplit.py names;
     1.9.1's kernels kept for the other tags; vsplit.py's sizes, tags and handshake magic with the checks on (and
     K31_LS_VSPLIT_CHECK=0's, 1.9.1's)
  2. the kernels' arithmetic: vsx_dig_unit's and vsx_cks_unit's sums by 16-byte units (as written in vsx.cu) equal the
     reference forms (vsplit.ref_digest_words, ref_cks) word by word, mod 2^64; path G's sums by chunk (ref_chunk_digests,
     ref_chunk_cks) are those units' sums at their place in the whole and add up to the single ones; mcheck; the
     reference forms on inputs worked by hand
  3. two stations in two threads over TorchWire (the checks' reference form, path G's by chunk): path G alike on both,
     nothing counted;
     A's half changed on the way (gflip): B counts a payload mismatch, A nothing; A's head checksum off (gcks): B counts
     a head input; A's invalid flag (ginvalid): B counts it; the stations' head inputs differing (what a torn message of
     the last MoE layer makes): both count a head input; failure() reports each once
  4. the verdict word: VSplit.verdict_for (one logits row and more than the rows limit while serving, two stations;
     never 2..64 rows, before serving, with a batch sharder, with the checks off); a one-row step through VSplit.bind's
     sample on stand-ins: the stock compute_logits once, the verdict word around it, quiet when alike, a head input
     mismatch on both when the head's rows differ, a payload mismatch on B when A's word is flipped; the model's own
     compute_logits back after the step
  5. CudaWire's launches on a stand-in module: path G = ring_chunks (its length, the head's rows, the channel's
     descriptors, this station's own head sums by chunk, the control words) + gather_chunks (the own head sums, the
     head's words, the count-once word), without a head none; a trailer that would not fit its slot refused; the
     verdict = ring_chk (16 bytes and the rows) + verdict_check on the same slot, the slots alternating; K31_VERIFY1=2's
     g_post (the single digest) with its trailer pointer at +40; with the checks off, 1.9.1's ring + gather
  6. lockstep._order_check: one line per queue pair naming the direction (the peer's writes into this station), the
     queue pair, libibverbs' answer and the card's (duo_qp_card_order); K31_LS_REQUIRE_ORDER=1 reads libibverbs' only
   python3 -I test_head_checks_cpu.py      ("HEAD CHECKS CPU: ALL PASS")"""
import ctypes
import os
import re
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "duo"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from k31_engine import vsplit  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{' ' + str(detail) if detail and not ok else ''}", flush=True)
    if not ok:
        fails.append(name)


def src(rel):
    with open(os.path.join(HERE, "..", "..", rel)) as f:
        return f.read()


def body(text, name):
    """A kernel's or device function's text, from its name to the line holding only its closing brace."""
    m = re.search(r"^(?:__global__|DEV)[^\n]*\b" + re.escape(name) + r"\(", text, re.M)
    if not m:
        return ""
    end = text.find("\n}\n", m.start())
    return text[m.start():end + 2] if end > 0 else ""


# ---- 1. the sources
cu = src("duo/vsx.cu")
vs = src("engine/k31_engine/vsplit.py")
check("vsx.cu: the checked trailer is 48 bytes, as verify1.cu's", "constexpr uint32_t VSX_TR = 48;" in cu
      and vsplit.TR_BYTES == 48)
ws_cu = dict((k, int(v)) for k, v in re.findall(r"WS_([A-Z_]+) = (\d+)", re.search(r"enum \{ WS_HEAD[^}]*\}", cu).group(0)))
check("vsx.cu's status words are vsplit.py's", ws_cu == {"HEAD": vsplit.WS_HEAD, "PAYLOAD": vsplit.WS_PAYLOAD,
                                                         "PEER": vsplit.WS_PEER, "FIRST_SEQ": vsplit.WS_FIRST_SEQ,
                                                         "FIRST_KIND": vsplit.WS_FIRST_KIND}, ws_cu)
rc = body(cu, "k_vsx_ring_chk")
order = [rc.find(s) for s in ("vsx_st64(tr, c0);", "vsx_st64(tr + 32, meta);", "vsx_st64(tr + 40, seq);",
                              "__threadfence_system();")]
check("ring_chk: cks, digest, meta, then seq at +40, then the system fence before the ring",
      rc != "" and all(x > 0 for x in order) and order == sorted(order), order)
check("ring_chk: the descriptor's and the doorbell's length hold the trailer",
      rc.count("len + VSX_TR") == 2 and "vsx_bell_free(bl, prev, timeout_ns, status);" in rc)
check("ring_chk: the meta word mixed in as the receiver mixes it", "d1 += (unsigned long long)(len / 4u + 1u) * meta;" in rc
      and "d1 += (unsigned long long)(len / 4u + 1u) * meta;" in body(cu, "vsx_check"))
check("ring_chk: this station's own checksum kept before the fault offsets the one sent",
      0 < rc.find("hcks[0] = c0;") < rc.find("if (hit && fault == VSX_FAULT_CKS) c0 += 1ull;"))
check("ring_chk: the flip comes after the digest's words are final (tests only)",
      0 < rc.find("vsx_st64(tr + 24, d1);") < rc.find("if (hit && fault == VSX_FAULT_FLIP)"))
check("the single digest's receivers poll at +40: K31_VERIFY1=2's path G wait, the verdict's check",
      "(land + len + 40)" in body(cu, "k_vsx_wait_tr") and "(land + 16 + 40)" in body(cu, "k_vsx_verdict_check"))
# path G by chunks (12-19 evening, after B192U2's +11.1 us)
rk = body(cu, "k_vsx_ring_chunks")
check("ring_chunks: every block stores its chunks' sums in the message (no sums cross blocks), its head chunks' in "
      "this station's own too; one counter across the blocks",
      rk != "" and "dg[2 * it] = a;" in rk and "dg[2 * it + 1] = b;" in rk and "hcks[2 * (it - npc)] = a;" in rk
      and rk.count("atomicAdd(ctl, 1ull)") == 1 and "atomicAdd(acc" not in rk and "vsx_block_sum2(a, b);" in rk)
check("ring_chunks: one more block reads the host's words while the others digest (the give-up word, the doorbell's "
      "last ring, the proxy's ack); the last block waits for the proxy only if it had not read that ring",
      "if (blockIdx.x == nbd) {" in rk and "vsx_ld_rlx32(ls_status + 9)" in rk and "ctl[2] = prev;" in rk
      and "ctl[3] = vsx_ld_acq(&bl->ack) == prev ? 1ull : 0ull;" in rk
      and "if (*(volatile unsigned long long *)(ctl + 3) == 0ull) vsx_bell_free(bl, prev, timeout_ns, status);" in rk)
tail_order = [rk.find(s) for s in ("vsx_st64(tail, meta);", "vsx_st64(tail + 8, vsx_mcheck(meta, seq));",
                                   "vsx_st64(tail + 24, seq);", "__threadfence_system();", "vsx_st64(&bl->seq, prev + 1);")]
check("ring_chunks: the tail (meta, its tie to seq, seq last) after the blocks' counter, then the system fence, then "
      "the ring; the faults after the digests", all(x > 0 for x in tail_order) and tail_order == sorted(tail_order)
      and rk.find("last = atomicAdd(ctl, 1ull)") < rk.find("if (hit && fault == VSX_FAULT_FLIP)") < tail_order[0], tail_order)
ak = body(cu, "k_vsx_assemble_chunks")
check("assemble_chunks: digests the very units it copies out (one load), compares each chunk's sums where it made "
      "them; no sums cross blocks; a failure counted once a message",
      "const uint4 x = __ldcg(peer + u);" in ak and "vsx_dig_unit(x, u, a, b);" in ak and "peer[u]" not in ak
      and "e0 = __ldcg(dg + 2 * it);" in ak and "if (threadIdx.x == 0 && (e0 != a || e1 != b)) bad = WS_PAYLOAD;" in ak
      and ak.find("e0 = __ldcg(dg + 2 * it);") < ak.find("const uint4 x = __ldcg(peer + u);") and "atomicAdd(acc" not in ak
      and "last" not in ak and "vsx_count_once(status, rflag, seq, bad);" in ak
      and "if (atomicExch(rflag, seq) == seq) return;" in body(cu, "vsx_count_once"))
check("assemble_chunks: the head chunks against this station's own, the tail's len, tag, tie to seq and invalid flag",
      "__ldcg(dg + 2 * it) != hcks[2 * j]" in ak and "mc != vsx_mcheck(meta, seq)" in ak
      and "(meta & 0xffffffffffffull) != ((unsigned long long)len | (unsigned long long)tag << 32)" in ak
      and "bad = WS_PEER;" in ak)
check("the chunked message's layout alike on both sides: VSX_CH and the trailer's size as vsplit.py's; the receiver "
      "polls the message's last word",
      "constexpr uint32_t VSX_CH = 1024;" in cu and vsplit.VSX_CH == 1024
      and "return 16ull * (vsx_nch(len / 16) + vsx_nch(hunits)) + 32ull;" in cu
      and "land + len + vsx_trc_bytes(len, hunits) - 8" in cu
      and vsplit.trc_bytes(81920, 4480) == 16 * (5 + 5) + 32 and vsplit.trc_bytes(16, 0) == 48
      and vsplit.trc_bytes(64 * 81920 * 2, 64 * 896) == 16 * (640 + 56) + 32)
asm = body(cu, "k_vsx_assemble_chk")
check("gather_chk digests the very units it copies out (one load, used twice)",
      "const uint4 x = __ldcg(peer + i);" in asm and "= x;" in asm and "vsx_dig_unit(x, i, v[0], v[1]);" in asm
      and "peer[i]" not in asm)
vc = body(cu, "vsx_check")
check("the checks: payload or meta first, then the head input against this station's own, then the invalid flag",
      0 < vc.find("kind = WS_PAYLOAD;") < vc.find("kind = WS_HEAD;") < vc.find("kind = WS_PEER;")
      and "cks != nullptr && c0 != 0ull" in vc)
faults = dict((k, int(v)) for k, v in re.findall(r"VSX_FAULT_([A-Z]+) = (\d+)", cu))
check("the faults' numbers are vsplit.py's (flip 1, cks 2, invalid 3)", faults == {"FLIP": 1, "CKS": 2, "INVALID": 3}
      and vsplit._fault("gflip,wcks@7") == {vsplit.TAG_G: (1, -1), vsplit.TAG_W: (2, 7)}, faults)
check("vsx.cu: 1.9.1's kernels kept for the other tags (ring, gather, the drafter's, path S)",
      "k_vsx_ring<<<" in cu and "k_vsx_wait<<<" in cu and "k_vsx_assemble<<<" in cu and "k_vsx_pack<<<" in cu)
check("vsx.cu: the new launchers bound and preloaded",
      all(f'm.def("{n}", &vsx_{n});' in cu for n in ("ring_chk", "gather_chk", "verdict_check", "ring_chunks",
                                                      "gather_chunks"))
      and all(f"cudaFuncGetAttributes(&a, {k})" in cu for k in ("k_vsx_ring_chk", "k_vsx_wait_tr", "k_vsx_assemble_chk",
                                                                   "k_vsx_verdict_check", "k_vsx_ring_chunks",
                                                                   "k_vsx_assemble_chunks")))
off, cap, region = vsplit.CudaWire.layout(64, 81920)
check("vsplit.py: path G's slot holds the trailer by chunks (heads up to HEAD_K_MAX wide); the verdict word's tag and "
      "slots (two, alternating)",
      cap[vsplit.TAG_G] == 64 * 81920 * 2 + vsplit.trc_bytes(64 * 81920 * 2, 64 * vsplit.HEAD_K_MAX // 8)
      and vsplit.TAG_W in vsplit.TAGS and vsplit.TAG_W == 253
      and cap[vsplit.TAG_W] == 16 + 48 and off[vsplit.TAG_W][1] > off[vsplit.TAG_W][0], cap)
check("vsplit.py: the tags under 256 and distinct", len(set(vsplit.TAGS)) == len(vsplit.TAGS)
      and max(vsplit.TAGS) < 256)
check("the handshake's magic: 2.0's with path G by chunks (VST3 / VSP4), 1.9.1's with K31_LS_VSPLIT_CHECK=0, never "
      "N-way's",
      "(0x56535433 if os.environ.get(\"K31_VERIFY1\", \"0\") == \"3\" else 0x56535034) if CHECK else" in vs
      and "(0x56535431 if os.environ.get(\"K31_VERIFY1\", \"0\") == \"3\" else 0x56535031)" in vs
      and vsplit.MAGIC in (0x56535433, 0x56535034) and vsplit.MAGIC != vsplit.MAGIC_N)

# ---- 2. the arithmetic
rng = np.random.default_rng(5)


def dig_units(w):
    """vsx_dig_unit summed over 16-byte units, as vsx.cu computes it (Python ints mod 2^64)."""
    d0 = d1 = 0
    for u in range(len(w) // 4):
        w0, w1, w2, w3 = (int(x) for x in w[4 * u:4 * u + 4])
        s = w0 + w1 + w2 + w3
        d0 += s
        d1 += (4 * u + 1) * s + w1 + 2 * w2 + 3 * w3
    return d0 % 2**64, d1 % 2**64


def cks_units(h16):
    """vsx_cks_unit summed over 16-byte units of BF16 words (Python ints mod 2^64)."""
    a = b = 0
    for u in range(len(h16) // 8):
        s = t = 0
        for q in range(4):
            lo, hi = int(h16[8 * u + 2 * q]), int(h16[8 * u + 2 * q + 1])
            s += lo + hi
            t += 2 * q * lo + (2 * q + 1) * hi
        a += s
        b += (8 * u + 1) * s + t
    return a % 2**64, b % 2**64


def cks_units_at(h16, u0, u1):
    """vsx_cks_unit's sums over units u0 .. u1 - 1 of BF16 words h16, at their place in the whole."""
    a = b = 0
    for u in range(u0, u1):
        s = t = 0
        for q in range(4):
            lo, hi = int(h16[8 * u + 2 * q]), int(h16[8 * u + 2 * q + 1])
            s += lo + hi
            t += 2 * q * lo + (2 * q + 1) * hi
        a += s
        b += (8 * u + 1) * s + t
    return a % 2**64, b % 2**64


ok = True
for n in (4, 8, 64, 1024):
    w = rng.integers(0, 2**32, size=n, dtype=np.uint64).astype(np.uint32)
    ok &= vsplit.ref_digest_words(w, 0) == dig_units(w)
    h = torch.from_numpy(rng.integers(-2**15, 2**15, size=2 * n, dtype=np.int64).astype(np.int16)).view(torch.bfloat16)
    ok &= vsplit.ref_cks(h) == cks_units(h.view(torch.int16).numpy().view(np.uint16))
check("vsx_dig_unit and vsx_cks_unit by 16-byte units = the reference digest and checksum word by word (mod 2^64)", ok)
m = 2**63 + 12345
check("ref_digest_words by hand: [1, 2, 3, 4] -> (10, 30) + (meta, 5 meta), mod 2^64",
      vsplit.ref_digest_words(np.array([1, 2, 3, 4], dtype=np.uint32), m) == ((10 + m) % 2**64, (30 + 5 * m) % 2**64)
      and vsplit.ref_digest_words(np.array([0xFFFFFFFF] * 3, dtype=np.uint32), 0) == (3 * 0xFFFFFFFF, 6 * 0xFFFFFFFF))
check("ref_cks by hand: BF16 words [1, 2, 3, 4] -> (10, 30); the meta word's layout",
      vsplit.ref_cks(torch.tensor([1, 2, 3, 4], dtype=torch.int16).view(torch.bfloat16)) == (10, 30)
      and vsplit.ref_meta(16, 253, 1) == 16 | 253 << 32 | 1 << 48)
# path G by chunks: each chunk's sums are vsx_dig_unit's / vsx_cks_unit's over its units at their place in the whole,
# and the chunks' sums add up to the single sums
ok = True
for n_units in (1, 1023, 1024, 1025, 5 * 1024 + 7):
    w = rng.integers(0, 2**32, size=4 * n_units, dtype=np.uint64).astype(np.uint32)
    ch = vsplit.ref_chunk_digests(w)
    ok &= len(ch) == vsplit.nch(n_units)
    ok &= (sum(c[0] for c in ch) % 2**64, sum(c[1] for c in ch) % 2**64) == vsplit.ref_digest_words(w, 0)
    for c in (0, len(ch) - 1):
        a = b = 0
        for u in range(c * 1024, min(n_units, (c + 1) * 1024)):
            w0, w1, w2, w3 = (int(x) for x in w[4 * u:4 * u + 4])
            s = w0 + w1 + w2 + w3
            a += s
            b += (4 * u + 1) * s + w1 + 2 * w2 + 3 * w3
        ok &= ch[c] == (a % 2**64, b % 2**64)
    h = torch.from_numpy(rng.integers(-2**15, 2**15, size=8 * n_units, dtype=np.int64).astype(np.int16)).view(torch.bfloat16)
    hc = vsplit.ref_chunk_cks(h)
    ok &= len(hc) == vsplit.nch(n_units)
    ok &= (sum(c[0] for c in hc) % 2**64, sum(c[1] for c in hc) % 2**64) == vsplit.ref_cks(h)
    hw = h.view(torch.int16).numpy().view(np.uint16)
    ok &= hc[-1] == cks_units_at(hw, (len(hc) - 1) * 1024, n_units)
check("path G by chunks: each chunk's sums = vsx_dig_unit's / vsx_cks_unit's over its units at their place in the "
      "whole (first and last chunk, 1 to 5,127 units); the chunks' sums add up to the single digest and checksum", ok)
check("mcheck by hand: (meta xor 0x9E3779B97F4A7C15) x (seq | 1) + seq mod 2^64; a stale meta under a fresh seq differs",
      vsplit.ref_mcheck(0, 0) == 0x9E3779B97F4A7C15 and vsplit.ref_mcheck(5, 2) == ((5 ^ 0x9E3779B97F4A7C15) * 3 + 2) % 2**64
      and vsplit.ref_mcheck(vsplit.ref_meta(81920, 240), 7 * 256 + 240)
      != vsplit.ref_mcheck(vsplit.ref_meta(65536, 240), 7 * 256 + 240))


# ---- 3. path G over TorchWire, two stations in two threads
# (path S's hooks on vLLM's rejection sampler are not used here: VSplit's install() is skipped, as without a GPU vLLM's
# Triton kernels are placeholders; test_vsplit_cpu.py installs them under Triton's interpreter)
if not vsplit._INSTALLED:
    vsplit._INSTALLED.append((None, None, None))


class _LS:
    def __init__(self, me):
        self.me, self.serving, self.seq = me, True, None


V, K = 16384, 64
g = torch.Generator().manual_seed(11)
W = torch.randn(V, K, generator=g).to(torch.bfloat16)


def g_step(hA, hB, faultA=None):
    """One path G step on both stations: (logits A, logits B, wire A, wire B)."""
    wa, wb = vsplit.TorchWire.pair()
    if faultA:
        wa.fault = dict(faultA)
    va = vsplit.VSplit(_LS(0), weight=W, wire=wa, me=0)
    vb = vsplit.VSplit(_LS(1), weight=W, wire=wb, me=1)
    out, err = {}, {}

    def run(k, v, h):
        try:
            out[k] = v.logits_G(h)
        except Exception as ex:                            # noqa: BLE001
            err[k] = f"{type(ex).__name__}: {ex}"
    ts = [threading.Thread(target=run, args=(k, v, h)) for k, v, h in (("a", va, hA), ("b", vb, hB))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    if err or len(out) != 2:
        raise RuntimeError(f"a station failed: {err}")
    return out["a"], out["b"], wa, wb


h = torch.randn(5, K, generator=g).to(torch.bfloat16)
want = torch.cat([torch.mm(h, W[:V // 2].t()), torch.mm(h, W[V // 2:].t())], dim=1)
la, lb, wa, wb = g_step(h, h)
check("path G checked: both stations alike and as the halves' products, nothing counted, failure() quiet",
      torch.equal(la.view(torch.int16), lb.view(torch.int16)) and torch.equal(la.view(torch.int16), want.view(torch.int16))
      and sum(wa.status) == 0 and sum(wb.status) == 0 and wa.failure() is None and wb.failure() is None)
for name, fault, where, kind in (("A's half changed on the way (gflip)", {vsplit.TAG_G: (1, -1)}, "b", vsplit.WS_PAYLOAD),
                                 ("A's head checksum off by one (gcks)", {vsplit.TAG_G: (2, -1)}, "b", vsplit.WS_HEAD),
                                 ("A's invalid flag (ginvalid)", {vsplit.TAG_G: (3, -1)}, "b", vsplit.WS_PEER)):
    la, lb, wa, wb = g_step(h, h, fault)
    other = wa if where == "b" else wb
    mine = wb if where == "b" else wa
    rep = mine.failure()
    check(f"path G, {name}: the receiver counts kind {kind} once, the sender nothing; failure() reports it once",
          mine.status[kind] == 1 and sum(mine.status[k] for k in (7, 8, 9)) == 1 and sum(other.status) == 0
          and rep is not None and mine.failure() is None and other.failure() is None
          and mine.status[vsplit.WS_FIRST_KIND] == kind, (mine.status, other.status, rep))
h2 = h.clone()
h2.view(torch.int16)[2, 7] ^= 1                            # (one bit of one word of B's head input)
la, lb, wa, wb = g_step(h, h2)
check("path G, the stations' head inputs differ (a torn last-layer message's effect): both count a head input mismatch",
      wa.status[vsplit.WS_HEAD] == 1 and wb.status[vsplit.WS_HEAD] == 1 and wa.status[vsplit.WS_PAYLOAD] == 0
      and wb.status[vsplit.WS_PAYLOAD] == 0 and "head inputs differed 1" in (wa.failure() or ""), (wa.status, wb.status))
check("the line names the head's checks", "the head's checks (sampling messages, path G, verdict words)" in wb.line())


# ---- 4. the verdict word
class _IB:
    def __init__(self, T):
        self.logits_indices = torch.zeros(T)


class _Model:
    def __init__(self):
        self.calls = 0

    def compute_logits(self, hh):
        self.calls += 1
        return torch.mm(hh, W.t())


class _Runner:
    def __init__(self, hh):
        self.model, self.hh, self.batch_sharder = _Model(), hh, None

    def sample(self, hidden_states, input_batch, grammar_output):
        return self.model.compute_logits(self.hh)


wa, _ = vsplit.TorchWire.pair()
vx = vsplit.VSplit(_LS(0), weight=W, wire=wa, me=0, rows=64)
r = _Runner(h[:1])
vf = {T: vx.verdict_for(r, _IB(T)) for T in (0, 1, 2, 5, 64, 65, 200)}
vx.ls.serving = False
vf["not serving"] = vx.verdict_for(r, _IB(1))
vx.ls.serving = True
r.batch_sharder = object()
vf["sharder"] = vx.verdict_for(r, _IB(1))
r.batch_sharder = None
vsplit.CHECK = False
vf["checks off"] = vx.verdict_for(r, _IB(1))
vsplit.CHECK = True
check("verdict_for: one logits row and more than the rows limit while serving; never 2..64 rows, before serving, with a "
      "batch sharder, with the checks off", vf == {0: False, 1: True, 2: False, 5: False, 64: False, 65: True, 200: True,
                                                    "not serving": False, "sharder": False, "checks off": False}, vf)


def v_step(hA, hB, faultA=None):
    """A one-row step through each station's VSplit.bind sample: (out A, out B, wires, runners, VSplits)."""
    wa, wb = vsplit.TorchWire.pair()
    if faultA:
        wa.fault = dict(faultA)
    ra, rb = _Runner(hA), _Runner(hB)
    va = vsplit.VSplit(_LS(0), weight=W, wire=wa, me=0)
    vb = vsplit.VSplit(_LS(1), weight=W, wire=wb, me=1)
    va.bind(ra)
    vb.bind(rb)
    out, err = {}, {}

    def run(k, rr):
        try:
            out[k] = rr.sample(None, _IB(1), None)
        except Exception as ex:                            # noqa: BLE001
            err[k] = f"{type(ex).__name__}: {ex}"
    ts = [threading.Thread(target=run, args=(k, rr)) for k, rr in (("a", ra), ("b", rb))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    if err or len(out) != 2:
        raise RuntimeError(f"a station failed: {err}")
    return out["a"], out["b"], (wa, wb), (ra, rb), (va, vb)


h1 = h[:1].clone()
oa, ob, (wa, wb), (ra, rb), (va, vb) = v_step(h1, h1)
check("the verdict word, alike: the stock compute_logits once a station, its logits unchanged, nothing counted, the "
      "model's own compute_logits back", ra.model.calls == 1 and rb.model.calls == 1
      and torch.equal(oa, torch.mm(h1, W.t())) and sum(wa.status) == 0 and sum(wb.status) == 0
      and "compute_logits" not in vars(ra.model) and va.counts.get("verdict") == 1 and va.counts["one"] == 1)
h1b = h1.clone()
h1b.view(torch.int16)[0, 3] ^= 1
oa, ob, (wa, wb), _, _ = v_step(h1, h1b)
check("the verdict word, the stations' head inputs differ (a torn last message of a one-row step): both count a head "
      "input mismatch", wa.status[vsplit.WS_HEAD] == 1 and wb.status[vsplit.WS_HEAD] == 1, (wa.status, wb.status))
oa, ob, (wa, wb), _, _ = v_step(h1, h1, {vsplit.TAG_W: (1, -1)})
check("the verdict word, A's word flipped on the way (wflip): B counts a payload mismatch, A nothing",
      wb.status[vsplit.WS_PAYLOAD] == 1 and sum(wa.status) == 0, (wa.status, wb.status))


# ---- 5. CudaWire's launches on a stand-in module
class _Mod:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def launch(*a):
            self.calls.append((name, a))
            return 0
        return launch


def stand_in_wire():
    w = vsplit.CudaWire.__new__(vsplit.CudaWire)
    buf = np.zeros(64, dtype=np.uint64)
    st = np.zeros(16, dtype=np.int32)
    w.keep = (buf, st)
    lnk = types.SimpleNamespace(host_alloc=lambda n: (buf.ctypes.data, 0x7000),
                                lk=types.SimpleNamespace(duo_proxy_failed=lambda p: 0))
    off_, cap_, region_ = vsplit.CudaWire.layout(8, 8192)
    vsplit._Dev, dev0 = (lambda p, n: torch.zeros(1)), vsplit._Dev
    try:
        vsplit.CudaWire.__init__(w, lnk, _Mod(), 0x100000, 0x900000, 0x40, region_, off_, cap_,
                                 {t: 0x5000 + 64 * i for i, t in enumerate(vsplit.TAGS)}, (st.ctypes.data, 0x6000), 0x8000,
                                 1, "cpu")
    finally:
        vsplit._Dev = dev0
    w.H2 = 8192
    return w, off_


w, offs = stand_in_wire()
T, H2 = 5, 8192
mine = torch.zeros(T, H2, dtype=torch.bfloat16)
outl = torch.zeros(T, 2 * H2, dtype=torch.bfloat16)
head = torch.zeros(T, 7168, dtype=torch.bfloat16)
w.g_exchange(T, mine, outl, 0, H2, head=head)
(n1, a1), (n2, a2) = w.mod.calls[:2]
og = offs[vsplit.TAG_G][0]
kG = vsplit.RING if vsplit.TAG_G in vsplit.RING_TAGS else 0
check("path G: ring_chunks with its length and tag, the channel's descriptors, the head's rows and words, this "
      "station's own head sums by chunk (and their room), the sender's control words, no fault",
      n1 == "ring_chunks" and len(a1) == 19 and a1[:3] == (0x100000 + og, T * H2 * 2, vsplit.TAG_G) and a1[5] == kG
      and a1[7:9] == (0x40 + og, og) and a1[11:13] == (head.data_ptr(), head.numel())
      and a1[13:15] == (w.hcks_c.data_ptr(), vsplit.HCKS_CHUNKS) and a1[16] == w.ctl.data_ptr()
      and a1[17:] == (0, -1), (n1, a1))
check("path G: gather_chunks with this station's own head sums to compare, the head's words (the message's layout, "
      "as the sender's) and the count-once word",
      n2 == "gather_chunks" and len(a2) == 14
      and a2[:7] == (0x100000 + og, 0x900000 + og, outl.data_ptr(), T, H2 * 2, 1, vsplit.TAG_G)
      and a2[11:14] == (w.hcks_c.data_ptr(), head.numel(), w.rflag.data_ptr()), (n2, a2))
w.mod.calls.clear()
w.g_exchange(T, mine, outl, 0, H2)
(n1, a1), (n2, a2) = w.mod.calls[:2]
check("path G without a head: no head rows or sums sent, none compared, the layout without head chunks",
      n1 == "ring_chunks" and a1[11:13] == (0, 0) and n2 == "gather_chunks" and a2[11:13] == (0, 0), (a1, a2))
cap0 = w.cap
w.cap = {**cap0, vsplit.TAG_G: T * H2 * 2 + 100}         # (a slot 92 bytes short of this message's trailer)
w.mod.calls.clear()
try:
    w._ring_chunks(vsplit.TAG_G, og, T * H2 * 2, head)
    over = ""
except RuntimeError as ex:
    over = str(ex)
w.cap = cap0
check("path G: a message whose trailer would not fit its slot refused before launch",
      "slot" in over and not w.mod.calls, over)
w.mod.calls.clear()
for _ in range(3):
    w.w_post(1, head[:1])
    w.w_check(1, head[:1])
ow = offs[vsplit.TAG_W]
kW = vsplit.RING if vsplit.TAG_W in vsplit.RING_TAGS else 0
names = [c[0] for c in w.mod.calls]
slots = [c[1][0] - 0x100000 for c in w.mod.calls[0::2]]
lands = [c[1][0] - 0x900000 for c in w.mod.calls[1::2]]
check("the verdict word: ring_chk of 16 bytes and the rows, then verdict_check on the same slot; the slots alternate",
      names == ["ring_chk", "verdict_check"] * 3 and slots == [ow[0], ow[1], ow[0]] and lands == slots
      and all(c[1][1:4] == (16, 1, vsplit.TAG_W) and c[1][6] == kW for c in w.mod.calls[0::2])
      and all(c[1][1:3] == (1, vsplit.TAG_W) and c[1][5] == w.hcks.data_ptr() for c in w.mod.calls[1::2]),
      (names, slots, lands))
w.mod.calls.clear()
hv = w.g_post(T, 0, H2)
check("K31_VERIFY1=2 (g_post): ring_chk, and the kernel's trailer pointer at the seq (+40)",
      w.mod.calls[0][0] == "ring_chk" and hv["trailer"] == hv["half"][1] + T * H2 * 2 + 40, (w.mod.calls[0][0], hv["trailer"]))
vsplit.CHECK = False
w.mod.calls.clear()
w.g_exchange(T, mine, outl, 0, H2, head=head)
vsplit.CHECK = True
check("K31_LS_VSPLIT_CHECK=0: 1.9.1's ring + gather", [c[0] for c in w.mod.calls] == ["ring", "gather"],
      [c[0] for c in w.mod.calls])

# ---- 6. lockstep._order_check: the direction, every queue pair, the card's answer
from k31_engine import lockstep as LS  # noqa: E402

lines = []
LS._LOG = lambda s: lines.append(s)


def card(q, qpc, cap, buf, n):
    qpc._obj.value, cap._obj.value = 1, 1
    buf.value = b"read on a probe queue pair of this port through DEVX"
    return 1


lnk = types.SimpleNamespace(lk=types.SimpleNamespace(duo_qp_in_order=lambda q: 0, duo_qp_card_order=card))
LS._order_check(lnk, [7], ["B"], "A", "the second cable's queue pair", "mlx5_0")
ln = lines[-1] if lines else ""
check("_order_check: writes from the peer into this station, the queue pair and device, libibverbs' answer and why, "
      "the card's", ln.startswith("K31_LS: RDMA writes from B into A placed in order (the second cable's queue pair, "
                                  "mlx5_0): libibverbs: no guarantee (caps 0; before rdma-core 60")
      and "the card: in order (the queue pair's data_in_order 1, the device's qp_data_in_order 1; read on a probe" in ln
      and "NOT ESTABLISHED by libibverbs" in ln, ln)
LS.REQUIRE_ORDER = True
try:
    LS._order_check(lnk, [7], ["B"], "A")
    refused = ""
except RuntimeError as ex:
    refused = str(ex)
LS.REQUIRE_ORDER = False
check("K31_LS_REQUIRE_ORDER=1 refuses on libibverbs' answer (the card's is information only)",
      "K31_LS_REQUIRE_ORDER=1" in refused and "libibverbs" in refused, refused)
lnk0 = types.SimpleNamespace(lk=types.SimpleNamespace(duo_qp_in_order=lambda q: 1))
LS._order_check(lnk0, [7], ["A"], "B")
check("an older libduolink without the card's answer: said so", "the card: not read (an older libduolink)" in lines[-1]
      and "NOT ESTABLISHED" not in lines[-1], lines[-1])
ls_src = src("engine/k31_engine/lockstep.py")
check("lockstep.py: the second cable's queue pair asked, and vsplit.py the head's (both directions named)",
      re.search(r"_order_check\(lnk, \[self\.q2\], \[_owner\.rank_name\(1 - self\.me\)\], self\.role,", ls_src) is not None
      and re.search(r"_order_check\(lnk, \[q\], \[_owner\.rank_name\(1 - ls\.me\)\], _owner\.rank_name\(ls\.me\), "
                    r"\"the head's queue pair\"", vs) is not None)

print("HEAD CHECKS CPU: " + ("ALL PASS" if not fails else f"FAIL {fails}"), flush=True)
sys.exit(1 if fails else 0)
