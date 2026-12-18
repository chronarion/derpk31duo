"""K31_BAND_AHEAD_MODE (round 24 item 4(a)), CPU only: band_ahead.h's reference (the lists and the follower table that
rtxband_svc.cu's poller computes with its threads) against an independent Python model of its comment's rules. The
header is built here with g++ into a small library (a temporary directory).
  1. ah_weights: 1024 x g^k rounded, for g = 0.6, 0.5, 1.0
  2. learning: random call sequences (slots from small pools, so words repeat, fill, get replaced and age past AH_AGE):
     the C table equals the model's after every call, words and counts; a forgotten slot is all zeros
  3. lists, mode 1: random histories (0-8 calls, 0-16 slots each, slots repeated across calls), depth 1-8, g 0.6 / 0.5 /
     0.9, list sizes 1-16: the C list equals the model's, slot for slot; depth 1 with g anything = the newest call in its
     order; no slot twice; never more than the list size
  4. lists, mode 2: the same with a learned table and the last call's slots: C = model; with an empty table mode 2 =
     mode 1; with no history mode 2 = the followers alone by weight
  5. a hand case: two calls of history and a table, the expected list written out
    python3 tests/test_ahead_mode_cpu.py      (in the image)
Prints "AHEAD MODE CPU: ALL PASS" or the failures."""
import ctypes
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEPTH, MAXE, FOL, CAND, AGE = 8, 16, 8, 8 * 16 + 16 * 8, 512
fails = []

SHIM = r"""
#include "band_ahead.h"
using namespace bandah;
extern "C" {
void c_weights(int decay, int* w) { ah_weights(decay, w); }
void c_learn(uint32_t* fol, uint32_t* foln, const int* prev, int n_prev, const int* cur, int n_cur) {
  ah_learn(fol, foln, prev, n_prev, cur, n_cur);
}
void c_forget(uint32_t* fol, uint32_t* foln, int slot) { ah_forget(fol, foln, slot); }
int c_list(int mode, const int* hist, const int* hcnt, int have, int depth, int decay, const uint32_t* fol,
           const uint32_t* foln, const int* now, int n_now, int most, int* out) {
  return ah_list(mode, reinterpret_cast<const int (*)[AH_MAXE]>(hist), hcnt, have, depth, decay, fol, foln, now, n_now,
                 most, out);
}
}
"""


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def build(tmp):
    src = os.path.join(tmp, "shim.cpp")
    open(src, "w").write(SHIM)
    so = os.path.join(tmp, "libahead.so")
    subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", os.path.join(HERE, "..", "band"), "-o", so, src],
                   check=True)
    return ctypes.CDLL(so)


# ---------------------------------------------------------------- the model (written from band_ahead.h's comment)
def m_weights(decay):
    g, x, w = decay / 1024.0, 1024.0, []
    for _ in range(DEPTH):
        w.append(int(x + 0.5))
        x *= g
    return w


def m_learn(table, n, prev, cur):
    """table: {slot: [(count, next)] * FOL as a list of [count, tag] (tag = next + 1, 0 = empty)}, n: {slot: int}."""
    for f in prev:
        words = table.setdefault(f, [[0, 0] for _ in range(FOL)])
        for e in cur:
            tag = (e + 1) & 0xFFFF
            hit = next((j for j in range(FOL) if words[j][1] == tag and (words[j][0] or words[j][1])), None)
            if hit is not None:
                words[hit][0] = min(words[hit][0] + 1, 0xFFFF)
            else:
                lo = min(range(FOL), key=lambda j: (words[j][0], j))
                words[lo] = [words[lo][0] + 1, tag]
        c = n.get(f, 0) + 1
        if c >= AGE:
            for j in range(FOL):
                words[j][0] >>= 1
                if words[j][0] == 0:
                    words[j] = [0, 0]
            c >>= 1
        n[f] = c


def m_list(mode, hist, depth, decay, table, n, now, most):
    """hist: list of calls (newest first), each a list of slots by rank."""
    w = m_weights(decay)
    cand = []                                   # (place i, slot, weight, from history)
    for k, call in enumerate(hist[:depth]):
        for r, s in enumerate(call[:MAXE]):
            cand.append((k * MAXE + r, s, w[k], True))
    if mode == 2:
        for a, f in enumerate(now[:MAXE]):
            words, c = table.get(f), n.get(f, 0)
            if words is None or c == 0:
                continue
            for j, (cnt, tag) in enumerate(words):
                if cnt == 0 and tag == 0:
                    continue
                cand.append((DEPTH * MAXE + a * FOL + j, tag - 1, (cnt * 1024) // c, False))
    first, hs, fs = {}, {}, {}
    for i, s, wt, h in cand:
        if s not in first or i < first[s]:
            first[s] = i
        if h:
            hs[s] = hs.get(s, 0) + wt
        else:
            fs[s] = fs.get(s, 0) + wt
    hmax = max([hs.get(s, 0) for s in first] + [0])
    fmax = max([fs.get(s, 0) for s in first] + [0])
    keys = []
    for s, i in first.items():
        if mode == 2 and fmax > 0:
            sc = (hs.get(s, 0) * 1024 // hmax if hmax > 0 else 0) + fs.get(s, 0) * 1024 // fmax
        else:
            sc = hs.get(s, 0)
        if sc > 0:
            keys.append(((sc << 9) | (511 - i), s))
    keys.sort(reverse=True)
    return [s for _, s in keys[:most]]


# ---------------------------------------------------------------- the C side
class C:
    def __init__(self, lib, n_slots):
        self.lib, self.n = lib, n_slots
        self.fol = (ctypes.c_uint32 * (n_slots * FOL))()
        self.foln = (ctypes.c_uint32 * n_slots)()

    def learn(self, prev, cur):
        p = (ctypes.c_int * max(1, len(prev)))(*prev)
        c = (ctypes.c_int * max(1, len(cur)))(*cur)
        self.lib.c_learn(self.fol, self.foln, p, len(prev), c, len(cur))

    def forget(self, s):
        self.lib.c_forget(self.fol, self.foln, s)

    def as_model(self):
        table, n = {}, {}
        for s in range(self.n):
            words = [[self.fol[s * FOL + j] >> 16, self.fol[s * FOL + j] & 0xFFFF] for j in range(FOL)]
            if any(c or t for c, t in words) or self.foln[s]:
                table[s] = words
                n[s] = self.foln[s]
        return table, n

    def list(self, mode, hist, depth, decay, now, most, use_table=True):
        h = (ctypes.c_int * (DEPTH * MAXE))(*([-1] * (DEPTH * MAXE)))
        cnt = (ctypes.c_int * DEPTH)()
        for k, call in enumerate(hist[:DEPTH]):
            cnt[k] = min(len(call), MAXE)
            for r, s in enumerate(call[:MAXE]):
                h[k * MAXE + r] = s
        nw = (ctypes.c_int * max(1, len(now)))(*now)
        out = (ctypes.c_int * 16)()
        m = self.lib.c_list(mode, h, cnt, len(hist), depth, decay, self.fol if use_table else None,
                            self.foln if use_table else None, nw, len(now), most, out)
        return [out[j] for j in range(m)]


def norm(table, n):
    """The model's table without all-empty, never-learned slots (as C.as_model shows it)."""
    t2, n2 = {}, {}
    for s, words in table.items():
        if any(c or t for c, t in words) or n.get(s, 0):
            t2[s] = [list(x) for x in words]
            n2[s] = n.get(s, 0)
    return t2, n2


def main():
    rnd = random.Random(1234)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        # 1. weights
        ok = True
        for d in (614, 512, 1024, 300):
            w = (ctypes.c_int * DEPTH)()
            lib.c_weights(d, w)
            ok &= list(w) == m_weights(d)
        check("1. ah_weights", ok, f"(0.6: {m_weights(614)})")
        # 2. learning
        n_slots = 400
        cs = C(lib, n_slots)
        mt, mn = {}, {}
        ok, steps, aged, replaced = True, 0, False, 0
        pools = [list(range(L * 40, L * 40 + 40)) for L in range(10)]
        prev = []
        for step in range(2500):
            L = step % 10
            pool = pools[L] if step % 7 else pools[L][:12]           # small pools make words repeat and fill
            cur = rnd.sample(pool, rnd.randint(1, min(16, len(pool))))
            if prev:
                before = sum(1 for s in prev if mt.get(s) and all(c or t for c, t in mt[s]))
                cs.learn(prev, cur)
                m_learn(mt, mn, prev, cur)
                replaced += before
            if rnd.random() < 0.01:                                   # a repack
                s = rnd.choice(cur)
                cs.forget(s)
                mt[s] = [[0, 0] for _ in range(FOL)]
                mn[s] = 0
            prev = cur
            steps += 1
            if step % 50 == 0 or step == 2499:
                ok &= cs.as_model() == norm(mt, mn)
        check("2. learning: the table after every 50 calls, words and counts", ok,
              f"({steps} calls; slots with words {len(norm(mt, mn)[0])})")
        # 2b. ageing: one source slot learned 1,300 times from varying next calls (n passes 512 twice)
        ca = C(lib, 64)
        at, an = {}, {}
        ok, halved = True, 0
        for i in range(1300):
            cur = [rnd.choice((5, 6, 7, 8, 9, 10, 11, 12, 13, 14)) for _ in range(rnd.randint(1, 4))]
            cur = list(dict.fromkeys(cur))
            before = an.get(3, 0)
            ca.learn([3], cur)
            m_learn(at, an, [3], cur)
            halved += an[3] < before
            if i % 25 == 0 or i == 1299:
                ok &= ca.as_model() == norm(at, an)
        check("2b. ageing: halved counts and n equal the model's", ok and halved >= 2, f"({halved} halvings)")
        # 3. mode 1
        ok, n_cases, one_ok, dup_ok = True, 0, True, True
        for case in range(3000):
            depth = rnd.randint(1, 8)
            decay = rnd.choice((614, 512, 922))
            most = rnd.randint(1, 16)
            pool = list(range(rnd.randint(5, 60)))
            hist = [rnd.sample(pool, min(len(pool), rnd.randint(0, 16))) for _ in range(rnd.randint(0, 8))]
            a = cs.list(1, hist, depth, decay, [], most, use_table=False)
            b = m_list(1, hist, depth, decay, {}, {}, [], most)
            ok &= a == b
            dup_ok &= len(set(a)) == len(a) and len(a) <= most
            if depth == 1 and hist:
                one_ok &= a == hist[0][:most]
            n_cases += 1
        check("3. mode 1: C list = the model's", ok, f"({n_cases} histories)")
        check("3. mode 1: no slot twice, at most the list size", dup_ok)
        check("3. mode 1: depth 1 = the newest call in its order", one_ok)
        # 4. mode 2 (with the table learned in 2 and keys from its slots)
        ok, emp_ok, fol_ok = True, True, True
        mt2, mn2 = cs.as_model()
        learned = [s for s in mt2 if mn2.get(s, 0) > 0]
        for case in range(3000):
            depth = rnd.randint(1, 8)
            decay = rnd.choice((614, 512, 922))
            most = rnd.randint(1, 16)
            now = rnd.sample(learned, rnd.randint(0, min(16, len(learned))))
            pool = list(range(0, 400, rnd.choice((1, 3, 7))))
            hist = [rnd.sample(pool, min(len(pool), rnd.randint(0, 16))) for _ in range(rnd.randint(0, 8))]
            a = cs.list(2, hist, depth, decay, now, most)
            b = m_list(2, hist, depth, decay, mt2, mn2, now, most)
            ok &= a == b
            e = cs.list(2, hist, depth, decay, [], most)
            emp_ok &= e == cs.list(1, hist, depth, decay, [], most, use_table=False)
            if case % 3 == 0:
                f = cs.list(2, [], depth, decay, now, most)
                fol_ok &= f == m_list(2, [], depth, decay, mt2, mn2, now, most)
        check("4. mode 2: C list = the model's", ok, f"(3000 cases, {len(learned)} learned slots)")
        check("4. mode 2: no keys -> mode 1", emp_ok)
        check("4. mode 2: no history -> the followers alone", fol_ok)
        # 5. a hand case
        h = C(lib, 64)
        h.learn([1, 2], [10, 11])            # 1 -> 10, 11; 2 -> 10, 11 (counts 1, n = 1)
        h.learn([1], [10, 12])               # 1 -> 10 (2), 11 (1), 12 (1); n(1) = 2
        # history: newest call [11, 20], older [20, 21]; keys: the last call [1, 2]
        got = h.list(2, [[11, 20], [20, 21]], 8, 512, [1, 2], 5)
        # history sums: 11: 1024; 20: 1024 + 512 = 1536; 21: 512 -> x1024/1536: 11 682, 20 1024, 21 341
        # followers: from 1 (n 2): 10 2x1024/2 = 1024, 11 512, 12 512; from 2 (n 1): 10 1024, 11 1024
        #   sums: 10 2048, 11 1536, 12 512 -> x1024/2048: 10 1024, 11 768, 12 256
        # scores: 20 1024, 11 682 + 768 = 1450, 10 1024, 21 341, 12 256; ties (20 and 10 at 1024): the earlier place wins
        #   (20 first at place 1 of the history; 10 at a follower place) -> 11, 20, 10, 21, 12
        check("5. a hand case", got == [11, 20, 10, 21, 12], f"(got {got})")
    print("AHEAD MODE CPU: " + ("ALL PASS" if not fails else "FAILED: " + "; ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
