"""K31_DRAFT_ATTN on one GPU (docs/draft-lin.md, "The attention"): csrc/draftatt.cu against FP32 arithmetic on the same paged
cache: one and two requests, 1 - 4 queries, short and long contexts, pages of 16 and 64 tokens in random places; the same
bits on repeats and from a CUDA graph; the time.
  python3 tests/test_draftatt.py              (seconds; "DRAFT ATT: ALL PASS")"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from k31_engine import draftatt as A  # noqa: E402

dev = torch.device("cuda:0")
g = torch.Generator(device=dev).manual_seed(2)
fails = []
HQ, HK, HD, W = A.HQ, A.HK, A.HD, 2047


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


class Case:
    def __init__(self, lens, n, bs, sharp=2.0):
        R, self.n = len(lens), n
        need = [(x + bs - 1) // bs for x in lens]
        pages = sum(need) + 9
        self.kv = (torch.randn((pages, HK, bs, 2 * HD), device=dev, generator=g)).to(torch.bfloat16)
        perm = torch.randperm(pages - 1, device=dev, generator=g).int() + 1
        self.table = torch.zeros((R, max(need) + 3), dtype=torch.int32, device=dev)
        at = 0
        for r, k in enumerate(need):
            self.table[r, :k] = perm[at:at + k]
            at += k
            gone = max(0, lens[r] - n - W) // bs                      # (pages out of the window: the null page)
            self.table[r, :gone] = 0
        self.kv[0] = float("nan")
        self.lens = torch.tensor(lens, dtype=torch.int32, device=dev)
        self.qsl = torch.arange(R + 1, dtype=torch.int32, device=dev) * n
        self.q = (torch.randn((R * n, HQ, HD), device=dev, generator=g) * sharp).to(torch.bfloat16)
        self.out = torch.full((R * n, HQ * HD), 7.0, dtype=torch.bfloat16, device=dev)

    def ours(self):
        A.attention(self.q, self.kv, self.out, self.qsl, self.lens, self.table, W, self.n, HD ** -0.5)
        return self.out

    def ref(self):
        out, bs = torch.zeros(self.out.shape, device=dev), self.kv.shape[2]
        for r, L in enumerate(self.lens.tolist()):
            lo = max(0, L - self.n - W)
            j = torch.arange(lo, L, device=dev)
            rows = self.kv[self.table[r, (j // bs).long()].long(), :, j % bs].float()       # [keys, HK, 2 HD]
            K, V = rows[..., :HD], rows[..., HD:]
            for i in range(self.n):
                at = L - self.n + i
                q = self.q[r * self.n + i].float().view(HK, HQ // HK, HD)
                s = torch.einsum("hgd,khd->hgk", q, K) * HD ** -0.5
                s = s.masked_fill((j > at) | (j < at - W), float("-inf"))
                out[r * self.n + i] = torch.einsum("hgk,khd->hgd", s.softmax(-1), V).reshape(-1)
        return out


worst = 0.0
for bs in (16, 64):
    for lens in ((5,), (40,), (300,), (2050,), (2051,), (2060,), (5003,), (130, 4096), (2049, 7)):
        for n in (4, 1, 3):
            for sharp in (0.5, 4.0):
                c = Case(lens, n, bs, sharp)
                y, want = c.ours().float(), c.ref()
                e = float((y - want).norm() / want.norm())
                worst = max(worst, e if e == e else 9.0)
check("against FP32 arithmetic", worst < 5e-3, f"largest relative difference {worst:.2e}")
c = Case((3000, 900), 4, 16)
one = c.ours().clone()
ok = True
for _ in range(30):
    c.out.fill_(1.0)
    ok &= torch.equal(one, c.ours())
check("the same bits on a repeat", ok)
res = []
for lens in ((300,), (2051,), (5000,), (5000, 5000)):
    c = Case(lens, 4, 16)
    c.ours()
    want = c.out.clone()
    G = torch.cuda.CUDAGraph()
    with torch.cuda.graph(G):
        for _ in range(5):
            c.ours()
    c.out.fill_(0.0)
    G.replay()
    torch.cuda.synchronize()
    same = torch.equal(want, c.out)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(50):
        G.replay()
    e0.record()
    for _ in range(200):
        G.replay()
    e1.record()
    torch.cuda.synchronize()
    res.append((lens, e0.elapsed_time(e1) * 1e3 / 1000, same))
print("4 queries a request, in a graph: " + ", ".join(f"{'+'.join(map(str, a))} tokens {t:.1f} us" for a, t, _ in res), flush=True)
check("from graphs: the same bits", all(x[2] for x in res))
check("gate: a full window under 10 us", res[1][1] < 10.0)
print("DRAFT ATT: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
