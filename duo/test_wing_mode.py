"""The wing (K31_DUO_WING) between the engine's requester (k31_engine/duo.py) and B's engine mode with a map
(duo/bsvc.py --engine --wing W --wing-layers 1,2,3) on one station: both processes on the same GB300 (they time-slice
it: the times mean nothing). For layers 1-3, calls of 5 rows whose picks mix B's experts and others, with the row
caps K31_RES_ROWS (16,16,12,8,8 here):
  - the shared rows B returns equal the local chain's (bsvc.Shared), bit for bit;
  - request 2's kernel chose B's picks as duo.select_ref does (map, row caps);
  - the fold waits exactly: msum += B's peer rows as they landed, no miss;
  - the fold on a slot whose rows never come (a stale trailer): at the liveness limit msum += the B picks' mean
    substitute (w x mean[e], fp32; up to summation order), and the miss is counted;
  - B's peer rows are finite and not all zero.
In the engine's order: the requests on a side stream, the fold and the shared rows' wait on the main stream after
its event (the join). With /out mounted, the stamps and the clock pings go to /out/a-dump.json.
   python3 -I test_wing_mode.py   (K31_DUO_PEER, K31_DUO_PMAP, K31_DUO_CORE; mounts as svc.sh's)   ("WING MODE: ALL PASS")"""
import json
import os
import sys
import time

os.environ["K31_DUO_WING"] = "1"
os.environ.setdefault("K31_RES_ROWS", "16,16,12,8,8")
sys.path.insert(0, "/src")
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import torch  # noqa: E402

dev = torch.device("cuda")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)


from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config  # noqa: E402

_CTX = set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE,
                                                                               custom_ops=["all"])))
_CTX.__enter__()
import bsvc  # noqa: E402
from k31_engine import duo, w8a16  # noqa: E402
from vllm.model_executor.layers.activation import SituAndMul  # noqa: E402

cfg = json.load(open("/model/config.json"))
tc = cfg.get("text_config", cfg)
act = SituAndMul(beta=float(tc["activation_situ_beta"]), linear_beta=float(tc["activation_situ_linear_beta"]))
LAYERS = [1, 2, 3]
ref = {k: bsvc.Shared("/model", k, act, w8a16) for k in LAYERS}
wing = json.load(open(os.environ["K31_DUO_PMAP"]))
duo.setup(dev)
D = duo.get()
P0 = D.ping(32)                                      # the first burst of armed clock pings (the dump ends with one)


class Moe:
    def __init__(self, idx):
        self.experts = type("E", (), {})()
        self.experts._k31 = type("S", (), {"idx": idx})()


g = torch.Generator(device=dev).manual_seed(9)
main = torch.cuda.current_stream()
side = torch.cuda.Stream()
T = 5
mean = (torch.randn((896, 3584), generator=g, device=dev) * 0.01).to(torch.bfloat16)
n = bad_sh = bad_fold = bad_mean = bad_sel = nonfinite = zero = forced = held = held_sent = 0
for miss in (False, True):
    for p in range(3):
        for k in LAYERS:
            bl = [int(e) for e in wing["layers"][str(k)]["b"]]
            al = [int(e) for e in wing["layers"][str(k)]["a"]]
            # this station's live maps: three of B's experts resident here now, two in the band (the residency moved
            # them): request 2 must leave those to A
            rm = torch.full((896,), -1, dtype=torch.int32, device=dev)
            bm = torch.full((896,), -1, dtype=torch.int32, device=dev)
            rm[torch.tensor(bl[:3], device=dev)] = 1
            bm[torch.tensor(bl[3:5], device=dev)] = 1
            ids = torch.full((T, 16), -1, dtype=torch.int32, device=dev)
            for t in range(T):                   # 6 of B's experts, 6 of A's, 4 cut per row
                pick = [bl[(t * 6 + j + p) % len(bl)] for j in range(6)] + [al[(t * 6 + j) % len(al)] for j in range(6)]
                ids[t, :12] = torch.tensor(pick, dtype=torch.int32, device=dev)
            w = torch.where(ids >= 0, torch.rand((T, 16), generator=g, device=dev), torch.zeros((T, 16), device=dev))
            h = torch.randn((T, 7168), dtype=torch.bfloat16, device=dev, generator=g)
            x = torch.randn((T, 3584), dtype=torch.bfloat16, device=dev, generator=g)
            side.wait_stream(main)
            with torch.cuda.stream(side):            # the fork: request 1, request 2 (B's picks), the rows' view
                c0 = D.begin(Moe(k), h, True)
                D.peer(c0, x, w, ids, None, rm, bm)
                sh = D.answer(c0)
                ev = torch.cuda.Event()
                ev.record(side)
            main.wait_event(ev)
            c = D.take(k, T)
            torch.cuda.synchronize()
            ref_sel = duo.select_ref(D.pmap[k], ids, w, duo.ROWCAPS, rm, bm)
            bad_sel += int(not torch.equal(D.picks(c), ref_sel))
            held += int(((ids[:, :, None] == torch.tensor(bl[:5], device=dev)[None, None]).any(-1)).sum())
            held_sent += int(((D.picks(c)[:, :, None] == torch.tensor(bl[:5], device=dev)[None, None]).any(-1)).sum())
            msum = torch.zeros((T, 3584), dtype=torch.float32, device=dev)
            if miss:                                 # a slot whose trailer never shows this seq: the liveness limit
                k2 = (c["k"] + 4) % duo.NSLOT
                D.sel[k2].copy_(D.sel[c["k"]])
                c = dict(c, k=k2)
                forced += 1
            D.fold(c, msum, mean, w)
            D.stamp_join(c0)                         # the join: main waits for the shared rows where it reads them
            D.wait_shared(c0)
            sh = sh.clone()
            torch.cuda.synchronize()
            n += 1
            bad_sh += int(not torch.equal(sh, ref[k](h)))
            land = duo._view(D.arena + duo.LAND + c["k"] * duo.SLOT, T)        # the peer rows are the first T x 3584
            y = land.view(-1)[:T * 3584].view(T, 3584).float()
            if not miss:
                bad_fold += int(not torch.equal(msum, y))
                nonfinite += int(not torch.isfinite(y).all())
                zero += int(bool((y == 0).all()))
            else:
                sel = D.picks(c)
                ok_ = sel >= 0
                exp_ = (torch.where(ok_, w, torch.zeros_like(w))[:, :, None] *
                        mean[sel.clamp_min(0).long()].float()).sum(1)
                bad_mean += int(not torch.allclose(msum, exp_, rtol=1e-5, atol=1e-6))
st = [int(v) for v in D.status.cpu()]
check(f"{n} wing calls over layers {LAYERS}: B's shared rows equal the local chain's ({bad_sh} unequal)", bad_sh == 0)
check(f"request 2's kernel chose B's picks as select_ref does (row caps {duo.ROWCAPS}, live maps; {bad_sel} unequal)",
      bad_sel == 0)
check(f"picks of B's experts this station holds now stay here ({held} such picks, {held_sent} sent to B)",
      held > 0 and held_sent == 0)
check(f"exact wait: msum is B's peer rows as they landed ({bad_fold} unequal; non-finite {nonfinite}, all-zero {zero})",
      bad_fold == 0 and nonfinite == 0 and zero == 0)
check(f"rows that never come: at the liveness limit msum is the B picks' mean substitute ({bad_mean} unequal); "
      f"misses counted ({st[1]} of {st[2]} folds, {forced} forced)", bad_mean == 0 and st[1] == forced and st[2] == n)
check(f"no timeouts ({st[0]}); requests {int(D.seq.item())} ({len(P0)} pings), shared answers seen {st[3]}",
      st[0] == 0 and st[3] == n + len(P0) and not D.unwaited)
check(f"armed clock pings answered ({len(P0)} of 32 in the first burst)", len(P0) == 32)
if os.path.isdir("/out"):
    D.dump("/out/a-dump.json", P0, P0[0] if P0 else None)
    print(f"stamps and {len(json.load(open('/out/a-dump.json'))['pings'])} clock pings in /out/a-dump.json", flush=True)
time.sleep(0.5)
print("WING MODE: " + ("ALL PASS" if ok else "FAILED"), flush=True)
sys.exit(0 if ok else 1)
