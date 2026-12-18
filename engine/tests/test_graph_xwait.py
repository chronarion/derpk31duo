"""An event-wait node captured into a CUDA graph (cudaStreamWaitEvent with cudaEventWaitExternal): on every replay, the graph's kernels
behind it wait for the event's latest record, made on another stream outside the graph (docs/between-many.md, "The commit beside the
forward": the forward's graph would wait so for the KDA commit's second part at its first layer that needs it).
  step i: main stream: cur = i;  side stream: a kernel that spins 0 - 60 us at random, then val = i; event E recorded behind it;
          main stream: graph G = [busy kernel, wait on E, out[cur] = val]
  with the wait node: out[i] == i on every step (a few thousand); a control graph without it: some steps read the last step's value.
  Then the same with the side stream's record made after the replay is launched (what the node waits for then: reported, not checked),
  and with the graph replayed twice in a row on one record.
  engine/tests/run_unit.sh xwait test_graph_xwait.py        ("XWAIT: ALL PASS"; under 30 s; needs engine/band/libxwait.so, csrc/xwait.cu)"""
import ctypes
import os
import sys

import torch

so = ctypes.CDLL(os.environ.get("XWAIT_LIB", "/engine/band/libxwait.so"))
for f in ("xw_wait", "xw_late", "xw_read", "xw_busy"):
    getattr(so, f).restype = ctypes.c_int
so.xw_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
so.xw_late.argtypes = [ctypes.c_void_p] * 4
so.xw_read.argtypes = [ctypes.c_void_p] * 4
so.xw_busy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
dev = torch.device("cuda")
fails = []


def check(name, ok, why=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {why}" if why else ""), flush=True)
    if not ok:
        fails.append(name)


def ok(rc, what):
    if rc:
        raise RuntimeError(f"{what}: {rc}")


N = int(os.environ.get("STEPS", "4000"))
gen = torch.Generator(device="cpu").manual_seed(1)
waits = (torch.rand(N + 8, generator=gen) * 60_000).to(torch.int64).to(dev)          # ns
steps = torch.arange(N + 8, dtype=torch.int64, device=dev)
val = torch.full((1,), -1, dtype=torch.int64, device=dev)
cur = torch.zeros(1, dtype=torch.int64, device=dev)
out = torch.full((N + 8,), -1, dtype=torch.int64, device=dev)
busy = torch.zeros(1 << 18, device=dev)
side = torch.cuda.Stream()
ev = torch.cuda.Event()
ev.record(side)
torch.cuda.synchronize()


def capture(wait):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        st = torch.cuda.current_stream().cuda_stream
        ok(so.xw_busy(st, busy.data_ptr(), busy.numel()), "busy")
        if wait:
            ok(so.xw_wait(st, ctypes.c_void_p(ev.cuda_event), 1), "the captured wait")
        ok(so.xw_read(st, val.data_ptr(), cur.data_ptr(), out.data_ptr()), "read")
    return g


def run(g, n, record_after=False):
    """n steps; -> the steps whose graph read another step's value"""
    out.fill_(-1)
    val.fill_(-1)
    torch.cuda.synchronize()
    main = torch.cuda.current_stream()
    for i in range(n):
        cur.fill_(i)                                    # (main stream)
        if not record_after:
            ok(so.xw_late(side.cuda_stream, waits[i:].data_ptr(), steps[i:].data_ptr(), val.data_ptr()), "late")
            ev.record(side)
        g.replay()
        if record_after:
            ok(so.xw_late(side.cuda_stream, waits[i:].data_ptr(), steps[i:].data_ptr(), val.data_ptr()), "late")
            ev.record(side)
        side.wait_stream(main)                          # (the next step's writer after this step's reader)
    torch.cuda.synchronize()
    o = out[:n].cpu()
    return int((o != torch.arange(n)).sum())


g_wait, g_none = capture(True), capture(False)
bad = run(g_wait, N)
check(f"with the captured wait: every replay reads its own step's value ({N} steps)", bad == 0, f"{bad} read another")
bad0 = run(g_none, N)
check("without it (control): some replays read the last step's value", bad0 > 0, f"{bad0} of {N}")
late = run(g_wait, N // 4, record_after=True)
print(f"XWAIT record made after the replay's launch: {late} of {N // 4} replays read another step's value (0: the node waited for the "
      f"record made after it was launched; about all: it took the record before the launch)", flush=True)
# two replays on one record: the second reads the same value
out.fill_(-1)
torch.cuda.synchronize()
cur.fill_(0)
ok(so.xw_late(side.cuda_stream, waits[0:].data_ptr(), steps[5:].data_ptr(), val.data_ptr()), "late")
ev.record(side)
g_wait.replay()
cur.fill_(1)
g_wait.replay()
torch.cuda.synchronize()
check("two replays on one record: both read it", out[:2].tolist() == [5, 5], str(out[:2].tolist()))
# the wait costs: replays with the event long done
t = []
for wait in (True, False):
    g = g_wait if wait else g_none
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(500):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    t.append(e0.elapsed_time(e1) * 1e3 / 500)
print(f"XWAIT a replay with the wait node (its event long done) {t[0]:.2f} us, without {t[1]:.2f} us", flush=True)
# outside a capture the external flag is refused (commitsplit.py waits with 0 there): the codes. Last: the refusal stays the library's
# last error, which its next launch check would report
torch.cuda.synchronize()
r0 = so.xw_wait(torch.cuda.current_stream().cuda_stream, ctypes.c_void_p(ev.cuda_event), 0)
r1 = so.xw_wait(torch.cuda.current_stream().cuda_stream, ctypes.c_void_p(ev.cuda_event), 1)
torch.cuda.synchronize()
print(f"XWAIT eager waits: without the external flag rc {r0}, with it rc {r1}", flush=True)
check("an eager wait without the external flag", r0 == 0, str(r0))
print("XWAIT: " + ("ALL PASS" if not fails else f"FAILED: {', '.join(fails)}"), flush=True)
sys.exit(1 if fails else 0)
