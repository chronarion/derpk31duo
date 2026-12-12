"""graph_edges.cu's two questions, on one GPU in a minute:
  edges     main: A (5 blocks, 15 us, triggers at its start); side: B (60 blocks, 50 us, triggers at its start), forked
            before A; main waits for B's event, then launches C as a programmatic dependent. If both edges are
            programmatic, C starts a few us after A and B have; if B's is full, behind B's end; if A's, behind A's.
  priority  a kernel that fills every SM, then two behind it on two streams: P (152 whole SMs, launched first) and Q (8
            whole SMs). When does Q start, with and without priority -1?
Each captured in a CUDA graph, 60 replays; medians."""
import ctypes
import statistics
import sys

import torch

lib = ctypes.CDLL(sys.argv[1] if len(sys.argv) > 1 else "/b/graph_edges.so")
V, U, I = ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_int
lib.spin.argtypes = [V, V, U, I, I, I, I, I, I]
dev = torch.device("cuda")
t = torch.zeros((8, 3), dtype=torch.int64, device=dev)


def spin(row, us, trig, blocks, threads=256, smem=1024, pdl=0, prio=0):
    rc = lib.spin(torch.cuda.current_stream().cuda_stream, t[row].data_ptr(), int(us * 1000), trig, blocks, threads, smem,
                  pdl, prio)
    assert rc == 0, rc


def clear():
    t[:, 0] = 1 << 62
    t[:, 1:] = 0
    if HAND[0]:
        t[:, 0] = 0


HAND = [False]


def run(build, name, rows):
    main = torch.cuda.Stream()
    with torch.cuda.stream(main):                         # (the module loads outside the capture)
        build(main)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=main):
        build(main)
    res = []
    for _ in range(60):
        clear()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        res.append(t.tolist())
    out = []
    for label, a, ai, b, bi in rows:
        v = sorted((r[a][ai] - r[b][bi]) / 1e3 for r in res)
        out.append(f"{label} {v[len(v) // 2]:.1f} ({v[3]:.1f} .. {v[-4]:.1f})")
    print(f"EDGES {name}: " + "; ".join(out) + " us", flush=True)


side = torch.cuda.Stream()


def edges(wait, trig_b=1, pdl=1):
    def build(main):
        side.wait_stream(main)
        with torch.cuda.stream(side):
            spin(1, 50, trig_b, 60)
            ev = torch.cuda.Event()
            ev.record(side)
        spin(0, 15, 1, 5)
        if wait:
            main.wait_event(ev)
        spin(2, 5, 0, 20, pdl=pdl)
        main.wait_event(ev)
    return build


R = [("C's start after A's", 2, 0, 0, 0), ("after A's end", 2, 0, 0, 2), ("after B's last start", 2, 0, 1, 1), ("after B's end", 2, 0, 1, 2)]
run(edges(False), "A -> C programmatic, no wait for B", R)
run(edges(True), "A -> C programmatic and a wait for B (triggers at its start)", R)
run(edges(True, trig_b=0), "A -> C programmatic and a wait for B (triggers at its end)", R)
run(edges(True, pdl=0), "full launch, a wait for B", R)


def prio(p_prio, q_prio):
    def build(main):
        spin(0, 30, 0, 152, threads=512, smem=190 * 1024)
        side.wait_stream(main)
        spin(1, 30, 0, 152, threads=512, smem=190 * 1024, prio=p_prio)
        with torch.cuda.stream(side):
            spin(2, 5, 0, 8, threads=512, smem=190 * 1024, prio=q_prio)
        main.wait_stream(side)
    return build


R = [("P's first start after the filler's end", 1, 0, 0, 2), ("P's last start", 1, 1, 0, 2), ("Q's last start", 2, 1, 0, 2)]
run(prio(0, 0), "P and Q, no priority", R)
run(prio(0, -1), "Q at priority -1", R)
run(prio(-1, 0), "P at priority -1", R)


def late(q_prio):
    """P already placed on all SMs but for the 8 blocks past them (160 blocks: 8 wait), Q launched behind."""
    def build(main):
        side.wait_stream(main)
        spin(1, 30, 0, 240, threads=512, smem=190 * 1024)
        with torch.cuda.stream(side):
            spin(3, 8, 0, 1)                              # (8 us: P's blocks are placed by then)
            spin(2, 5, 0, 8, threads=512, smem=190 * 1024, prio=q_prio)
        main.wait_stream(side)
    return build


R = [("P's last start after its first", 1, 1, 1, 0), ("Q's last start after P's first", 2, 1, 1, 0)]
run(late(0), "240 blocks of P, Q behind them", R)
run(late(-1), "240 blocks of P, Q at -1 behind them", R)
high = torch.cuda.Stream(priority=-1)


def prio_stream(s):
    """As prio(0, -1), with Q on a stream of priority -1 and no launch attribute."""
    def build(main):
        spin(0, 30, 0, 152, threads=512, smem=190 * 1024)
        s.wait_stream(main)
        spin(1, 30, 0, 152, threads=512, smem=190 * 1024)
        with torch.cuda.stream(s):
            spin(2, 5, 0, 8, threads=512, smem=190 * 1024)
        main.wait_stream(s)
    return build


R = [("P's first start after the filler's end", 1, 0, 0, 2), ("P's last start", 1, 1, 0, 2), ("Q's last start", 2, 1, 0, 2)]
run(prio_stream(side), "Q on a plain stream", R)
run(prio_stream(high), "Q on a stream of priority -1", R)


def small(q_prio):
    """P's 240 whole-SM blocks (88 wait); Q, one block of 1 KB that would fit beside them, eligible 8 us in (behind the
    same filler, so nothing of its stream is held up)."""
    def build(main):
        spin(0, 30, 0, 152, threads=512, smem=190 * 1024)
        s = high if q_prio else side
        s.wait_stream(main)
        spin(1, 30, 0, 240, threads=512, smem=190 * 1024)
        with torch.cuda.stream(s):
            spin(2, 5, 0, 1)
        main.wait_stream(s)
    return build


R = [("P's last start after the filler's end", 1, 1, 0, 2), ("Q's start", 2, 1, 0, 2)]
run(small(0), "240 whole-SM blocks of P, a small Q behind it", R)
run(small(1), "the same, Q on a stream of priority -1", R)
# the handoff of rows from a kernel to a programmatic dependent
lib.handoff.argtypes = [V, V, V, U, I, V]
frag = torch.full((4480, 4), -(1 << 31), dtype=torch.int32, device=dev)
sink = torch.zeros(1, dtype=torch.int32, device=dev)


def hand(poll):
    def build(main):
        rc = lib.handoff(torch.cuda.current_stream().cuda_stream, frag.data_ptr(), t[0].data_ptr(), 10000, poll, sink.data_ptr())
        assert rc == 0, rc
    return build


R = [("the last store -> every block has its rows", 0, 1, 0, 2)]
HAND[0] = True
run(hand(0), "handoff behind griddepcontrol.wait", R + [("the wait's end (last block)", 0, 0, 0, 2)])
run(hand(1), "handoff by polling", R)
run(hand(0), "handoff behind griddepcontrol.wait", R + [("the wait's end (last block)", 0, 0, 0, 2)])
run(hand(1), "handoff by polling", R)
print("EDGES done", flush=True)
