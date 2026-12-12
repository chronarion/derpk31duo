"""Does a kernel of a captured graph that waits for two predecessors hold up kernels of other branches which were
captured after it and could start? (A graph's kernels all go through one of the GPU's queues: their trace records say
"channel 0".) graph_edges.cu's kernels, one block each, so nothing competes for processors.
   R (1 us) forks:  main  A (30 us) ..... C (1 us; waits for A and B)
                    s1    B (30 us)
                    s2    D1 -> D2 -> D3 (1 us each)
D captured after C ("late") or before it ("early"); C's second edge on ("join") or off ("line"); the D's as one line, or D2
joining another kernel of its branch. Times after R's end; medians of 60 replays.
   python3 -I graph_order.py LIB"""
import ctypes
import sys

import torch

lib = ctypes.CDLL(sys.argv[1])
V, U, I = ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_int
lib.spin.argtypes = [V, V, U, I, I, I, I, I, I]
dev = torch.device("cuda")
t = torch.zeros((12, 3), dtype=torch.int64, device=dev)
S = [torch.cuda.Stream() for _ in range(4)]


def spin(row, us, pdl=0):
    rc = lib.spin(torch.cuda.current_stream().cuda_stream, t[row].data_ptr(), int(us * 1000), 0, 1, 64, 0, pdl, 0)
    assert rc == 0, rc


def run(name, build, rows):
    main = torch.cuda.Stream()
    with torch.cuda.stream(main):
        build(main)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=main):
        build(main)
    res = []
    for _ in range(60):
        t[:, 0] = 1 << 62
        t[:, 1:] = 0
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        res.append(t.tolist())
    med = lambda v: sorted(v)[len(v) // 2]               # noqa: E731
    out = [f"{lab} {med([(r[k][0] - r[0][2]) / 1e3 for r in res]):.1f}" for lab, k in rows]
    print(f"ORDER {name}: starts after R's end, us: " + ", ".join(out), flush=True)


def event(s):
    e = torch.cuda.Event()
    e.record(s)
    return e


def case(late, join, joins=1, dpdl=0, dchain=3):
    def build(main):
        s1, s2 = S[0], S[1]
        spin(0, 1)                                           # R
        s1.wait_stream(main)
        s2.wait_stream(main)
        evs = []
        spin(1, 30)                                          # A
        with torch.cuda.stream(s1):
            spin(2, 30)                                      # B
            evs.append(event(s1))

        def ds():
            with torch.cuda.stream(s2):
                for k in range(dchain):
                    spin(4 + k, 1, dpdl)                     # D1 ..
        if not late:
            ds()
        for k in range(joins):
            if join:
                main.wait_event(evs[0])
            spin(3 if k == 0 else 8, 1)                      # C
        if late:
            ds()
        main.wait_stream(s2)
        main.wait_stream(s1)
    return build


R = [("A", 1), ("B", 2), ("C", 3), ("D1", 4), ("D2", 5), ("D3", 6)]
run("C waits for A alone, D captured before C", case(False, False), R)
run("C waits for A alone, D captured after C", case(True, False), R)
run("C joins A and B, D captured before C", case(False, True), R)
run("C joins A and B, D captured after C", case(True, True), R)
run("C joins A and B, D (programmatic) captured after C", case(True, True, dpdl=1), R)


def joins(late):
    """D2 joins D1 and E (both short) while C waits for A and B."""
    def build(main):
        s1, s2, s3 = S[0], S[1], S[2]
        spin(0, 1)
        for s in (s1, s2, s3):
            s.wait_stream(main)
        spin(1, 30)
        with torch.cuda.stream(s1):
            spin(2, 30)
            e1 = event(s1)

        def ds():
            with torch.cuda.stream(s3):
                spin(7, 1)
                e3 = event(s3)
            with torch.cuda.stream(s2):
                spin(4, 1)
                s2.wait_event(e3)
                spin(5, 1)
                spin(6, 1)
        if not late:
            ds()
        main.wait_event(e1)
        spin(3, 1)
        if late:
            ds()
        for s in (s1, s2, s3):
            main.wait_stream(s)
    return build


R2 = R + [("E", 7)]
run("the same, D2 joins D1 and E, captured before C", joins(False), R2)
run("the same, D2 joins D1 and E, captured after C", joins(True), R2)


def lines(n):
    """n branches of 12 kernels of 2 us off R, captured branch by branch: does the last branch start with the first?"""
    def build(main):
        spin(0, 1)
        for s in S[:n]:
            s.wait_stream(main)
        for k, s in enumerate(S[:n]):
            with torch.cuda.stream(s):
                spin(4 + k, 2)
                for _ in range(11):
                    spin(9, 2)
        for s in S[:n]:
            main.wait_stream(s)
    return build


run("4 branches of 12 kernels, captured one after another", lines(4), [("first of branch 1", 4), ("2", 5), ("3", 6), ("4", 7)])
print("ORDER done", flush=True)
