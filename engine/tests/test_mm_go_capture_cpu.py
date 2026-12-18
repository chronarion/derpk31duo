"""test_mm_go.py's stream choreography under CUDA graph capture, on the CPU (window GOU19, 12-17: the reference graph's
capture failed with cudaErrorStreamCaptureIsolation, because every layer waited on the down's stamp stream, which joins
the capture only in the layers that place a down).

The functions down_end and layer are taken from test_mm_go.py's own source and run against a model of a capture:
  - the capturing stream is in the capture; another stream joins it by waiting on an event recorded on a stream that is
    in it;
  - waiting on an event recorded on a stream outside the capture raises (CUDA's isolation error, 905);
  - a kernel launched on a stream outside the capture while capturing raises (its work would not be in the graph);
  - at the capture's end every stream that joined must have had its last work waited on by the capturing stream (else
    CUDA's unjoined error).
Every place of the down (None: GO_DOWN's own, ahead, side, none, late) with both arms (the chain, a go arm) runs eagerly
and under capture, two layers each; a negative control puts the old unconditional join back and must raise.
   python3 -I engine/tests/test_mm_go_capture_cpu.py        ("MM GO CAPTURE CPU: ALL PASS")"""
import ast
import os
import sys
import types

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_mm_go.py")
bad = []


def check(ok, what):
    print(f"{'PASS' if ok else 'FAIL'}  {what}", flush=True)
    if not ok:
        bad.append(what)


class Cap:
    on = False


class Stream:
    def __init__(self, name):
        self.name, self.captured, self.work, self.joined = name, False, 0, 0

    def wait_event(self, ev):
        if Cap.on and ev.recorded and not ev.captured:
            raise RuntimeError(f"isolation: {self.name} waits on an event of {ev.src.name}, outside the capture")
        if Cap.on and ev.captured:
            self.captured = True
        if ev.src is not None and self is CUR[0]:            # the capturing stream waits: the source's work so far joins
            ev.src.joined = max(ev.src.joined, ev.work)

    def wait_stream(self, other):
        ev = Event()
        ev.record(other)
        self.wait_event(ev)

    def record_event(self):
        ev = Event()
        ev.record(self)
        return ev


class Event:
    def __init__(self, *a, **k):
        self.recorded = self.captured = False
        self.src, self.work = None, 0

    def record(self, stream=None):
        stream = stream or CUR[-1]
        self.recorded, self.captured, self.src, self.work = True, stream.captured, stream, stream.work

    def wait(self, stream=None):
        (stream or CUR[-1]).wait_event(self)


def launch():
    s = CUR[-1]
    if Cap.on and not s.captured:
        raise RuntimeError(f"work on {s.name} while capturing, outside the capture")
    s.work += 1


class Any:
    """Every engine object and kernel: a call is a launch on the current stream."""
    def __getattr__(self, k):
        return Any()

    def __getitem__(self, k):
        return Any()

    def __call__(self, *a, **k):
        launch()
        return Any()

    def __iter__(self):
        return iter([Any(), Any(), Any()])


class StreamCtx:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        CUR.append(self.s)

    def __exit__(self, *a):
        CUR.pop()


CUR = []
cuda = types.SimpleNamespace(current_stream=lambda: CUR[-1], Event=Event, stream=StreamCtx)
torch = types.SimpleNamespace(cuda=cuda, mul=lambda *a, **k: launch(), empty=lambda *a, **k: Any(), bfloat16="bf16")


def load(text):
    tree = ast.parse(text)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("down_end", "layer")]
    if len(fns) != 2:
        raise SystemExit(f"test_mm_go.py: down_end and layer not both found ({[f.name for f in fns]})")
    return "\n\n".join(ast.get_source_segment(text, f) for f in fns)


def run(code, capture, arm, dpl, layers=2):
    main, aux, dside, dstamp = Stream("main"), Stream("aux"), Stream("dside"), Stream("dstamp")
    CUR[:] = [main]
    ns = dict(torch=torch, aux=aux, dside=dside, dstamp=dstamp, DOWN=True, STAGER=[Any(), Any()], SLOTS=4, ROWS=4,
              tw=types.SimpleNamespace(w13_weight=Any(), w13_weight_scale=Any(), w2_weight=Any(), w2_weight_scale=Any(),
                                       _kernel_kwargs={}))
    for k in ("ctr", "HS", "src", "hq", "PR", "LD", "HF", "symm", "w_rows", "TAG", "tm", "noprep", "MAPS", "stats", "pend",
              "bias", "w_front", "rec", "CTL", "w_said", "w_cnt", "go_ctl", "c", "dev", "dg", "_stamp", "te", "td"):
        ns[k] = Any()
    exec(code, ns)
    Cap.on, main.captured = capture, capture
    try:
        for l in range(layers):
            ns["layer"](l, 5, arm, dpl)
        if capture:
            left = [s.name for s in (aux, dside, dstamp) if s.captured and s.work > s.joined]
            if left:
                raise RuntimeError(f"unjoined at the capture's end: {left}")
        return None
    except RuntimeError as ex:
        return str(ex)
    finally:
        Cap.on = False


text = open(SRC).read()
code = load(text)
places = (None, "ahead", "side", "none", "late")
for capture in (False, True):
    for arm in (None, (24, True)):
        for dpl in places:
            err = run(code, capture, arm, dpl)
            check(err is None, f"{'captured' if capture else 'eager'}, arm {arm}, the down's place {dpl}: "
                               f"{err or 'no isolation error, every stream joined'}")
# negative control: the join of 12-17 07:23 (every layer waits on dstamp) must fail under capture where no down is placed
old = code.replace("    if stamped:                                                # (only a stream in the capture may be waited\n"
                   "        main.wait_stream(dstamp)", "    if True:\n        main.wait_stream(dstamp)")
check(old != code, "the negative control could replace the guarded join")
err = run(old, True, None, None)
check(err is not None and "isolation" in err, f"negative control: the unconditional join fails under capture ({err})")
print("MM GO CAPTURE CPU: " + ("ALL PASS" if not bad else f"{len(bad)} FAILED"), flush=True)
sys.exit(1 if bad else 0)
