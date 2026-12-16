"""K31_INPROJ_DIR on CPU (k31_engine/inprojfile.py, mxfp4dg.prepare, store/inproj_pack.py, the lockstep's handshake),
with DeepGEMM's own per_token_cast_to_fp4 (the image's deep_gemm/utils/math.py) and a stand-in for its scale layout
(transform_sf_into_required_layout, a CUDA op: the stand-in hands back what it was given, so both paths are compared
on what they give it):
  A. off: prepare(w) and prepare(w, a KDA layer's name) give exactly DeepGEMM's cast (codes and scales bit for bit),
     with and without K31_MXFP4_PAD; with the folder set, a name that is not a KDA input projection keeps the cast;
  B. the packer: a runner build (inproj-L<i>.pt and its manifest, as tools/runner/tools/inproj_build.py writes them) and
     a checkpoint -> the folder; `check` passes; the engine's prepare takes the folder's codes and exponents exactly (not
     the cast's: the build's codes differ from it in about 10% of places), the padding rows as the cast's zeros; finish()
     logs every layer; digest() is the manifest's first 64 bits, 0 without the folder;
  C. refusals with a plain message: one byte changed in a file, a file cut short, the manifest changed after k31.sh read
     it, another checkpoint's weights, the pieces in another order (a folder re-made with q and k swapped), a layer
     missing from the folder, a layer of the folder never used (finish), not a k31-inproj-v1 manifest; `check` fails on
     the changed byte;
  D. the handshake: HELLO packs to 52 bytes and back; the same digest passes, another digest is refused naming the folder,
     any other field as before.
   python3 test_inprojfile_cpu.py      ("INPROJ FILE CPU: ALL PASS")"""
import hashlib
import importlib
import importlib.util
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
sys.path.insert(0, ENGINE)
DG_MATH = os.environ.get("DG_MATH", "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/utils/math.py")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not cond else ''}", flush=True)


if not os.path.exists(DG_MATH):
    print(f"INPROJ FILE CPU: SKIPPED (no DeepGEMM utils/math.py at {DG_MATH}: run it in the vLLM image)")
    sys.exit(0)

# deep_gemm stand-in: the image's own math.py (pure torch), and the scale layout as a pass-through
spec = importlib.util.spec_from_file_location("deep_gemm.utils.math", DG_MATH)
dgm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dgm)
dg = types.ModuleType("deep_gemm")
dg.utils = types.ModuleType("deep_gemm.utils")
dg.utils.math = dgm
dg.transform_sf_into_required_layout = lambda sf, n, k, recipe: ("SFT", sf.clone(), n, k, tuple(recipe))
sys.modules.update({"deep_gemm": dg, "deep_gemm.utils": dg.utils, "deep_gemm.utils.math": dgm})

from k31_engine import inprojfile, lockstep, mxfp4dg  # noqa: E402

PIECE_ROWS = [128, 128, 128, 128, 64, 48]       # q, k, v, g, f_a, b (the real ones: 12,288 x 4, 128, 96): every piece
#                                                 has a sampled row (each 64th), and N % 128 = 112 (K31_MXFP4_PAD pads)
K = 256
N = sum(PIECE_ROWS)
LAYERS = [0, 1]
PREFIX = "language_model.model.layers.{}.self_attn"


def name(L):
    return f"{PREFIX.format(L)}.in_proj_qkvgfab"


def env(**kw):
    """The settings as an engine's start gives them, then the modules re-read."""
    for k in ("K31_INPROJ_DIR", "K31_INPROJ_SHA", "K31_MXFP4_PAD", "K31_KDA_BLK"):
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in kw.items() if v is not None})
    importlib.reload(inprojfile)
    importlib.reload(mxfp4dg)


def cast(w):
    return dgm.per_token_cast_to_fp4(w.to(torch.bfloat16).contiguous(), use_ue8m0=True, gran_k=32)


def bits(t):
    return t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def weights(seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(N, K, generator=g) * torch.exp2(torch.randint(-9, -4, (N, 1), generator=g).float())
    w[3, :32] = 0.0                              # a zero block
    w[5, 32:64] = 1e-6                           # under DeepGEMM's 1e-4 clamp
    return w.to(torch.bfloat16)


def refused(fn, *words):
    try:
        fn()
    except inprojfile.InprojError as e:
        msg = str(e)
        return all(x in msg for x in words), msg
    except Exception as e:                       # (a refusal of another kind is a failure here)
        return False, f"{type(e).__name__}: {e}"
    return False, "not refused"


W = {L: weights(10 + L) for L in LAYERS}
T = tempfile.mkdtemp(prefix="inprojfile-")
try:
    # ---- A. off: today's cast, bit for bit
    for pad in (None, "1"):
        env(K31_MXFP4_PAD=pad)
        w = W[0]
        wp = torch.cat([w, w.new_zeros(128 - N % 128, K)]) if pad else w
        q0, sf0 = cast(wp)
        for pre in ("", name(0)):
            q, sft = mxfp4dg.prepare(w, pre)
            check(f"off{' (K31_MXFP4_PAD)' if pad else ''}, prefix {pre or 'none'!r}: DeepGEMM's cast, codes and scales "
                  f"bit for bit", same(q, q0) and same(sft[1], sf0) and sft[2:] == (wp.shape[0], K, (1, 32)))
    check("off: digest() 0, finish() quiet", inprojfile.digest() == 0 and inprojfile.finish(None) is None)

    # ---- B. a runner build and a checkpoint -> the folder -> the engine
    ckpt = os.path.join(T, "model")
    os.makedirs(ckpt)
    from safetensors.torch import save_file
    tens, idx = {}, {}
    for L in LAYERS:
        r = 0
        for p, n in zip(inprojfile.PIECES, PIECE_ROWS):
            tens[f"{PREFIX.format(L)}.{p}.weight"] = W[L][r:r + n].contiguous()
            r += n
    tens["language_model.model.layers.0.self_attn.o_proj.weight"] = torch.zeros(4, K, dtype=torch.bfloat16)
    save_file(tens, os.path.join(ckpt, "shard-0.safetensors"))
    json.dump({"weight_map": {k: "shard-0.safetensors" for k in tens}},
              open(os.path.join(ckpt, "model.safetensors.index.json"), "w"))
    json.dump({"text_config": {"linear_attn_config": {"kda_layers": [L + 1 for L in LAYERS]}}},
              open(os.path.join(ckpt, "config.json"), "w"))

    def build(out, seed=0):
        """A runner build of rule 'c': today's codes with about 10% moved one step (a stand-in for error feedback)."""
        os.makedirs(out, exist_ok=True)
        man = {"format": "k31-inproj-v1", "rule": "c", "settings": {"damp": 0.01}, "device": "cpu", "torch": "x",
               "out_err_total": {"today": 1.0, "c": 0.2}, "layers": {}}
        g = torch.Generator().manual_seed(seed)
        want = {}
        for L in LAYERS:
            q, sf = cast(W[L])
            u = q.view(torch.uint8)
            codes = torch.stack((u & 0x0F, u >> 4), dim=-1).flatten(-2)
            mag = (codes & 7).to(torch.int16)
            move = (torch.rand(codes.shape, generator=g) < 0.1) & (mag > 0) & (mag < 7)
            mag = torch.where(move, mag + torch.where(torch.rand(codes.shape, generator=g) < 0.5, -1, 1), mag)
            codes = ((codes & 8) | mag.to(torch.uint8)) & 0x0F
            codes = torch.where((codes & 7) == 0, torch.zeros_like(codes), codes)      # (no negative zero)
            packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
            e8 = ((sf.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
            want[L] = (packed.clone(), e8.clone())
            pieces, r = {}, 0
            order = list(zip(inprojfile.PIECES, PIECE_ROWS))
            for p, n in order:
                pieces[p] = {"codes": packed[r:r + n].clone(), "e8": e8[r:r + n].clone()}
                r += n
            path = os.path.join(out, f"inproj-L{L}.pt")
            torch.save({"format": "k31-inproj-v1", "layer": L, "rule": "c", "pieces": pieces,
                        "src": {p: "0" * 64 for p in inprojfile.PIECES}, "info": {"out_err": {"c": 0.2}}}, path)
            man["layers"][str(L)] = {"file": os.path.basename(path),
                                     "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                                     "out_err": {"c": 0.2}, "exp_moved": {"b": 0.25}}
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"))
        return want

    PACK = os.path.join(ENGINE, "store", "inproj_pack.py")

    def run(*args):
        e = {k: v for k, v in os.environ.items() if not k.startswith("K31_")}
        r = subprocess.run([sys.executable, PACK] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=600, env=dict(e, PYTHONPATH=ENGINE))
        return r.returncode, r.stdout.decode()

    want = build(os.path.join(T, "build-c"))
    folder = os.path.join(T, "k31-inproj-c")
    rc, out = run("pack", os.path.join(T, "build-c"), ckpt, folder)
    check("pack: the runner's build -> the folder", rc == 0 and "INPROJ PACK: OK: 2 layers" in out, out[-600:])
    rc, out = run("check", folder, ckpt)
    check("check: every file and the sampled rows against the checkpoint", rc == 0 and "INPROJ FOLDER: OK" in out, out[-600:])
    msha = hashlib.sha256(open(os.path.join(folder, "manifest.json"), "rb").read()).hexdigest()
    for pad in (None, "1"):
        env(K31_INPROJ_DIR=folder, K31_INPROJ_SHA=msha, K31_MXFP4_PAD=pad)
        good = True
        for L in LAYERS:
            q, sft = mxfp4dg.prepare(W[L], name(L))
            pq, pe = want[L]
            q_c, sf_c = cast(W[L])
            body = same(q[:N], pq.view(torch.int8)) and same(sft[1][:N], (pe.to(torch.int32) << 23).view(torch.float32))
            differs = not torch.equal(q[:N], q_c)
            zq, zsf = cast(torch.zeros(128 - N % 128, K, dtype=torch.bfloat16))
            tail = (q.shape[0] == N and sft[2] == N) if not pad else \
                (same(q[N:], zq) and same(sft[1][N:], zsf) and q.shape[0] == sft[2] == N + 128 - N % 128)
            good &= body and differs and tail and sft[3:] == (K, (1, 32))
        check(f"on{' (K31_MXFP4_PAD)' if pad else ''}: the folder's codes and exponents exactly (not the cast's), the "
              f"padding rows the cast's zeros", good)
        q, sft = mxfp4dg.prepare(W[0][:, :128].contiguous(), "language_model.model.layers.0.self_attn.o_proj")
        q0, sf0 = cast(W[0][:, :128])
        check("on: a weight that is not a KDA input projection keeps the cast", same(q[:N], q0[:N]))
        lines = []
        inprojfile.finish(lines.append)
        check("finish(): every layer used, one line naming them", len(lines) == 1 and "of 2 layers from" in lines[0]
              and msha[:16] in lines[0], lines)
        check("digest(): the manifest's first 64 bits", inprojfile.digest() == int(msha[:16], 16))

    # ---- C. refusals
    def fresh(**kw):
        env(K31_INPROJ_DIR=kw.pop("d", folder), K31_INPROJ_SHA=kw.pop("sha", msha), **kw)

    def copy_folder(tag):
        d = os.path.join(T, tag)
        shutil.copytree(folder, d)
        return d

    d = copy_folder("flip")
    p = os.path.join(d, "inproj-L1.safetensors")
    b = bytearray(open(p, "rb").read())
    b[-100] ^= 1
    open(p, "wb").write(bytes(b))
    fresh(d=d)
    mxfp4dg.prepare(W[0], name(0))
    r, msg = refused(lambda: mxfp4dg.prepare(W[1], name(1)), "layer 1", "is not the file the manifest names")
    check("a byte changed in a layer's file: refused (layer 1)", r, msg)
    rc, out = run("check", d)
    check("check: the changed byte -> FAIL", rc != 0 and "INPROJ FOLDER: FAIL" in out and "layer 1" in out, out[-400:])

    d = copy_folder("short")
    p = os.path.join(d, "inproj-L0.safetensors")
    open(p, "r+b").truncate(os.path.getsize(p) - 7)
    fresh(d=d)
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(0)), "unfinished or damaged copy")
    check("a file cut short: refused", r, msg)

    fresh(sha="0" * 64)
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(0)), "manifest.json changed after the start began")
    check("the manifest changed after k31.sh read it: refused", r, msg)

    fresh()
    w2 = W[0].clone()
    w2[0, 0] = w2[0, 0] * 2 + 0.01                # another checkpoint: one weight of a sampled row
    r, msg = refused(lambda: mxfp4dg.prepare(w2, name(0)), "not the ones the folder was made from")
    check("another checkpoint's weights (a sampled row differs): refused", r, msg)

    # q's codes under k's name and k's under q's (the same sizes), the manifest's hashes made to fit: only the decoded
    # rows can tell
    from safetensors.torch import load as st_load, save as st_save
    swapped = copy_folder("swap")
    p = os.path.join(swapped, "inproj-L0.safetensors")
    t = st_load(open(p, "rb").read())
    for k in ("codes", "e8"):
        t[f"q_proj.{k}"], t[f"k_proj.{k}"] = t[f"k_proj.{k}"], t[f"q_proj.{k}"]
    blob = st_save(t, metadata={"format": inprojfile.FORMAT, "layer": "0", "rule": "c"})
    open(p, "wb").write(blob)
    m = json.load(open(os.path.join(swapped, "manifest.json")))
    m["layers"]["0"].update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    json.dump(m, open(os.path.join(swapped, "manifest.json"), "w"))
    fresh(d=swapped, sha=hashlib.sha256(open(os.path.join(swapped, "manifest.json"), "rb").read()).hexdigest())
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(0)), "another layer or another order")
    check("the pieces in another order (q and k swapped, hashes made to fit): refused by the decoded rows", r, msg)
    shutil.rmtree(os.path.join(T, "build-c-swap"), ignore_errors=True)
    os.makedirs(os.path.join(T, "build-c-swap"))
    for f in os.listdir(os.path.join(T, "build-c")):
        shutil.copy(os.path.join(T, "build-c", f), os.path.join(T, "build-c-swap", f))
    d0 = torch.load(os.path.join(T, "build-c-swap", "inproj-L0.pt"), weights_only=True)
    d0["pieces"]["q_proj"], d0["pieces"]["k_proj"] = d0["pieces"]["k_proj"], d0["pieces"]["q_proj"]
    torch.save(d0, os.path.join(T, "build-c-swap", "inproj-L0.pt"))
    mb = json.load(open(os.path.join(T, "build-c-swap", "manifest.json")))
    mb["layers"]["0"]["sha256"] = hashlib.sha256(open(os.path.join(T, "build-c-swap", "inproj-L0.pt"), "rb").read()).hexdigest()
    json.dump(mb, open(os.path.join(T, "build-c-swap", "manifest.json"), "w"))
    rc, out = run("pack", os.path.join(T, "build-c-swap"), ckpt, os.path.join(T, "k31-inproj-swap2"))
    check("pack: a build whose pieces are mixed up is refused before a folder is written", rc != 0 and
          "decode" in out and not os.path.exists(os.path.join(T, "k31-inproj-swap2", "manifest.json")), out[-300:])

    fresh()
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(7)), "has no layer 7")
    check("a KDA layer the folder does not hold: refused", r, msg)

    fresh()
    mxfp4dg.prepare(W[0], name(0))
    r, msg = refused(lambda: inprojfile.finish(None), "1 of the folder's 2 layers", "missing: [1]")
    check("finish(): a layer of the folder never used: refused", r, msg)

    d = copy_folder("notours")
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["format"] = "something-else"
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    fresh(d=d, sha=None)
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(0)), "not a k31-inproj-v1 manifest")
    check("not a k31-inproj-v1 manifest: refused", r, msg)

    fresh(d=os.path.join(T, "nowhere"), sha=None)
    r, msg = refused(lambda: mxfp4dg.prepare(W[0], name(0)), "cannot read", "manifest.json")
    check("no folder there: refused", r, msg)

    # ---- D. the lockstep's handshake
    env()
    fields = (lockstep.MAGIC, 69, 4, 0, 4096, 8, 0, 2, 0x1234567890ABCDEF, 8, 0xFEDCBA9876543210)
    raw = struct.pack(lockstep.HELLO, *fields)
    check("handshake: HELLO packs to 52 bytes and back", len(raw) == 52 and struct.unpack(lockstep.HELLO, raw) == fields)
    th = fields[:7] + fields[8:]
    lockstep.hello_check(th, th)
    other = th[:-1] + (0,)
    try:
        lockstep.hello_check(other, th)
        r, msg = False, "not refused"
    except RuntimeError as e:
        msg = str(e)
        r = "another KDA input projection" in msg and "K31_INPROJ_DIR" in msg and "0000000000000000" in msg
    check("handshake: the peer without the folder (digest 0) -> refused naming K31_INPROJ_DIR", r, msg)
    try:
        lockstep.hello_check(th[:1] + (68,) + th[2:], th)
        r, msg = False, "not refused"
    except RuntimeError as e:
        msg = str(e)
        r = "configuration" in msg and "another KDA input projection" not in msg
    check("handshake: another layer count -> the configuration message, as before", r, msg)
    check("handshake: version LSK4", lockstep.MAGIC == 0x4C534B34)
finally:
    shutil.rmtree(T, ignore_errors=True)

print("INPROJ FILE CPU: " + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
