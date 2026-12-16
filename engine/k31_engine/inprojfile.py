"""K31_INPROJ_DIR (docs/inproj-file.md): the KDA input projections' MXFP4 codes and scales from a folder made ahead of
time, in place of the plain cast at load.

Each of Kimi K3.1's 69 KDA layers starts with one projection of 7,168 -> 49,376 (q, k, v, the output gate, f_a and
beta: vLLM's in_proj_qkvgfab, in that order), which the engine keeps in MXFP4 for DeepGEMM's FP8 x FP4 GEMM
(mxfp4dg.py). Without this setting it is cast at load by plain rounding (DeepGEMM's per_token_cast_to_fp4). The folder
holds the same kind of tensor made with each layer's input statistics (rule c of the runner's k31/inproj.py: exponents
chosen by the input's second moment, then error feedback at those exponents): the same bytes, layout and kernel; only
the codes and the exponents differ.

The folder (engine/store/inproj_pack.py makes it from the runner's build; a download holds it as it is):
  manifest.json              the format (k31-inproj-v1), the rule, the six pieces, and per KDA layer its file, size,
                             SHA-256 and rows, and the SHA-256 of every 64th row of the checkpoint's BF16 weight it was
                             made from (the fused weight, as vLLM holds it)
  inproj-L<i>.safetensors    per piece: <piece>.codes uint8 [rows, 3,584] (two codes a byte, the low nibble the even
                             input: DeepGEMM's packing) and <piece>.e8 uint8 [rows, 224] (one UE8M0 exponent byte per 32
                             inputs: the scale is 2^(e8 - 127))

At load, per layer; any failed check stops the engine with a plain message (never a quiet fall back to the plain cast:
both stations must hold the same weights):
  - the file's size and SHA-256 against the manifest (each file read once and hashed as it is read, a layer ahead of
    its use, on a thread of its own);
  - its header: the format, the layer, the six pieces with their shapes, the weight's rows and inputs;
  - every 64th row of the checkpoint's BF16 weight: their SHA-256 must be the manifest's (the folder was made from these
    weights), and the file's codes of those rows must decode to within 0.5 (relative squared error) of them: another
    layer or another order reads 1 or more, the plain cast about 0.014.
After the load, every layer of the manifest must have been used once (finish(): the hook calls it).

The manifest's own SHA-256 names the folder between the stations: k31.sh puts it in K31_INPROJ_SHA (the window's
settings comparison sees it; duo.sh's check compares the folders' manifests), and the lockstep's handshake refuses a
peer whose engine loaded another folder, or none (digest()). Without K31_INPROJ_DIR nothing here runs: mxfp4dg.prepare
casts as before, bit for bit.
"""
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

FORMAT = "k31-inproj-v1"
PIECES = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")     # vLLM's in_proj_qkvgfab, shards 0-5
SAMPLE = 64                                     # every 64th row of the fused weight: hashed, and its codes decoded
MAX_REL = 0.5                                   # relative squared error of those rows' codes against the weights
DIR = os.environ.get("K31_INPROJ_DIR", "")
SHA = os.environ.get("K31_INPROJ_SHA", "")
_PREFIX = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.in_proj_qkvgfab$")
_FILE = re.compile(r"^[A-Za-z0-9_.-]+\.safetensors$")
_S = {"man": None, "sha": "", "pool": None, "fut": {}, "used": {}, "bytes": 0, "wait": 0.0, "t0": None, "done": False}
_LOCK = threading.Lock()


class InprojError(RuntimeError):
    pass


def on() -> bool:
    return bool(DIR)


def _fail(msg: str):
    raise InprojError(f"K31_INPROJ_DIR={DIR}: {msg}")


def layer_of(prefix: str):
    """The layer index of a KDA input projection's module name ('...layers.12.self_attn.in_proj_qkvgfab'), else None."""
    m = _PREFIX.search(prefix or "")
    return int(m.group(1)) if m else None


def manifest() -> dict:
    """The folder's manifest, read and checked once."""
    if _S["man"] is not None:
        return _S["man"]
    path = os.path.join(DIR, "manifest.json")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        _fail(f"cannot read {path} ({e.strerror or e}): the folder must hold the manifest.json that came with it")
    sha = hashlib.sha256(raw).hexdigest()
    if SHA and sha != SHA:
        _fail(f"manifest.json changed after the start began (its SHA-256 is {sha[:16]}, k31.sh read {SHA[:16]}): "
              f"start again")
    try:
        m = json.loads(raw)
    except ValueError:
        _fail("manifest.json is not valid JSON: download the folder again")
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        _fail(f"manifest.json is not a {FORMAT} manifest (format {m.get('format') if isinstance(m, dict) else '?'!r}): "
              f"this engine reads {FORMAT} folders only")
    if tuple(m.get("pieces", ())) != PIECES or int(m.get("sample_every", 0)) != SAMPLE:
        _fail(f"manifest.json lists pieces {m.get('pieces')} sampled every {m.get('sample_every')} rows; this engine "
              f"needs {list(PIECES)} every {SAMPLE}")
    if not isinstance(m.get("inputs"), int) or m["inputs"] <= 0 or m["inputs"] % 128:
        _fail(f"manifest.json gives the weight's inputs as {m.get('inputs')!r}, not a multiple of 128")
    layers = m.get("layers")
    if not isinstance(layers, dict) or not layers:
        _fail("manifest.json lists no layers")
    for k, e in layers.items():
        ok = (k.isdigit() and isinstance(e, dict) and isinstance(e.get("file"), str) and _FILE.match(e["file"])
              and isinstance(e.get("bytes"), int) and isinstance(e.get("sha256"), str) and len(e["sha256"]) == 64
              and isinstance(e.get("sample_sha256"), str) and len(e["sample_sha256"]) == 64
              and isinstance(e.get("piece_rows"), list) and len(e["piece_rows"]) == len(PIECES)
              and all(isinstance(n, int) and n > 0 for n in e["piece_rows"]))
        if not ok:
            _fail(f"manifest.json's entry for layer {k} is incomplete (file, bytes, sha256, piece_rows, sample_sha256)")
    _S["man"], _S["sha"] = m, sha
    return m


def digest() -> int:
    """The folder's name for the lockstep's handshake: the first 64 bits of its manifest's SHA-256 (0: no folder). A
    folder the engine did not finish loading reads as its manifest; finish() has checked every layer by then."""
    if not DIR:
        return 0
    manifest()
    return int(_S["sha"][:16], 16)


def _read(layer: int):
    """(raw bytes, None) of a layer's file whose size and SHA-256 are the manifest's, or (None, the reason)."""
    e = manifest()["layers"][str(layer)]
    path = os.path.join(DIR, e["file"])
    try:
        size = os.path.getsize(path)
        if size != e["bytes"]:
            return None, f"{e['file']} has {size:,} bytes, the manifest {e['bytes']:,}: an unfinished or damaged copy"
        with open(path, "rb") as f:
            raw = f.read()
            try:                                  # (read once: its pages need not stay in the page cache)
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except (OSError, AttributeError):
                pass
    except OSError as x:
        return None, f"cannot read {e['file']} ({x.strerror or x})"
    if len(raw) != size:
        return None, f"{e['file']} ended after {len(raw):,} of its {size:,} bytes"
    got = hashlib.sha256(raw).hexdigest()
    if got != e["sha256"]:
        return None, (f"{e['file']} is not the file the manifest names (SHA-256 {got[:16]}, the manifest "
                      f"{e['sha256'][:16]}): damaged or changed; download the folder again")
    return raw, None


def _take(layer: int):
    """A layer's verified bytes; the next layer of the manifest is read meanwhile."""
    with _LOCK:
        if _S["pool"] is None:
            _S["pool"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="k31-inproj")
            _S["t0"] = time.time()
        fut = _S["fut"].pop(layer, None) or _S["pool"].submit(_read, layer)
        order = sorted(int(k) for k in manifest()["layers"])
        nxt = [L for L in order if L > layer]
        if nxt and nxt[0] not in _S["fut"] and nxt[0] not in _S["used"]:
            _S["fut"][nxt[0]] = _S["pool"].submit(_read, nxt[0])
    t = time.time()
    raw, why = fut.result()
    _S["wait"] += time.time() - t
    if raw is None:
        _fail(f"layer {layer}: {why}")
    return raw


def _tensors(raw: bytes, layer: int, K: int):
    """The file's pieces, checked: [(name, codes uint8 [n, K / 2], e8 uint8 [n, K / 32])] in vLLM's order."""
    from safetensors.torch import load as st_load
    try:
        t = st_load(raw)
    except Exception as x:                    # (a file whose bytes are the manifest's: only a broken folder gets here)
        _fail(f"layer {layer}: its file is not a readable safetensors file ({x})")
    want = {f"{p}.{k}" for p in PIECES for k in ("codes", "e8")}
    if set(t) != want:
        _fail(f"layer {layer}: its file holds {sorted(t)[:4]}..., not the six pieces' codes and e8")
    e = manifest()["layers"][str(layer)]
    out = []
    for p, n in zip(PIECES, e["piece_rows"]):
        c, s = t[f"{p}.codes"], t[f"{p}.e8"]
        if (c.dtype, s.dtype, tuple(c.shape), tuple(s.shape)) != (torch.uint8, torch.uint8, (n, K // 2), (n, K // 32)):
            _fail(f"layer {layer} {p}: codes {c.dtype} {tuple(c.shape)} and e8 {s.dtype} {tuple(s.shape)}, the weight "
                  f"needs uint8 [{n}, {K // 2}] and [{n}, {K // 32}]")
        out.append((p, c, s))
    return out


def scales(e8: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes -> float32 powers of two with the same bits as DeepGEMM's ceil_to_ue8m0 (exponent byte << 23)."""
    return (e8.to(torch.int32) << 23).view(torch.float32)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Packed codes int8 [n, K / 2] and float32 scales [n, K / 32] -> float32 weights [n, K]."""
    u = q.view(torch.uint8)
    codes = torch.stack((u & 0x0F, u >> 4), dim=-1).flatten(-2).long()
    tab = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=q.device)
    n, K = codes.shape
    return (tab[codes].view(n, K // 32, 32) * sf.unsqueeze(-1)).view(n, K)


def sample_rows(N: int, device=None) -> torch.Tensor:
    return torch.arange(0, N, SAMPLE, device=device)


def worst_rel(q_rows: torch.Tensor, e8_or_sf: torch.Tensor, w_rows: torch.Tensor, piece_rows) -> tuple:
    """(the largest relative squared error of a piece's sampled rows, that piece): the codes of the sampled rows
    (packed, [n, K / 2]) with their exponent bytes or float32 scales, against the weight's same rows. By piece, so that
    a small piece with another piece's codes is not hidden by the large ones."""
    sf = e8_or_sf if e8_or_sf.dtype == torch.float32 else scales(e8_or_sf)
    d = decode(q_rows.view(torch.int8), sf)
    w = w_rows.float()
    rows = sample_rows(sum(piece_rows))
    worst, which, r0 = 0.0, None, 0
    for p, n in zip(PIECES, piece_rows):
        sel = ((rows >= r0) & (rows < r0 + n)).nonzero().flatten()
        r0 += n
        if sel.numel() == 0:
            continue
        a, b = d.index_select(0, sel.to(d.device)), w.index_select(0, sel.to(w.device))
        rel = float(((a - b) ** 2).sum() / (b ** 2).sum().clamp_min(1e-30))
        if which is None or rel > worst:
            worst, which = rel, p
    return worst, which


def sample_sha(w: torch.Tensor) -> str:
    """SHA-256 of every SAMPLE-th row of a BF16 weight [N, K] (its bytes as stored)."""
    rows = w.index_select(0, sample_rows(w.shape[0], w.device)).to(torch.bfloat16).contiguous().cpu()
    return hashlib.sha256(rows.view(torch.uint8).numpy().tobytes()).hexdigest()


def codes(w: torch.Tensor, prefix: str):
    """For mxfp4dg.prepare: (codes int8 [N, K / 2], scales float32 [N, K / 32]) of the KDA input projection `prefix`
    from the folder, on w's device, as DeepGEMM's per_token_cast_to_fp4 returns them; None when the setting is off or
    `prefix` is not a KDA input projection. w: the checkpoint's fused BF16 weight [N, K] (vLLM's)."""
    if not DIR:
        return None
    layer = layer_of(prefix)
    if layer is None:
        return None
    m = manifest()
    e = m["layers"].get(str(layer))
    if e is None:
        _fail(f"the folder has no layer {layer} (it holds {len(m['layers'])} layers): it is not this model's")
    if layer in _S["used"]:
        _fail(f"layer {layer} was asked for twice")
    N, K = w.shape
    if sum(e["piece_rows"]) != N or m["inputs"] != K:
        _fail(f"layer {layer}: the folder's weight is [{sum(e['piece_rows'])} x {m.get('inputs')}], this model's "
              f"[{N} x {K}]: it is not this model's")
    got = sample_sha(w)
    if got != e["sample_sha256"]:
        _fail(f"layer {layer}: this checkpoint's weights are not the ones the folder was made from (every {SAMPLE}th "
              f"row's SHA-256 {got[:16]}, the manifest's {e['sample_sha256'][:16]}): another checkpoint or revision")
    raw = _take(layer)
    pieces = _tensors(raw, layer, K)
    del raw
    q = torch.cat([c for _, c, _ in pieces]).to(w.device).view(torch.int8)
    sf = scales(torch.cat([s for _, _, s in pieces]).to(w.device))
    rows = sample_rows(N, w.device)
    rel, piece = worst_rel(q.index_select(0, rows), sf.index_select(0, rows), w.index_select(0, rows), e["piece_rows"])
    if not rel < MAX_REL:
        _fail(f"layer {layer}: the file's {piece} codes are {rel:.3f} (relative squared error) from this checkpoint's "
              f"weights, over {MAX_REL}: another layer or another order of the pieces")
    _S["used"][layer] = rel
    _S["bytes"] += e["bytes"]
    return q.contiguous(), sf.contiguous()


def finish(log=None) -> None:
    """After the model's load: every layer of the folder used once, or the engine stops; one line for the log."""
    if not DIR or _S["done"]:
        return
    m = manifest()
    want = sorted(int(k) for k in m["layers"])
    got = sorted(_S["used"])
    pool = _S["pool"]
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)
        _S["pool"], _S["fut"] = None, {}
    if got != want:
        miss = [L for L in want if L not in _S["used"]]
        _fail(f"{len(got)} of the folder's {len(want)} layers reached the engine (missing: {miss[:8]}): the KDA input "
              f"projections must be MXFP4 by DeepGEMM (K31_DENSE_FMT ...in_proj_qkvgfab:mxfp4dg, the profiles' "
              f"default) for the folder to be used")
    _S["done"] = True
    if log is not None:
        rels = list(_S["used"].values())
        log(f"K31_INPROJ_DIR: the KDA input projection of {len(got)} layers from {DIR} (rule {m.get('rule', '?')}, "
            f"manifest {_S['sha'][:16]}): {_S['bytes'] / 1e9:.1f} GB read and checked, {_S['wait']:.1f} s of the load "
            f"spent waiting for it; sampled rows {min(rels):.4f}-{max(rels):.4f} from the weights (relative squared "
            f"error)")
