#!/usr/bin/env python3
"""The KDA input projections' folder (K31_INPROJ_DIR; docs/inproj-file.md, k31_engine/inprojfile.py reads it): make it
from the runner's build, or check one.

  inproj_pack.py pack BUILD_DIR MODEL_DIR OUT_DIR
      BUILD_DIR: one rule's folder of the runner's build (tools/runner/tools/inproj_build.py: inproj-L<i>.pt and its
      manifest.json). Per KDA layer: the runner's file checked against its manifest, its codes and exponent bytes
      copied as they are into OUT_DIR/inproj-L<i>.safetensors (written, read back and compared), and every 64th row of
      the layer's fused BF16 weight (q, k, v, g, f_a, b, as vLLM joins them) read from MODEL_DIR (the official
      checkpoint or the stripped one: the same dense weights) for the manifest's sample hash. OUT_DIR/manifest.json
      is written last. Reads about 1 MB of the checkpoint a layer.
  inproj_pack.py check DIR [MODEL_DIR]
      every file of a folder against its manifest (size, SHA-256, header, shapes), as the engine reads them; with
      MODEL_DIR also each layer's sampled rows against that checkpoint (their hash, and how far the codes decode from
      them). Ends with "INPROJ FOLDER: OK ..." or "INPROJ FOLDER: FAIL ...".
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from k31_engine import inprojfile as ipf  # noqa: E402

RUNNER_FORMAT = "k31-inproj-v1"                 # (the runner's side files carry the same format name)
ABOUT = ("Kimi K3.1's KDA input projections (q, k, v, g, f_a and b of each KDA layer, fused as vLLM's in_proj_qkvgfab) "
         "in MXFP4 as DeepGEMM's FP8 x FP4 GEMM takes them: codes packed two a byte (the low nibble the even input), one "
         "UE8M0 exponent byte per 32 inputs (the scale is 2^(e8 - 127)). Made with each layer's input statistics instead "
         "of plain rounding; the engine loads them with K31_INPROJ_DIR in place of its cast at load.")


def drop_cache(path):
    """Leave no page cache behind for a file this tool has read or written (a window may be measuring)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def read_bytes(path):
    with open(path, "rb") as f:
        raw = f.read()
    drop_cache(path)
    return raw


def kda_layers(model_dir):
    c = json.load(open(os.path.join(model_dir, "config.json")))
    c = c.get("text_config", c)
    return [i - 1 for i in c["linear_attn_config"]["kda_layers"]]          # (the config counts from 1)


class Checkpoint:
    """A checkpoint's BF16 projections by name, through its safetensors index (rows read one at a time)."""

    def __init__(self, model_dir):
        self.dir = model_dir
        self.idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def name(self, layer, piece):
        for pre in ("language_model.model.layers.", "model.layers."):
            n = f"{pre}{layer}.self_attn.{piece}.weight"
            if n in self.idx:
                return n
        raise KeyError(f"no {piece} of layer {layer} in {self.dir}")

    def handle(self, fname):
        if fname not in self.files:
            self.files[fname] = safe_open(os.path.join(self.dir, fname), "pt", device="cpu")
        return self.files[fname]

    def shape(self, layer, piece):
        n = self.name(layer, piece)
        sl = self.handle(self.idx[n]).get_slice(n)
        return tuple(sl.get_shape()), sl.get_dtype()

    def rows(self, layer, piece, rows):
        n = self.name(layer, piece)
        sl = self.handle(self.idx[n]).get_slice(n)
        return torch.cat([sl[r:r + 1] for r in rows]) if rows else None

    def sampled(self, layer, piece_rows):
        """Every SAMPLE-th row of the fused weight [sum(piece_rows), K] (BF16), the pieces in vLLM's order."""
        out, base = [], 0
        for piece, n in zip(ipf.PIECES, piece_rows):
            first = (-base) % ipf.SAMPLE
            local = list(range(first, n, ipf.SAMPLE))
            if local:
                out.append(self.rows(layer, piece, local))
            base += n
        return torch.cat(out)


def sample_sha_rows(rows):
    return hashlib.sha256(rows.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()




def pack(build_dir, model_dir, out_dir):
    t00 = time.time()
    man_in = json.load(open(os.path.join(build_dir, "manifest.json")))
    if man_in.get("format") != RUNNER_FORMAT:
        raise SystemExit(f"{build_dir}/manifest.json: format {man_in.get('format')!r}, not {RUNNER_FORMAT}")
    ck = Checkpoint(model_dir)
    want = kda_layers(model_dir)
    have = sorted(int(k) for k in man_in["layers"])
    if have != want:
        raise SystemExit(f"the build has layers {have[:6]}... ({len(have)}), the model's KDA layers are {want[:6]}... "
                         f"({len(want)})")
    os.makedirs(out_dir, exist_ok=True)
    layers, K = {}, None
    for L in have:
        t0 = time.time()
        e_in = man_in["layers"][str(L)]
        raw = read_bytes(os.path.join(build_dir, e_in["file"]))
        if hashlib.sha256(raw).hexdigest() != e_in["sha256"]:
            raise SystemExit(f"layer {L}: {e_in['file']} is not the file the build's manifest names")
        d = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        del raw
        if d.get("format") != RUNNER_FORMAT or int(d.get("layer", -1)) != L or tuple(d["pieces"]) != ipf.PIECES:
            raise SystemExit(f"layer {L}: the build's file holds format {d.get('format')}, layer {d.get('layer')}, "
                             f"pieces {list(d['pieces'])}")
        tensors, piece_rows = {}, []
        for p in ipf.PIECES:
            c, e = d["pieces"][p]["codes"].contiguous(), d["pieces"][p]["e8"].contiguous()
            shp, dt = ck.shape(L, p)
            if c.dtype != torch.uint8 or e.dtype != torch.uint8 or tuple(c.shape) != (shp[0], shp[1] // 2) \
                    or tuple(e.shape) != (shp[0], shp[1] // 32) or dt != "BF16":
                raise SystemExit(f"layer {L} {p}: codes {tuple(c.shape)} e8 {tuple(e.shape)} against the checkpoint's "
                                 f"{dt} {shp}")
            K = shp[1] if K is None else K
            if shp[1] != K:
                raise SystemExit(f"layer {L} {p}: {shp[1]} inputs, not {K}")
            tensors[f"{p}.codes"], tensors[f"{p}.e8"] = c, e
            piece_rows.append(int(shp[0]))
        meta = {"format": ipf.FORMAT, "layer": str(L), "rule": str(d.get("rule", man_in.get("rule", "?")))}
        blob = st_save(tensors, metadata=meta)
        name = f"inproj-L{L}.safetensors"
        path = os.path.join(out_dir, name)
        with open(path + ".tmp", "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
        drop_cache(path)
        back = read_bytes(path)                       # read back: the bytes written and their tensors
        if back != blob:
            raise SystemExit(f"layer {L}: {name} reads back other bytes than were written")
        got = st_load(back)
        if set(got) != set(tensors) or any(not torch.equal(got[k], tensors[k]) for k in tensors):
            raise SystemExit(f"layer {L}: {name}'s tensors are not the build's")
        w = ck.sampled(L, piece_rows)
        rows = ipf.sample_rows(sum(piece_rows))
        q = torch.cat([tensors[f"{p}.codes"] for p in ipf.PIECES]).index_select(0, rows)
        s = torch.cat([tensors[f"{p}.e8"] for p in ipf.PIECES]).index_select(0, rows)
        rel, piece = ipf.worst_rel(q, s, w, piece_rows)
        if not rel < ipf.MAX_REL:                     # (the engine would refuse it: another layer, order or model)
            raise SystemExit(f"layer {L}: the build's {piece} codes decode {rel:.3f} (relative squared error) from the "
                             f"checkpoint's weights, over {ipf.MAX_REL}: not this checkpoint's, or the pieces mixed up")
        layers[str(L)] = {"file": name, "bytes": len(back), "sha256": hashlib.sha256(back).hexdigest(),
                          "rows": sum(piece_rows), "piece_rows": piece_rows, "sample_sha256": sample_sha_rows(w),
                          "sample_rel_err": round(rel, 6), "src_sha256": d.get("src", {}),
                          "out_err": e_in.get("out_err"), "exp_moved": e_in.get("exp_moved")}
        print(f"layer {L:2d}: {len(back) / 1e6:.1f} MB, sampled rows {rel:.4f} from the weights | {time.time() - t0:.1f}s",
              flush=True)
        del d, tensors, blob, back, got
    man = {"format": ipf.FORMAT, "about": ABOUT, "rule": man_in.get("rule"), "pieces": list(ipf.PIECES), "inputs": K,
           "sample_every": ipf.SAMPLE, "model": "moonshotai/Kimi-K3.1-Pro",
           "build": {k: man_in.get(k) for k in ("settings", "device", "torch", "out_err_total")},
           "layers": layers}
    with open(os.path.join(out_dir, "manifest.json.tmp"), "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    os.replace(os.path.join(out_dir, "manifest.json.tmp"), os.path.join(out_dir, "manifest.json"))
    tot = sum(e["bytes"] for e in layers.values())
    sha = hashlib.sha256(open(os.path.join(out_dir, "manifest.json"), "rb").read()).hexdigest()
    rels = [e["sample_rel_err"] for e in layers.values()]
    print(f"INPROJ PACK: OK: {len(layers)} layers, {tot / 1e9:.2f} GB in {out_dir}; manifest {sha}; sampled rows "
          f"{min(rels):.4f}-{max(rels):.4f} from the weights; {time.time() - t00:.0f} s", flush=True)
    return 0


def check(folder, model_dir=None):
    """Every file against the manifest, as the engine reads them; with model_dir the sampled rows too."""
    t00 = time.time()
    ipf.DIR, ipf.SHA = folder, ""
    ipf._S.update({"man": None, "sha": ""})
    bad = []
    try:
        man = ipf.manifest()
    except ipf.InprojError as e:
        print(f"INPROJ FOLDER: FAIL: {e}")
        return 1
    ck = Checkpoint(model_dir) if model_dir else None
    if ck is not None and sorted(int(k) for k in man["layers"]) != kda_layers(model_dir):
        bad.append("its layers are not the checkpoint's KDA layers")
    tot = 0
    for k in sorted(man["layers"], key=int):
        L, e = int(k), man["layers"][k]
        raw, why = ipf._read(L)
        if raw is None:
            bad.append(f"layer {L}: {why}")
            print(f"layer {L:2d}: {why}", flush=True)
            continue
        drop_cache(os.path.join(folder, e["file"]))
        tot += len(raw)
        try:
            pieces = ipf._tensors(raw, L, man["inputs"])
        except ipf.InprojError as x:
            bad.append(str(x))
            print(f"layer {L:2d}: {x}", flush=True)
            continue
        msg = ""
        if ck is not None:
            w = ck.sampled(L, e["piece_rows"])
            rows = ipf.sample_rows(e["rows"])
            q = torch.cat([c for _, c, _ in pieces]).index_select(0, rows)
            s = torch.cat([s_ for _, _, s_ in pieces]).index_select(0, rows)
            rel, _ = ipf.worst_rel(q, s, w, e["piece_rows"])
            if sample_sha_rows(w) != e["sample_sha256"]:
                bad.append(f"layer {L}: the checkpoint's sampled rows are not the ones the folder was made from")
            if not rel < ipf.MAX_REL:
                bad.append(f"layer {L}: the codes decode {rel:.3f} from the checkpoint's weights")
            msg = f", sampled rows {rel:.4f} from the weights"
        print(f"layer {L:2d}: ok{msg}", flush=True)
    word = "OK" if not bad else "FAIL"
    print(f"INPROJ FOLDER: {word}: {len(man['layers'])} layers, {tot / 1e9:.2f} GB checked in {time.time() - t00:.0f} s"
          + (f" against {model_dir}" if model_dir else "") + (f"; {len(bad)} problems: {'; '.join(bad[:4])}" if bad else "")
          + f"; manifest {ipf._S['sha']}", flush=True)
    return 0 if not bad else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("build_dir")
    a.add_argument("model_dir")
    a.add_argument("out_dir")
    c = sub.add_parser("check")
    c.add_argument("folder")
    c.add_argument("model_dir", nargs="?")
    x = p.parse_args()
    if x.cmd == "pack":
        return pack(x.build_dir, x.model_dir, x.out_dir)
    return check(x.folder, x.model_dir)


if __name__ == "__main__":
    sys.exit(main())
