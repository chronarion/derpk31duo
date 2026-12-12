"""B's service for the duo (the wing): the shared experts' chain and the peer experts of B's map, for requests A writes
over link 1 into B's GPU memory, answered into A's memory. Window G2 drives it with recorded and synthetic requests
(duo/g2req.py, duo/g2drv.cc); G3 / G4 put A's engine on the other end.

Start-up:
  - vLLM's custom ops under the served engine's compilation settings; DeepGEMM with the fork's headers (mounted over
    the image's two files, as k31.sh mounts them); a torch.distributed world of one (MegaMoE's symmetric buffer).
  - every MoE layer's shared experts from the stripped checkpoint's BF16 weights, converted as the fast profile
    converts them (K31_DENSE_FMT): gate_up = [gate; up] as 128 x 128 FP8 blocks on CUTLASS (fp6.py's fp8c lines),
    down as W8A16 (w8a16.quantize, then Marlin's layout where the profile's table puts it); the forward is fp6.py's
    apply for those two forms around vLLM's SituAndMul with the model's SiTU constants.
  - the peer experts: per layer, the wing map's B experts as exact MXFP4 rows merged from the record store (hi2 + lo2
    records, exactsrc.StoreRows: the engine's store start), one DeepGemmMegaMoEExperts bank per layer.
  - per (layer, mode) a CUDA graph: duok's wait kernel (the request's trailer; its expert ids -> this layer's bank
    rows), MegaMoE's prep + the fork's MegaMoE into the peer answer region, the shared chain into the shared answer
    region, each answer sent by a duok kernel (trailer, then the doorbell the proxy thread posts from).
Serving: both sides know the plan's sequence of (request, mode); B enqueues the graphs in that order and each one
waits on the GPU for its request. Then the reference pass: every request again, eagerly (no graph, no wait), from
the plan's inputs; the comparison with what A received is g2cmp.py's.

  python3 -I bsvc.py --plan DIR --wing WING.json --model /model --store /hi2 --bind ADDRESS [--port 18810]
      [--core 6] [--load all|used] --out DIR
Writes to --out: svc.json (start-up, memory, counters), stamps.npy (per send: request seen, peer answer sent, shared
answer sent, gate_up done; B's GPU timer, ns), refs_peer.bin / refs_shared.bin (per request of the plan).
--engine: engine.jsonl (one record per connection of A's engine) and b-stamps-<connection>[-<snapshot>].npy (per
seq: the dispatcher saw its header (host clock), request 1 seen, peer answer sent, shared answer sent, request 2
seen (GPU timer)); A asks for a snapshot with one byte on its TCP connection after each dump's clock pings
(duo/clockmap.py maps B's clocks onto A's with them)."""
import argparse
import ctypes
import importlib
import json
import os
import struct
import sys
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("ENGINE", "/engine"))
import duolink  # noqa: E402

H, X, I, K = 7168, 3584, 3072, 16
M_PEER, M_SHARED, M_CONC = 1, 2, 4
TAG_PEER, TAG_SHARED = 0x5045, 0x5348
DRV_MAGIC = 0xd0a52d01
NSC = 8                          # stamp columns per seq (duok.cu; B uses the first four)
RING = 1 << 16                   # stamps kept per seq (as the engine's ring: a dump's two ping bursts and the
                                 # requests between them must all still be in it)
TMAX = 32
ST_ABORT, ST_MISMATCH, ST_NOTMAP, ST_WAITS, ST_SENT = range(5)
dev = torch.device("cuda")


def log(m):
    print(f"[bsvc {time.strftime('%T')}] {m}", flush=True)


class _Arr:
    def __init__(self, ptr, shape, typestr):
        self.__cuda_array_interface__ = {"shape": shape, "typestr": typestr, "data": (ptr, False), "version": 3}


def dview(ptr: int, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    """A torch tensor over device memory at ptr (not torch's: the registered arena)."""
    n = int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
    t = torch.as_tensor(_Arr(ptr, (n,), "|u1"), device=dev)
    return t.view(dtype).view(shape)


# --------------------------------------------------------------------------------------------- the shared chain
class Shared:
    """One layer's shared experts as the fast profile serves them (fp6.py: gate_up fp8c, down w8a16)."""

    def __init__(self, model_dir: str, layer: int, act, w8a16):
        from safetensors import safe_open
        pre = f"language_model.model.layers.{layer}.block_sparse_moe.shared_experts."
        with safe_open(os.path.join(model_dir, f"layer-{layer:02d}.safetensors"), framework="pt", device="cpu") as f:
            g, u, d = (f.get_tensor(pre + n + ".weight") for n in ("gate_proj", "up_proj", "down_proj"))
        w = torch.cat([g, u], 0).to(dev)            # MergedColumnParallelLinear: shard 0 = gate, shard 1 = up
        N, Kd = w.shape
        wb = w.float().view(N // 128, 128, Kd // 128, 128)          # fp6.py, fmt == "fp8c"
        sw = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
        self.wq = (wb / sw[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(N, Kd).contiguous()
        self.sw = sw.contiguous()
        del wb, w
        dw = d.to(dev)
        N2, K2 = dw.shape
        if K2 % w8a16.GK or not w8a16.preferred(N2, K2):
            raise RuntimeError(f"layer {layer}: the profile keeps the shared down ({N2} x {K2}) on vLLM's FP8 path, "
                               f"which this service does not implement (check K31_W8A16_CFG / K31_W8A16_OVERRIDE)")
        q, sc = w8a16.quantize(dw)
        self.q, self.sc = w8a16.maybe_marlin(q, sc)
        self.marlin = isinstance(self.q, w8a16.MarlinW)
        del dw
        self.act, self.w8a16 = act, w8a16

    def gate_up(self, h):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        xq, sx = per_token_group_quant_fp8(h, 128, column_major_scales=True, use_ue8m0=False)
        return ops.cutlass_scaled_mm(xq, self.wq.t(), sx, self.sw.t(), torch.bfloat16)

    def rest(self, gu):
        return self.w8a16.linear(self.act(gu), self.q, self.sc)

    def __call__(self, h):
        return self.rest(self.gate_up(h))


# -------------------------------------------------------------------------------------------- the peer experts
def make_bank(n: int, prefix: str):
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (MEGA_MOE_MXFP4, DeepGemmMegaMoEExperts,
                                                                         MegaMoEActivation)
    cfg = types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_batched_tokens=TMAX),
                                compilation_config=types.SimpleNamespace(static_forward_context={}))
    with torch.device(dev):
        return DeepGemmMegaMoEExperts(cfg, num_experts=n, num_local_experts=n, experts_start_idx=0, top_k=K,
                                      hidden_size=X, intermediate_size=I,
                                      activation=MegaMoEActivation("situ", alpha=SITU[0], beta=SITU[1]),
                                      weight_format=MEGA_MOE_MXFP4, max_num_tokens=TMAX, prefix=prefix)


SITU = (4.0, 25.0)


ENG_MAGIC = 0xd0a5e302          # k31_engine/duo.py's hello
MBOX_SLOTS = 64
TS_MAX = 20                      # rows per request the engine sends at most (4 conversations x 5)
WING_TMAX = 8                    # wing calls (picks for B's experts) come from A's one-call path: at most 8 rows
MODE_PEER, MODE_SHARED, MODE_WING = 1, 2, 3
MODE_PING = 1                    # a clock ping's header (layer 0, 0 rows): the ping graph (a wait, a bare trailer back)
TAG_PING = 0x5049
# B's arena in the engine mode: first request (header, h), second request (header, picks, latent rows), the peer
# answer, the shared answer; A's landing slot: the peer rows at +0, the shared rows at +PEER_PART in a wing call
# (at +0 when the shared chain is all the call asks)
REQ2_OFF, PANS_OFF, SANS_OFF, ENG_ARENA = 512 << 10, 768 << 10, 1 << 20, 2 << 20
PING_OFF = ENG_ARENA - (64 << 10)  # the ping answer's trailer
PEER_PART = 144 << 10


def engine_main(a):
    """--engine: serve A's engine (k31_engine/duo.py, K31_DUO_SHARED=1 / K31_DUO_WING=1) in the order A sends:
      the shared chain alone (mode 2): A's request (64-byte header, h, trailer) in the first request slot, its header
        in the mailbox ring (host memory); libduok's dispatcher sees the header and launches the graph of its (mode,
        layer, T): wait, the chain, the answer to the landing slot the header names.
      a wing call (mode 3, with --wing): the same first request starts the graph (wait, gate_up), whose second wait
        takes A's second request (B's picks and the latent rows, same seq) from the second slot, then MegaMoE on B's
        bank of the layer (the wing map's experts, exact rows from the store) -> the peer answer, then SiTU + down ->
        the shared answer.
    One connection at a time (a server start of A per connection); counters per connection go to the log and to
    --out/engine.jsonl."""
    T0 = time.time()
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    tc = cfgj.get("text_config", cfgj)
    global SITU
    SITU = (float(tc["activation_situ_beta"]), float(tc["activation_situ_linear_beta"]))
    layers = list(range(int(tc.get("first_k_dense_replace", 1)), int(tc["num_hidden_layers"])))
    from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config
    ctx = set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE,
                                                                                  custom_ops=["all"])))
    ctx.__enter__()
    torch.cuda.set_device(0)
    from vllm.model_executor.layers.activation import SituAndMul
    from k31_engine import w8a16
    act = SituAndMul(beta=SITU[0], linear_beta=SITU[1])
    lnk = duolink.Link(os.environ.get("DUO_LIB", "/duo"))
    dk = lnk.dk
    arena = lnk.device_alloc(ENG_ARENA)
    assert arena % (1 << 16) == 0, "the arena must be 64 KiB aligned"
    assert 64 + TS_MAX * H * 2 + 16 <= REQ2_OFF and TS_MAX * H * 2 + 16 <= ENG_ARENA - SANS_OFF
    bells_h, bells_d = lnk.host_alloc(4096)
    mbox_h, _ = lnk.host_alloc(MBOX_SLOTS * 64)
    t = time.time()
    shared = {k: Shared(a.model, k, act, w8a16) for k in layers}
    torch.cuda.empty_cache()
    log(f"engine mode: shared experts of {len(shared)} layers converted in {time.time() - t:.1f} s "
        f"({sum(x.marlin for x in shared.values())} downs on Marlin); free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")
    hw = torch.randn(5, H, dtype=torch.bfloat16, device=dev)
    for k in layers[:2]:
        shared[k](hw)
    # ---- the wing: B's experts per layer as exact rows, MegaMoE's buffer, the warm-up (JIT per bank size)
    banks, rowmaps, bexp, symm, wing_rep = {}, {}, {}, {}, {}
    if a.wing:
        import torch.distributed as dist
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(a.port + 1000))
        dist.init_process_group("nccl", rank=0, world_size=1)
        from vllm.utils.deep_gemm import _import_deep_gemm
        dg = _import_deep_gemm()
        dg.set_pdl(os.environ.get("PDL", "1") == "1")
        mega = importlib.import_module(dg.__name__ + ".mega")
        from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
        from k31_engine.exactsrc import StoreRows
        wing = json.load(open(a.wing))
        only = {int(v) for v in (a.wing_layers or "").split(",") if v}      # a test's few layers (else all)
        bexp = {k: [int(e) for e in wing["layers"][str(k)]["b"]] for k in layers if not only or k in only}
        need = sum(len(v) for v in bexp.values()) * 17547264
        free = torch.cuda.mem_get_info()[0]
        if need + (3 << 30) > free:
            raise RuntimeError(f"B's map needs {need / 2**30:.1f} GiB of rows and {free / 2**30:.1f} GiB is free")
        layout = json.load(open(os.path.join(a.store, "layout.json")))
        sr = StoreRows(a.store, layout, blocks=int(os.environ.get("K31_MERGE_BLOCKS", "152")))
        t, nbytes = time.time(), 0
        for k in bexp:
            banks[k] = make_bank(len(bexp[k]), f"wing.layers.{k}.experts")
            nbytes += sr.write_rows(k, bexp[k], banks[k], 0, dev)
            rm = torch.full((896,), -1, dtype=torch.int32)
            for j, e in enumerate(bexp[k]):
                rm[e] = j
            rowmaps[k] = rm.to(dev)
        sr.close()
        wing_rep = {"experts": sum(len(v) for v in bexp.values()), "banks_s": round(time.time() - t, 1),
                    "gib_read": round(nbytes / 2**30, 1)}
        group = dist.group.WORLD
        sizes = sorted({len(v) for v in bexp.values()})
        base = dg.get_symm_buffer_for_mega_moe(group, sizes[-1], TMAX, K, X, I, activation="situ", mma_type="fp8xfp4")
        symm = {n: (base if n == sizes[-1] else mega.SymmBuffer(base.group, n, TMAX, K, X, I, 0, mma_type="fp8xfp4",
                                                                activation="situ", base=base)) for n in sizes}

        def peer(k, x, w, ids, y, T):
            sb = symm[len(bexp[k])]
            prepare_megamoe_inputs(x, w, ids, sb.x[:T], sb.x_sf[:T], sb.topk_idx[:T], sb.topk_weights[:T])
            b = banks[k]
            dg.fp8_fp4_mega_moe(y, (b.l1_weights[0], b.l1_weights[1]), (b.l2_weights[0], b.l2_weights[1]), sb,
                                fast_math=True, **b._kernel_kwargs)
        xw = torch.randn(5, X, dtype=torch.bfloat16, device=dev)
        yw = torch.empty(5, X, dtype=torch.bfloat16, device=dev)
        done = set()
        for k in bexp:
            n = len(bexp[k])
            if n in done:
                continue
            done.add(n)
            idw = torch.full((5, K), -1, dtype=torch.int64, device=dev)
            idw[:, :4] = torch.arange(20, device=dev).view(5, 4) % n
            peer(k, xw, torch.where(idw >= 0, 0.25, 0.0).float(), idw, yw, 5)
        torch.cuda.synchronize()
        log(f"engine mode: the wing's {wing_rep['experts']} experts in {wing_rep['banks_s']} s "
            f"({wing_rep['gib_read']} GiB of records), MegaMoE warm for {len(done)} bank sizes; free "
            f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")
    seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
    stamps = torch.zeros((RING, NSC), dtype=torch.int64, device=dev)
    status = torch.zeros(8, dtype=torch.int32, device=dev)
    ids64 = torch.full((TMAX, K), -1, dtype=torch.int64, device=dev)
    w32 = torch.zeros((TMAX, K), dtype=torch.float32, device=dev)
    d1 = lnk.dev(a.dev, a.gid, a.bind)
    amr = lnk.reg_gpu(d1, arena, ENG_ARENA)
    mmr = lnk.reg_host(d1, mbox_h, MBOX_SLOTS * 64)
    graphs, table = {}, (ctypes.c_uint64 * (4 * 256 * (TS_MAX + 1)))()
    pool = torch.cuda.graph_pool_handle()
    cap, run = torch.cuda.Stream(), torch.cuda.Stream()
    TMO = int(a.wait_ms) * 1000000
    n_conn = 0

    def capture(mode, k, T, land, pf=False):
        """The graph of (mode, layer, rows). A wing graph runs the shared gate projection before it waits for request 2
        (as G4 ran), or with pf (A's hello asks: K31_DUO_PEER_FIRST) after the peer answer, so that MegaMoE starts as
        soon as request 2 lands; the shared rows then come after the peer rows' MegaMoE and the gate projection."""
        h_v = dview(arena + 64, (T, H), torch.bfloat16)
        o_v = dview(arena + SANS_OFF, (T, H), torch.bfloat16)
        xoff = (64 + T * 128 + 1023) // 1024 * 1024
        x_v = dview(arena + REQ2_OFF + xoff, (T, X), torch.bfloat16)
        y_v = dview(arena + PANS_OFF, (T, X), torch.bfloat16)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=cap):
            sp = torch.cuda.current_stream().cuda_stream
            assert dk.duok_wait(sp, arena, 64 + T * H * 2, T, k, mode, 1, seq_ctr.data_ptr(), None, None, None,
                                stamps.data_ptr(), RING, 0, status.data_ptr(), TMO) == 0
            if mode == MODE_SHARED:
                o_v.copy_(shared[k](h_v))
            else:
                gu = None if pf else shared[k].gate_up(h_v)
                assert dk.duok_wait(sp, arena + REQ2_OFF, xoff + T * X * 2, T, k, MODE_PEER, 0, seq_ctr.data_ptr(),
                                    rowmaps[k].data_ptr(), ids64.data_ptr(), w32.data_ptr(), stamps.data_ptr(), RING,
                                    3, status.data_ptr(), TMO) == 0
                peer(k, x_v, w32[:T], ids64[:T], y_v, T)
                assert dk.duok_send(sp, arena + PANS_OFF + T * X * 2, T * X * 2, TAG_PEER, seq_ctr.data_ptr(),
                                    bells_d, PANS_OFF, land, arena + 28, stamps.data_ptr(), RING, 1,
                                    status.data_ptr()) == 0
                if gu is None:                   # (h stays in the request slot: A's next request waits for these rows)
                    gu = shared[k].gate_up(h_v)
                o_v.copy_(shared[k].rest(gu))
            # (its own doorbell: a wing call's peer answer rang the first one with the same seq)
            assert dk.duok_send(sp, arena + SANS_OFF + T * H * 2, T * H * 2, TAG_SHARED, seq_ctr.data_ptr(),
                                bells_d + duolink.BELL_BYTES, SANS_OFF, land + (PEER_PART if mode == MODE_WING else 0),
                                arena + 28, stamps.data_ptr(), RING, 2, status.data_ptr()) == 0
        return g

    def capture_ping(land):
        """A clock ping: B's kernel already waits when the request lands (A rings the header's doorbell first, the
        request's PING_US later): the wait's stamp (column 0) is its arrival; a bare trailer goes back at once
        (column 2: sent)."""
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=cap):
            sp = torch.cuda.current_stream().cuda_stream
            assert dk.duok_wait(sp, arena, 64, 0, 0, MODE_PING, 1, seq_ctr.data_ptr(), None, None, None,
                                stamps.data_ptr(), RING, 0, status.data_ptr(), TMO) == 0
            assert dk.duok_send(sp, arena + PING_OFF, 0, TAG_PING, seq_ctr.data_ptr(), bells_d + duolink.BELL_BYTES,
                                PING_OFF, land, arena + 28, stamps.data_ptr(), RING, 2, status.data_ptr()) == 0
        return g

    log(f"engine mode ready in {time.time() - T0:.0f} s; accepting A on {a.bind}:{a.port}")
    while True:
        try:
            sock = lnk.accept(a.bind, a.port, a.accept_s)
        except RuntimeError as e:
            log(f"no more connections ({e}); exiting")
            break
        n_conn += 1
        mine = struct.pack("<IIII QQ 8I", ENG_MAGIC, MBOX_SLOTS, mmr.rkey, REQ2_OFF, mbox_h, 1 if a.wing else 0,
                           1, *([0] * 7))     # [6] = 1: the ping graph (armed clock pings)
        th = struct.unpack("<IIII QQ 8I", lnk.swap(sock, mine))
        if th[0] != ENG_MAGIC:
            log("a peer with another version: closing")
            os.close(sock)
            continue
        nslot, slot, land, wants_wing = th[1], th[2], th[3], th[5]
        pf = bool(th[4] & 1)                      # A's flags: bit 0, the wing graphs' peer answer first
        if graphs and (land != getattr(engine_main, "_land", land) or pf != getattr(engine_main, "_pf", pf)):
            # the graphs bake A's landing base and the wing graphs' order: recapture
            graphs.clear()
            ctypes.memset(ctypes.addressof(table), 0, ctypes.sizeof(table))
        engine_main._land, engine_main._pf = land, pf
        ts = sorted({v for v in th[6:] if 0 < v <= TS_MAX})
        if wants_wing and not a.wing:
            log("A asks for the wing but this service has no map (--wing): its wing calls would go unanswered")
        t = time.time()
        for k in layers:                          # graphs of (mode, layer, T) not captured yet
            for T in ts:
                for mode in ((MODE_SHARED, MODE_WING) if (k in bexp and T <= WING_TMAX) else (MODE_SHARED,)):
                    if (mode, k, T) in graphs:
                        continue
                    graphs[(mode, k, T)] = g = capture(mode, k, T, land, pf)
                    table[(mode * 256 + k) * (TS_MAX + 1) + T] = g.raw_cuda_graph_exec()
        if (MODE_PING, 0, 0) not in graphs:
            graphs[(MODE_PING, 0, 0)] = g = capture_ping(land)
            table[(MODE_PING * 256 + 0) * (TS_MAX + 1) + 0] = g.raw_cuda_graph_exec()
        # counters and the mailbox start clean before A can write anything (its queue pair is not connected yet)
        seq_ctr.zero_()
        status.zero_()
        stamps.zero_()
        ctypes.memset(mbox_h, 0, MBOX_SLOTS * 64)
        torch.cuda.synchronize()
        q, rem = lnk.qp(d1, sock, amr)
        chans = [duolink.Chan(q, ctypes.pointer(amr), rem.addr, rem.rkey, bells_h + i * duolink.BELL_BYTES)
                 for i in (0, 1)]                 # doorbell 0: peer answers; 1: shared answers
        proxy = lnk.proxy(chans, a.core)
        seen = np.zeros(RING, dtype=np.uint64)  # the dispatcher's CLOCK_REALTIME when it saw each header
        disp = dk.duok_disp_start(mbox_h, MBOX_SLOTS, ctypes.cast(table, ctypes.c_void_p), TS_MAX + 1, run.cuda_stream,
                                  a.core2, seen.ctypes.data, RING)
        lnk.swap(sock, struct.pack("<i", 1))      # ready: A sends its first request after this
        log(f"connection {n_conn}: A's {nslot} landing slots of {slot} B at +{land}; row counts {ts}; wing "
            f"{bool(wants_wing and a.wing)}{' (peer answer first)' if pf else ''}; {len(graphs)} graphs "
            f"({time.time() - t:.1f} s); serving")
        t = time.time()
        import socket as _s
        sk = _s.socket(fileno=os.dup(sock))

        def bstamps(tag):                         # per seq: dispatcher saw (host ns), and B's GPU stamps (ns)
            n_ = int(seq_ctr.item())
            sts_ = stamps.cpu().numpy()
            lo_ = max(1, n_ - RING + 1)
            np.save(os.path.join(a.out, f"b-stamps-{n_conn}{tag}.npy"),
                    np.array([[i, int(seen[i % RING]), *[int(v) for v in sts_[i % RING][:4]]]
                              for i in range(lo_, n_ + 1)], dtype=np.int64).reshape(-1, 6))
        snaps = 0
        try:
            while True:                           # A's only later bytes: one per dump (its clock pings just ran),
                data = sk.recv(64)                # for B's stamps of that moment; the connection's end is EOF
                if not data:
                    break
                for _ in data:
                    snaps += 1
                    bstamps(f"-{snaps}")
        except OSError:
            pass
        sk.close()
        cnt = (ctypes.c_uint64 * 3)()
        dk.duok_disp_stop(disp, ctypes.cast(cnt, ctypes.c_void_p))
        torch.cuda.synchronize()
        posts, failed = int(lnk.lk.duo_proxy_posts(proxy)), int(lnk.lk.duo_proxy_failed(proxy))
        lnk.lk.duo_proxy_stop(proxy)
        lnk.lk.duo_qp_destroy(q)
        os.close(sock)
        st = [int(v) for v in status.cpu()]
        n = int(seq_ctr.item())
        sts = stamps.cpu().numpy()
        idx = [i % RING for i in range(max(1, n - RING + 1), n + 1)]
        b_sh = [(sts[i, 2] - sts[i, 0]) / 1e3 for i in idx if sts[i, 2] > 0 and sts[i, 0] > 0]
        b_pe = [(sts[i, 1] - sts[i, 0]) / 1e3 for i in idx if sts[i, 1] > 0 and sts[i, 0] > 0]
        b_r2 = [(sts[i, 3] - sts[i, 0]) / 1e3 for i in idx if sts[i, 3] > 0 and sts[i, 0] > 0]
        # D: the dispatcher saw the header (host clock) -> the graph's first kernel saw the request (GPU timer); the
        # two clocks of one station agree to about a microsecond (G1's flag test)
        dd = [(int(sts[i, 0]) - int(seen[i])) / 1e3 for i in idx if sts[i, 0] > 0 and seen[i] > 0]
        q50 = lambda v: float(np.median(v)) if v else None      # noqa: E731
        q99 = lambda v: float(np.percentile(v, 99)) if v else None      # noqa: E731
        bstamps("")
        rec = {"connection": n_conn, "seconds": round(time.time() - t, 1), "requests": n, "launched": int(cnt[0]),
               "missing_graphs": int(cnt[1]), "launch_errors": int(cnt[2]), "abort": st[ST_ABORT],
               "header_mismatch": st[ST_MISMATCH], "picks_not_in_map": st[ST_NOTMAP], "answers_sent": st[ST_SENT],
               "proxy_posts": posts, "proxy_failed": failed, "b_shared_us_p50": q50(b_sh), "b_peer_us_p50": q50(b_pe),
               "b_req2_after_req1_us_p50": q50(b_r2), "d_us_p50": q50(dd), "d_us_p99": q99(dd),
               "b_experts_per_call": (st[5] / st[6]) if st[6] else None, "wing_calls": st[6], "snapshots": snaps,
               "wing": wing_rep}
        with open(os.path.join(a.out, "engine.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"connection {n_conn} closed: {rec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", action="store_true", help="serve A's engine (K31_DUO_SHARED) instead of a G2 plan")
    ap.add_argument("--core2", type=int, default=7, help="--engine: the dispatcher's core")
    ap.add_argument("--wing-layers", default="", help="--engine --wing: only these layers' banks (a test)")
    ap.add_argument("--plan")
    ap.add_argument("--wing", help="the wing map (wing.py): the plan mode's B experts; with --engine, B serves them")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--store", default="/hi2")
    ap.add_argument("--bind", required=True, help="this station's address on the cable")
    ap.add_argument("--port", type=int, default=18810)
    ap.add_argument("--core", type=int, default=6)
    ap.add_argument("--gid", type=int, default=-1, help="RoCE v2 GID index (default: found)")
    ap.add_argument("--dev", default="", help="RDMA device (default: the one with the --bind address)")
    ap.add_argument("--load", choices=("all", "used"), default="all")
    ap.add_argument("--accept-s", type=int, default=900)
    ap.add_argument("--wait-ms", type=int, default=20000)
    ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.engine:
        return engine_main(a)
    if not a.plan or not a.wing:
        ap.error("--plan and --wing are needed (or --engine)")
    T0 = time.time()
    rep = {"args": vars(a)}
    plan = json.load(open(os.path.join(a.plan, "plan.json")))
    L = plan["layout"]
    T = L["T"]
    reqs = np.memmap(os.path.join(a.plan, "reqs.bin"), dtype=np.uint8, mode="r").reshape(plan["n_req"], L["req_bytes"])
    wing = json.load(open(a.wing))
    layers = sorted({int(r["layer"]) for r in plan["requests"]})        # the MoE layers the plan sends
    bexp = {k: [int(e) for e in wing["layers"][str(k)]["b"]] for k in layers}
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    tc = cfgj.get("text_config", cfgj)
    global SITU
    SITU = (float(tc["activation_situ_beta"]), float(tc["activation_situ_linear_beta"]))

    # vLLM's custom ops as the served engine builds them; DeepGEMM; a world of one for MegaMoE's buffer
    from vllm.config import CompilationConfig, CompilationMode, VllmConfig, set_current_vllm_config
    ctx = set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE,
                                                                                  custom_ops=["all"])))
    ctx.__enter__()
    torch.cuda.set_device(0)
    import torch.distributed as dist
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(a.port + 1000))
    dist.init_process_group("nccl", rank=0, world_size=1)
    from vllm.utils.deep_gemm import _import_deep_gemm
    dg = _import_deep_gemm()
    if os.environ.get("PDL", "1") != "":
        dg.set_pdl(os.environ.get("PDL", "1") == "1")
    mega = importlib.import_module(dg.__name__ + ".mega")
    from vllm.model_executor.layers.activation import SituAndMul
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
    from k31_engine import w8a16
    act = SituAndMul(beta=SITU[0], linear_beta=SITU[1])
    log(f"GPU {torch.cuda.get_device_name(0)}; SiTU {SITU}; DeepGEMM pdl {dg.get_pdl()}; plan {plan['n_req']} requests, "
        f"{len(plan['seq'])} sends, T = {T}")

    # ---- the arena (registered): request slot, peer answer, shared answer; doorbells in mapped host memory
    lnk = duolink.Link(os.environ.get("DUO_LIB", "/duo"))
    P_OFF, S_OFF = 1 << 20, 2 << 20
    ARENA = 4 << 20
    peer_bytes, sh_bytes = T * X * 2, T * H * 2
    assert L["req_bytes"] <= P_OFF and peer_bytes + 16 <= S_OFF - P_OFF and sh_bytes + 16 <= ARENA - S_OFF
    arena = lnk.device_alloc(ARENA)
    assert arena % (1 << 16) == 0, "the arena must be 64 KiB aligned"
    bells_h, bells_d = lnk.host_alloc(4096)
    req_ptr = arena
    h_view = dview(arena + L["h_off"], (T, H), torch.bfloat16)
    x_view = dview(arena + L["x_off"], (T, X), torch.bfloat16)
    y_view = dview(arena + P_OFF, (T, X), torch.bfloat16)
    sh_view = dview(arena + S_OFF, (T, H), torch.bfloat16)

    # ---- weights
    t = time.time()
    shared = {}
    for k in layers:
        shared[k] = Shared(a.model, k, act, w8a16)
        if k % 16 == 0:
            torch.cuda.empty_cache()
    torch.cuda.empty_cache()
    rep["shared_s"] = round(time.time() - t, 1)
    rep["shared_marlin"] = sum(s.marlin for s in shared.values())
    log(f"shared experts of {len(shared)} layers converted in {rep['shared_s']} s ({rep['shared_marlin']} downs on "
        f"Marlin); free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")
    used = {k: set() for k in layers}
    if a.load == "used":
        for i, r in enumerate(plan["requests"]):
            ids = np.frombuffer(reqs[i, L["ids_off"]:L["ids_off"] + T * K * 4].tobytes(), dtype=np.int32)
            used[r["layer"]].update(int(e) for e in ids if e >= 0)
    from k31_engine.exactsrc import StoreRows
    layout = json.load(open(os.path.join(a.store, "layout.json")))
    need = sum(len(v) for v in bexp.values()) * 17547264
    free = torch.cuda.mem_get_info()[0]
    log(f"B's map: {sum(len(v) for v in bexp.values())} experts ({need / 2**30:.1f} GiB of rows); free "
        f"{free / 2**30:.1f} GiB")
    if need + (3 << 30) > free:
        raise RuntimeError(f"B's map needs {need / 2**30:.1f} GiB of rows and {free / 2**30:.1f} GiB is free (with a "
                           f"3 GiB margin): make the wing map smaller (wing.py --b)")
    sr = StoreRows(a.store, layout, blocks=int(os.environ.get("K31_MERGE_BLOCKS", "152")))
    banks, rowmaps, t, nbytes = {}, {}, time.time(), 0
    for k in layers:
        n = len(bexp[k])
        banks[k] = make_bank(n, f"wing.layers.{k}.experts")
        fill = bexp[k] if a.load == "all" else [e for e in bexp[k] if e in used[k]]
        rows = {e: j for j, e in enumerate(bexp[k])}
        if a.load == "all":
            nbytes += sr.write_rows(k, fill, banks[k], 0, dev)
        else:                       # only the rows the plan touches, each at its own row of the full bank
            for e in fill:
                nbytes += sr.write_rows(k, [e], banks[k], rows[e], dev)
        rm = torch.full((896,), -1, dtype=torch.int32)
        for e, j in rows.items():
            rm[e] = j
        rowmaps[k] = rm.to(dev)
        if k % 16 == 0:
            log(f"  bank of layer {k}: {n} rows; {nbytes / 2**30:.0f} GiB read so far")
    sr.close()
    rep["banks_s"], rep["banks_gib_read"] = round(time.time() - t, 1), round(nbytes / 2**30, 1)
    log(f"banks of {len(banks)} layers in {rep['banks_s']} s ({rep['banks_gib_read']} GiB of records); free "
        f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")

    # ---- MegaMoE's symmetric buffer: one base for the largest bank, a view per bank size (as the engine does)
    group = dist.group.WORLD
    sizes = sorted({len(v) for v in bexp.values()})
    base = dg.get_symm_buffer_for_mega_moe(group, sizes[-1], TMAX, K, X, I, activation="situ", mma_type="fp8xfp4")
    symm = {n: (base if n == sizes[-1] else mega.SymmBuffer(base.group, n, TMAX, K, X, I, 0, mma_type="fp8xfp4",
                                                            activation="situ", base=base)) for n in sizes}

    def peer(k, x, w, ids, y):
        sb = symm[len(bexp[k])]
        prepare_megamoe_inputs(x, w, ids, sb.x[:T], sb.x_sf[:T], sb.topk_idx[:T], sb.topk_weights[:T])
        b = banks[k]
        dg.fp8_fp4_mega_moe(y, (b.l1_weights[0], b.l1_weights[1]), (b.l2_weights[0], b.l2_weights[1]), sb,
                            fast_math=True, **b._kernel_kwargs)

    # ---- device state of the graphs
    seq_ctr = torch.zeros(1, dtype=torch.int64, device=dev)
    ids64 = torch.full((TMAX, K), -1, dtype=torch.int64, device=dev)
    w32 = torch.zeros((TMAX, K), dtype=torch.float32, device=dev)
    stamps = torch.zeros((RING, NSC), dtype=torch.int64, device=dev)
    status = torch.zeros(8, dtype=torch.int32, device=dev)

    # ---- warm-up (JIT: MegaMoE per bank size, the w8a16 / Marlin kernels, the activation quant)
    t = time.time()
    xw = torch.randn(T, X, dtype=torch.bfloat16, device=dev)
    hw = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    yw = torch.empty(T, X, dtype=torch.bfloat16, device=dev)
    done_sizes = set()
    for k in layers:
        n = len(bexp[k])
        if n in done_sizes:
            continue
        done_sizes.add(n)
        idw = torch.full((T, K), -1, dtype=torch.int64, device=dev)
        idw[:, :4] = torch.arange(T * 4, device=dev).view(T, 4) % n
        ww = torch.where(idw >= 0, torch.full((T, K), 0.25, device=dev), torch.zeros(T, K, device=dev))
        peer(k, xw, ww, idw, yw)
        peer(k, xw, torch.zeros_like(ww), torch.full_like(idw, -1), yw)        # a call with no pick
    for k in layers[:2]:
        shared[k](hw)
    torch.cuda.synchronize()
    rep["warm_s"] = round(time.time() - t, 1)
    log(f"warm-up (MegaMoE for {len(done_sizes)} bank sizes, the shared chain) {rep['warm_s']} s")

    # ---- the network: A connects; hello; link 1's queue pair; the proxy
    d1 = lnk.dev(a.dev, a.gid, a.bind)
    amr = lnk.reg_gpu(d1, arena, ARENA)
    log(f"waiting for A on {a.bind}:{a.port}")
    sock = lnk.accept(a.bind, a.port, a.accept_s)
    mine = struct.pack("<IIII QQ 4Q", DRV_MAGIC, T, L["req_bytes"], len(plan["seq"]), 0, ARENA, 0, 0, 0, 0)
    theirs = struct.unpack("<IIII QQ 4Q", lnk.swap(sock, mine))
    if theirs[0] != DRV_MAGIC or theirs[1] != T or theirs[2] != L["req_bytes"] or theirs[3] != len(plan["seq"]):
        raise RuntimeError(f"A runs another plan: {theirs[:4]}")
    a_peer_off, a_sh_off = theirs[4], theirs[5]
    q, rem = lnk.qp(d1, sock, amr)
    # the proxy reads the doorbells through their host pointers; the kernels ring them through the device pointers
    chans = [duolink.Chan(q, ctypes.pointer(amr), rem.addr, rem.rkey, bells_h + i * duolink.BELL_BYTES) for i in (0, 1)]
    proxy = lnk.proxy(chans, a.core)
    log(f"A connected: its landing region {rem.len} B (peer answers at +{a_peer_off}, shared at +{a_sh_off})")

    # ---- the graphs, one per (layer, mode) the plan uses
    dk = lnk.dk
    TMO = int(a.wait_ms) * 1000000
    seqlist = plan["seq"]
    combos = sorted({(plan["requests"][r]["layer"], plan["requests"][r]["mode"]) for r in seqlist})
    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream()
    graphs = {}
    t = time.time()

    def body(k, mode):
        s = torch.cuda.current_stream()
        sp = s.cuda_stream
        r = dk.duok_wait(sp, req_ptr, L["tr_off"], T, k, 0, 1, seq_ctr.data_ptr(), rowmaps[k].data_ptr(),
                         ids64.data_ptr(), w32.data_ptr(), stamps.data_ptr(), RING, 0, status.data_ptr(), TMO)
        assert r == 0, f"duok_wait: cuda error {r}"
        ids, w = ids64[:T], w32[:T]

        def send_peer(st):
            assert dk.duok_send(st.cuda_stream, arena + P_OFF + peer_bytes, peer_bytes, TAG_PEER, seq_ctr.data_ptr(),
                                bells_d, P_OFF, a_peer_off, None, stamps.data_ptr(), RING, 1, status.data_ptr()) == 0

        def send_shared(st):
            assert dk.duok_send(st.cuda_stream, arena + S_OFF + sh_bytes, sh_bytes, TAG_SHARED, seq_ctr.data_ptr(),
                                bells_d + duolink.BELL_BYTES, S_OFF, a_sh_off, None, stamps.data_ptr(), RING, 2,
                                status.data_ptr()) == 0
        gu = None
        if mode & M_SHARED:
            gu = shared[k].gate_up(h_view)
            dk.duok_stamp(sp, seq_ctr.data_ptr(), stamps.data_ptr(), RING, 3)
        if mode & M_CONC:
            side.wait_stream(s)
            with torch.cuda.stream(side):
                sh_view.copy_(shared[k].rest(gu))
                send_shared(side)
            peer(k, x_view, w, ids, y_view)
            send_peer(s)
            s.wait_stream(side)
            return
        if mode & M_PEER:
            peer(k, x_view, w, ids, y_view)
            send_peer(s)
        if mode & M_SHARED:
            sh_view.copy_(shared[k].rest(gu))
            send_shared(s)

    cap = torch.cuda.Stream()
    for k, mode in combos:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=cap):
            body(k, mode)
        graphs[(k, mode)] = g
    rep["graphs"], rep["graphs_s"] = len(graphs), round(time.time() - t, 1)
    log(f"{len(graphs)} graphs captured in {rep['graphs_s']} s; free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB")

    # ---- serve: tell A, then enqueue the whole sequence; each graph waits on the GPU for its request
    rep["start_s"] = round(time.time() - T0, 1)
    lnk.swap(sock, struct.pack("<i", 1))
    run = torch.cuda.Stream()
    t = time.time()
    with torch.cuda.stream(run):
        for r in seqlist:
            rq = plan["requests"][r]
            graphs[(rq["layer"], rq["mode"])].replay()
    log(f"{len(seqlist)} sends enqueued in {time.time() - t:.2f} s; serving")
    run.synchronize()
    rep["serve_s"] = round(time.time() - t, 1)
    fin = struct.unpack("<ii", lnk.swap(sock, struct.pack("<ii", int(status[ST_SENT].item()), 0)))
    st = [int(v) for v in status.cpu()]
    rep["status"] = {"abort": st[ST_ABORT], "header_mismatch": st[ST_MISMATCH], "picks_not_in_map": st[ST_NOTMAP],
                     "waits": st[ST_WAITS], "answers_sent": st[ST_SENT]}
    rep["proxy_posts"] = int(lnk.lk.duo_proxy_posts(proxy))
    rep["proxy_failed"] = int(lnk.lk.duo_proxy_failed(proxy))
    lnk.lk.duo_proxy_stop(proxy)
    rep["a_done"], rep["a_timeouts"] = fin
    sts = stamps.cpu().numpy()
    n = len(seqlist)
    np.save(os.path.join(a.out, "stamps.npy"), np.stack([sts[(k + 1) % RING][:4] for k in range(n)]))
    log(f"served {n} sends in {rep['serve_s']} s: status {rep['status']}; proxy posts {rep['proxy_posts']} "
        f"(failed {rep['proxy_failed']}); A answered {fin[0]}, timeouts {fin[1]}")

    # ---- references: every request of the plan, eagerly, from the plan's inputs
    if not a.no_refs:
        t = time.time()
        rp = np.memmap(os.path.join(a.out, "refs_peer.bin"), dtype=np.uint8, mode="w+",
                       shape=(plan["n_req"], peer_bytes))
        rs = np.memmap(os.path.join(a.out, "refs_shared.bin"), dtype=np.uint8, mode="w+",
                       shape=(plan["n_req"], sh_bytes))
        for i, rq in enumerate(plan["requests"]):
            k, mode = rq["layer"], rq["mode"]
            b = torch.from_numpy(np.array(reqs[i])).to(dev)
            ids = b[L["ids_off"]:L["ids_off"] + T * K * 4].view(torch.int32).view(T, K).long()
            w = b[L["w_off"]:L["w_off"] + T * K * 4].view(torch.float32).view(T, K)
            rows = torch.where(ids >= 0, rowmaps[k][ids.clamp_min(0)].long(), torch.full_like(ids, -1))
            w = torch.where(rows >= 0, w, torch.zeros_like(w))
            if mode & M_PEER:
                x = b[L["x_off"]:L["tr_off"]].view(torch.bfloat16).view(T, X).contiguous()
                y = torch.empty(T, X, dtype=torch.bfloat16, device=dev)
                peer(k, x, w.contiguous(), rows.contiguous(), y)
                rp[i] = y.view(torch.uint8).view(-1).cpu().numpy()
            if mode & M_SHARED:
                h = b[L["h_off"]:L["x_off"]].view(torch.bfloat16).view(T, H).contiguous()
                rs[i] = shared[k](h).view(torch.uint8).view(-1).cpu().numpy()
        rp.flush()
        rs.flush()
        rep["refs_s"] = round(time.time() - t, 1)
        log(f"references of {plan['n_req']} requests in {rep['refs_s']} s")
    free, total = torch.cuda.mem_get_info()
    rep["gpu_free_gib"], rep["gpu_total_gib"] = round(free / 2**30, 2), round(total / 2**30, 2)
    json.dump(rep, open(os.path.join(a.out, "svc.json"), "w"), indent=1)
    ok = not rep["status"]["abort"] and not rep["status"]["header_mismatch"] and not rep["proxy_failed"] and not fin[1]
    log("DONE" if ok else "FAILED (see svc.json)")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
