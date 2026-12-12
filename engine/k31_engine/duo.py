"""The DerpK31Duo test switches (refused on port 8113): this engine (A, the home station) gives work to B's service on
the other station (duo/bsvc.py --engine, at K31_DUO_PEER=host:port).

K31_DUO_SHARED=1: decode-size MoE calls of T rows (K31_DUO_TS, default 5,10,15,20) send the shared experts' input h to B
and take its rows back instead of running the shared chain here. B computes it with the same weights and kernels (the
fast profile's formats), so the rows are the same bits as the local chain's.

K31_DUO_WING=1 (implies K31_DUO_SHARED): the wing. The experts of B's map (K31_DUO_PMAP, the wing map of duo/wing.py:
per layer the experts ranked after this station's resident ones) are computed by B, exactly, for the calls of A's
one-call decode path (at most 8 rows, the band and the finish on their side stream: one conversation). Request 1 (h)
leaves as soon as h is final, beside the router (B's graph starts on its gate projection); request 2 follows the
latent down-projection with the latent rows and B's picks, which its kernel chooses once (B's map, the per-row rank
caps of K31_DUO_PEER_ROWS / K31_RES_ROWS) into a pick list that A's mean sum skips and the fold reads. B answers the
peer rows (after its MegaMoE) and the shared rows (after SiTU + down). The fold (duok_fold, on the finish's stream
before the band finish) waits for B's rows exactly and adds them to the call's mean sum, which the finish adds to
MegaMoE's output in its one rounding: the output is a function of the inputs, not of timing. Past the liveness limit
(K31_DUO_LIVENESS_MS, 5) B counts as down: the call takes its picks' mean and the miss is counted (inexact; reported).
The main stream waits for the shared rows after the routed norm and up-projection and then adds them (K31_DUO_JOIN=
late, the default; the bits of the transform's own add), so the norm and the GEMV run while they are in flight. Calls
of other shapes run as K31_DUO_SHARED (their B-map picks then take the mean, as any expert without a row here would).

Transport (duo/duolink.h, built in build/duo and mounted at /duo by k31.sh): at start-up the engine connects over
TCP, registers a 6 MiB GPU arena (two send slots, 8 landing slots of 512 KiB) as dma-buf, connects one RC queue pair on
the first cable (the RDMA port that reaches K31_DUO_PEER, or K31_DUO_DEV / K31_DUO_GID) and starts the proxy thread (K31_DUO_CORE, default 47). Per call, on the side stream the shared
experts already run on: duok_req_shared copies h into the first send slot behind a 64-byte header and rings two
doorbells (the request into B's first request slot, the header into B's mailbox ring, which B's dispatcher watches);
a wing call then waits for the latent rows and duok_req_peer sends the second request. The main stream waits for B's
shared rows where it reads them, at the join (duok_ans_wait spins until they are in the call's landing slot: 8 slots in
turn, a slot reused 8 calls later, when its rows have long been read); nothing spins beside MegaMoE, which wants every
SM. Each call's kernels read its seq from its slot's cell (k_req_shared writes it), not from the counter. Calls of other
sizes (the prompt path's chunks) run the local chain.

Stamps per request (device ring, K31_DUO_DUMP=PATH in the flags file writes them): request sent (its doorbells
rung), the shared rows' wait ended (at the join: later than the join stamp when main waited for them), the main stream
at the join, the fold's wait (ns, top bit on a miss). Each dump ends with K31_DUO_PINGS (32) armed clock pings (see
ping); with K31_DUO_DUMP_STEPS = N a first burst runs N steps earlier and the dump holds the requests in between.
A timeout (K31_DUO_TIMEOUT_MS, default 500) leaves stale rows and is counted: outputs are then wrong, and the dump
says so."""
import json
import os
import struct
import sys
import time

import torch

WING = os.environ.get("K31_DUO_WING", "0") == "1"
SHARED = WING or os.environ.get("K31_DUO_SHARED", "0") == "1"
PEER = os.environ.get("K31_DUO_PEER", "")
TS = {int(v) for v in os.environ.get("K31_DUO_TS", "5,10,15,20").split(",") if v}
CORE = int(os.environ.get("K31_DUO_CORE", "47"))
TIMEOUT_MS = int(os.environ.get("K31_DUO_TIMEOUT_MS", "500"))
# the fold waits for B's rows exactly (outputs do not depend on timing); past this liveness limit B is taken for
# down: the call takes its picks' mean and the miss is counted (an error the dump and the log report)
LIVENESS_MS = float(os.environ.get("K31_DUO_LIVENESS_MS", "5"))
# where the main stream waits for B's shared rows: "late" (default) after the routed norm and up-projection, then the
# add (the bits of the add in the transform's epilogue: w8i.py's addto); "early": before the transform, as before
JOIN = os.environ.get("K31_DUO_JOIN", "late")
# K31_DUO_PEER_FIRST=1: B's wing graphs run MegaMoE as soon as request 2 lands and the shared gate projection after the
# peer answer (G4's B ran the gate projection first: MegaMoE waited for it, ~23 us after request 1)
PEER_FIRST = os.environ.get("K31_DUO_PEER_FIRST", "0") == "1"
PMAP = os.environ.get("K31_DUO_PMAP", "")
# per-row rank caps for B's picks (rows-a, rows-c: row t of a call sends B its picks of rank < cap[t]; the others take
# the mean as A's capped resident picks do): K31_DUO_PEER_ROWS, else the engine's own K31_RES_ROWS
ROWCAPS = [int(v) for v in os.environ.get("K31_DUO_PEER_ROWS", os.environ.get("K31_RES_ROWS", "")).split(",") if v]
GID = int(os.environ.get("K31_DUO_GID", "") or -1)
H, X = 7168, 3584
SEND1, SEND2 = 0, 512 << 10      # the first request (header, h), the second (header, picks, latent rows)
LAND, SLOT, NSLOT = 1 << 20, 512 << 10, 8
PEER_PART = 144 << 10            # in a wing call's landing slot: the peer rows at +0, the shared rows here
ARENA = 6 << 20
RING = 1 << 16
NSC = 8                          # stamp columns per request (duok.cu)
MAGIC = 0xd0a5e302
M_PING, M_SHARED, M_WING = 1, 2, 3
# clock pings before each dump (and, with K31_DUO_DUMP_STEPS = N > 0, a first burst N steps before it: the dump then
# holds the requests between the two bursts, and the clock map is interpolated between them)
NPINGS = int(os.environ.get("K31_DUO_PINGS", "32"))
PING_US = float(os.environ.get("K31_DUO_PING_US", "100"))
DUMP_STEPS = int(os.environ.get("K31_DUO_DUMP_STEPS", "0"))
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_D: dict = {"duo": None}


class _Arr:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def _view(ptr: int, rows: int) -> torch.Tensor:
    return torch.as_tensor(_Arr(ptr, rows * H * 2), device="cuda").view(torch.bfloat16).view(rows, H)


class Duo:
    def __init__(self, dev):
        sys.path.insert(0, "/duo-src")
        import duolink
        self.lnk = lnk = duolink.Link("/duo")
        self.dk = lnk.dk
        self.arena = lnk.device_alloc(ARENA)
        if self.arena % (1 << 16):
            raise RuntimeError("K31_DUO_SHARED: the arena is not 64 KiB aligned")
        self.bells_h, self.bells_d = lnk.host_alloc(4096)
        self.pmap = {}
        if WING:
            if not PMAP:
                raise RuntimeError("K31_DUO_WING needs K31_DUO_PMAP (the wing map: duo/wing.py's JSON)")
            wing = json.load(open(PMAP))
            for k, v in wing["layers"].items():
                m = torch.full((896,), -1, dtype=torch.int32)
                for j, e in enumerate(v["b"]):
                    m[int(e)] = j
                self.pmap[int(k)] = m.to(dev)
            self.wing_experts = sum(len(v["b"]) for v in wing["layers"].values())
        if not PEER:
            raise RuntimeError("K31_DUO_SHARED / K31_DUO_WING need K31_DUO_PEER=host:port (duo/bsvc.py --engine)")
        self.d1 = lnk.dev(os.environ.get("K31_DUO_DEV", ""), GID, PEER.rsplit(":", 1)[0])
        self.mr = lnk.reg_gpu(self.d1, self.arena, ARENA)
        host, port = PEER.rsplit(":", 1)
        t0 = time.time()
        self.sock = lnk.check(lnk.lk.duo_tcp_connect(host.encode(), int(port), 120), f"connect to B at {PEER}")
        tsl = sorted(TS)[:8] + [0] * (8 - min(8, len(TS)))
        mine = struct.pack("<IIII QQ 8I", MAGIC, NSLOT, SLOT, LAND, 1 if PEER_FIRST else 0, 1 if WING else 0, *tsl)
        theirs = struct.unpack("<IIII QQ 8I", lnk.swap(self.sock, mine))
        if theirs[0] != MAGIC:
            raise RuntimeError(f"K31_DUO_SHARED: {PEER} is not B's service (another version?)")
        self.mbox_slots, self.mbox_rkey, self.req2_off, self.mbox_addr = theirs[1], theirs[2], theirs[3], theirs[4]
        self.b_pings = theirs[6] == 1                # B has the ping graph (armed clock pings)
        if WING and not theirs[5]:
            raise RuntimeError(f"K31_DUO_WING: B at {PEER} serves no wing map (start it with --wing)")
        self.q, self.rem = lnk.qp(self.d1, self.sock, self.mr)
        P = duolink.ctypes.pointer(self.mr)
        chans = [duolink.Chan(self.q, P, self.rem.addr, self.rem.rkey, self.bells_h),
                 duolink.Chan(self.q, P, self.mbox_addr, self.mbox_rkey, self.bells_h + duolink.BELL_BYTES),
                 duolink.Chan(self.q, P, self.rem.addr, self.rem.rkey, self.bells_h + 2 * duolink.BELL_BYTES)]
        self.proxy = lnk.proxy(chans, CORE)
        if struct.unpack("<i", lnk.swap(self.sock, struct.pack("<i", 1)))[0] != 1:   # B's proxy and dispatcher run
            raise RuntimeError(f"K31_DUO_SHARED: B at {PEER} is not ready")
        self.seq = torch.zeros(1, dtype=torch.int64, device=dev)
        # per landing slot, the seq of the call that uses it (k_req_shared writes it): the call's later kernels read
        # their seq there (a later call's request may have moved the counter on by then: a joint batch's chunks)
        self.want = torch.zeros(NSLOT, dtype=torch.int64, device=dev)
        self.unwaited = []                           # calls whose shared rows no stream waits for yet (host order)
        self.ping_h = self.ping_stream = None
        self.snaps = 0
        self.bracket = None
        self.stamps = torch.zeros((RING, NSC), dtype=torch.int64, device=dev)
        self.status = torch.zeros(8, dtype=torch.int32, device=dev)
        self.calls = 0
        self.wing_calls = 0
        self.pending = {}
        self.dumped = ""
        # B's pick list per landing slot (k_req_peer writes it; the mean sum and the fold read it after its event)
        self.sel = torch.full((NSLOT, 8, 16), -1, dtype=torch.int32, device=dev)
        caps = [ROWCAPS[min(t, len(ROWCAPS) - 1)] for t in range(8)] if ROWCAPS else [16] * 8
        self.caps_dev = torch.tensor(caps, dtype=torch.int32, device=dev)
        _LOG(f"K31_DUO_SHARED (test only): the shared experts of decode calls of {sorted(TS)} rows run on B at {PEER} "
             f"(link 1, mailbox of {self.mbox_slots} slots); connected in {time.time() - t0:.1f} s; proxy on core "
             f"{CORE}"
             + (f"; K31_DUO_WING: B computes the {self.wing_experts} experts of {PMAP} in calls of up to 8 rows, "
                f"row caps {ROWCAPS or 'none'}, an exact wait (liveness limit {LIVENESS_MS:g} ms)" if WING else "")
             + f"; the shared rows joined {JOIN}" + ("; B's peer answer first" if PEER_FIRST else ""))

    def begin(self, moe, h: torch.Tensor, wing: bool):
        """Request 1 on the current (side) stream, as soon as h is final: header + h into B's first request slot, the
        header into its mailbox (mode 3 for a wing call: B's graph starts on its gate projection and then waits for
        request 2). Returns the call's state, or None for a call B does not take (the local chain runs)."""
        T = h.shape[0]
        if T not in TS or h.dtype != torch.bfloat16 or not h.is_contiguous() or h.shape[1] != H:
            return None
        layer = moe.experts._k31.idx
        return self._req(h, layer, bool(wing) and WING and layer in self.pmap and T <= 8)

    def _req(self, h: torch.Tensor, layer: int, wing: bool, ping: bool = False):
        # Calls whose shared rows nobody waits for yet (the chunks of a joint batch: their joins come after all their
        # requests): wait for them here first, on this stream, as every call did before the wait moved to the join.
        # The send slots and the doorbells hold one request at a time: B's answer proves it has the request.
        for c0 in list(self.unwaited):
            self.wait_shared(c0)
        T = 0 if ping else h.shape[0]                # (a ping: the header and the trailer only; B answers a trailer)
        k = self.calls % NSLOT
        self.calls += 1
        sp = torch.cuda.current_stream().cuda_stream
        c = {"k": k, "T": T, "layer": layer, "wing": wing, "want": self.want.data_ptr() + 8 * k}
        mode = M_PING if ping else (M_WING if wing else M_SHARED)
        r = self.dk.duok_req_shared(sp, h.data_ptr(), T, layer, mode, self.seq.data_ptr(), self.arena + SEND1,
                                    k * SLOT, self.bells_d, self.mbox_slots, self.stamps.data_ptr(), RING,
                                    self.status.data_ptr(), c["want"], int(PING_US * 1000) if ping else 0)
        if r:
            raise RuntimeError(f"K31_DUO_SHARED: launch failed (cuda error {r})")
        c["land"] = self.arena + LAND + k * SLOT + (PEER_PART if wing else 0)
        self.unwaited.append(c)
        return c

    def peer(self, c, x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor, ev=None, row_map=None,
             band_map=None) -> None:
        """Request 2 of a wing call (same seq), on the side stream: the latent rows (after their event) and B's picks,
        chosen once in the kernel (map, row caps; with row_map / band_map, this station's live maps of the layer, not
        an expert it holds right now: the residency may have promoted or fed one of B's) into this slot's pick list;
        an event after it for the mean sum and the fold. The caller's _forward takes the call and folds B's rows."""
        s = torch.cuda.current_stream()
        if ev is not None:
            s.wait_event(ev)                         # the latent rows (the latent down on vLLM's aux stream)
        x = x.contiguous()
        w = w.float().contiguous()
        ids = ids.contiguous()
        k, T, layer = c["k"], c["T"], c["layer"]
        r = self.dk.duok_req_peer(s.cuda_stream, x.data_ptr(), T, layer, c["want"], self.arena + SEND2,
                                  SEND2, self.req2_off, k * SLOT, ids.data_ptr(), int(ids.dtype == torch.int64),
                                  w.data_ptr(), self.pmap[layer].data_ptr(), self.caps_dev.data_ptr(),
                                  self.sel[k].data_ptr(), self.bells_d + 2 * 64, self.status.data_ptr(),
                                  self.stamps.data_ptr(), RING, row_map.data_ptr() if row_map is not None else None,
                                  band_map.data_ptr() if band_map is not None else None)
        if r:
            raise RuntimeError(f"K31_DUO_WING: launch failed (cuda error {r})")
        c["ev"] = torch.cuda.Event()
        c["ev"].record(s)
        c["keep"] = (x, w, ids)                      # alive until the fold (inside a graph: the capture's)
        self.pending[layer] = c
        self.wing_calls += 1

    def answer(self, c) -> torch.Tensor:
        """The call's shared rows (a view of the landing slot: a wing call's shared rows sit after its peer rows). Not
        ready until wait_shared(c) has run on the stream that reads them. (The wait used to spin on the side stream
        from the request on, beside A's MegaMoE: it held one SM, and MegaMoE, which wants them all, took 92 us
        instead of 51 in G3's s1.)"""
        return _view(c["land"], c["T"])

    def wait_shared(self, c) -> None:
        """On the stream that reads the shared rows, where it reads them (the main stream at the join): spin until
        B's shared rows of this call have landed (they usually have)."""
        r = self.dk.duok_ans_wait(torch.cuda.current_stream().cuda_stream, c["land"] + c["T"] * H * 2, c["want"],
                                  self.status.data_ptr(), TIMEOUT_MS * 1000000, self.stamps.data_ptr(), RING)
        if r:
            raise RuntimeError(f"K31_DUO_SHARED: launch failed (cuda error {r})")
        if c in self.unwaited:
            self.unwaited.remove(c)

    def request(self, moe, h: torch.Tensor, routed=None):
        """begin + peer + answer + wait_shared on the current stream (the tests' form): returns the shared rows or
        None."""
        c = self.begin(moe, h, routed is not None)
        if c is None:
            return None
        if c["wing"]:
            x, w, ids, ev = routed
            self.peer(c, x, w, ids, ev)
        out = self.answer(c)
        self.wait_shared(c)
        return out

    def take(self, layer: int, T: int):
        """The wing call of this layer that the fold must finish (popped), or None."""
        c = self.pending.get(layer)
        if c is None or c["T"] != T:
            return None
        del self.pending[layer]
        return c

    def picks(self, c) -> torch.Tensor:
        """int32 [T, 16]: the call's B picks (the expert, or -1), as k_req_peer chose them; read it on a stream that
        waited for c["ev"]. As cut_mean_pre's pids it keeps those picks out of the mean sum."""
        return self.sel[c["k"]][:c["T"]]

    def fold(self, c, msum: torch.Tensor, mean: torch.Tensor, w: torch.Tensor) -> None:
        """On the finish's stream (which waited for c["ev"]), before the band finish: B's peer rows into msum [T, 3584]
        float32, waiting exactly; past the liveness limit the call's B picks' mean instead (counted). w: the call's
        weights as the plan has them."""
        k, T = c["k"], c["T"]
        assert msum.dtype == torch.float32 and msum.is_contiguous() and mean.dtype == torch.bfloat16
        w = w.float().contiguous()
        r = self.dk.duok_fold(torch.cuda.current_stream().cuda_stream, self.arena + LAND + k * SLOT, T,
                              c["want"], int(LIVENESS_MS * 1e6), msum.data_ptr(), self.picks(c).data_ptr(),
                              0, w.data_ptr(), self.pmap[c["layer"]].data_ptr(), mean.data_ptr(),
                              self.stamps.data_ptr(), RING, self.status.data_ptr())
        if r:
            raise RuntimeError(f"K31_DUO_WING: fold launch failed (cuda error {r})")

    def stamp_join(self, c) -> None:
        """Column 2 of the call's stamps on the current stream: the main stream reached the join."""
        self.dk.duok_stamp(torch.cuda.current_stream().cuda_stream, c["want"], self.stamps.data_ptr(), RING, 2)

    def ping(self, n: int = 32) -> list:
        """Clock pings between steps (the GPU drained first). An armed ping: its 64-byte header goes to B's mailbox
        first (B's dispatcher starts the ping graph: a wait and a 16-byte answer), the request itself PING_US later,
        when B's kernel is already waiting, so B's stamp is its arrival; A's wait, launched right after, stamps the
        answer's. Four GPU-timer stamps per ping: offset = ((B saw - A sent) - (A saw - B sent)) / 2 over the
        shortest round trips (duo/clockmap.py; the GPU timers and the host clocks disagree by seconds and drift by
        tens of ppm: only GPU stamps compare). A's header stamp and B's dispatcher's host time for it map B's host
        clock as well. Returns the pings' seqs."""
        if not self.b_pings or n <= 0:
            return []
        dev = self.seq.device
        if self.ping_h is None:
            self.ping_h = torch.zeros((1, H), dtype=torch.bfloat16, device=dev)
            self.ping_stream = torch.cuda.Stream(device=dev)
        torch.cuda.synchronize()
        seqs = []
        with torch.cuda.stream(self.ping_stream):
            for _ in range(n):
                c = self._req(self.ping_h, 0, False, ping=True)
                self.wait_shared(c)
                self.ping_stream.synchronize()
                seqs.append(int(self.want[c["k"]].item()))
        return seqs

    def maybe_dump(self) -> None:
        """Between steps: K31_DUO_DUMP=PATH (a new path) dumps; with K31_DUO_DUMP_STEPS = N, a first ping burst now
        and the dump N steps later (the requests between the two bursts)."""
        if self.bracket is not None:
            self.bracket["left"] -= 1
            if self.bracket["left"] <= 0:
                b, self.bracket = self.bracket, None
                self.dump(b["path"], b["pings"], b["seq0"])
            return
        from . import flags
        p = flags.get("K31_DUO_DUMP", "")
        if not p or p == self.dumped:
            return
        self.dumped = p
        if DUMP_STEPS > 0:
            torch.cuda.synchronize()
            pings0 = self.ping(NPINGS)
            self.bracket = {"path": p, "pings": pings0, "seq0": int(self.seq.item()) + 1 - len(pings0),
                            "left": DUMP_STEPS}
            return
        self.dump(p)

    def dump(self, p: str, pings0=(), seq0=None) -> None:
        """The stamps to p (JSON): the requests since seq0 (the first ping burst's first), else the last RING, and a
        burst of NPINGS clock pings at the end; then B is asked for its stamps of the same moment (one byte on the
        TCP connection: B writes b-stamps-<connection>-<snapshot>.npy; its ring would have wrapped by the end)."""
        torch.cuda.synchronize()
        pings = self.ping(NPINGS)
        n = int(self.seq.item())
        st = self.stamps.cpu()
        lo = max(1, n - RING + 1, seq0 or 1)
        rows = [st[i % RING].tolist() for i in range(lo, n + 1)]
        stat = [int(v) for v in self.status.cpu()]
        json.dump({"requests": n, "timeouts": stat[0], "answers_seen": stat[3], "sent": stat[4],
                   "fold_misses": stat[1], "folds": stat[2], "peer_picks_sent": stat[5], "wing": WING,
                   "liveness_ms": LIVENESS_MS, "join": JOIN, "row_caps": ROWCAPS, "peer_first": PEER_FIRST,
                   "residency": {k: os.environ.get(k, "") for k in ("K31_PROMOTE", "K31_BANK_PROMOTE", "K31_BAND_FEED")},
                   "proxy_posts": int(self.lnk.lk.duo_proxy_posts(self.proxy)),
                   "proxy_failed": int(self.lnk.lk.duo_proxy_failed(self.proxy)), "pings": list(pings0) + pings,
                   "ping_bursts": ([list(pings0)] if pings0 else []) + [pings], "ping_us": PING_US,
                   "stamp_cols": ["request sent (doorbells rung)", "shared rows' wait ended", "main at the join",
                                  "fold waited ns (bit 63: miss); a ping: its header's doorbell", "request 2 sent",
                                  "the fold began", "", ""],
                   "b_snapshot": self.snaps + 1, "first": lo,
                   "stamps": rows}, open(p, "w"))
        self.snaps += 1
        os.write(self.sock, b"S")
        _LOG(f"K31_DUO_SHARED: {n} requests, {stat[0]} timeouts" +
             (f", {stat[2]} folds, {stat[1]} past the liveness limit (outputs inexact)" if WING else "") +
             f"; stamps of {len(rows)} requests and {len(pings0) + len(pings)} clock pings written to {p}")


def select_ref(pmap: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, caps=None, row_map=None,
               band_map=None) -> torch.Tensor:
    """The pick selection of k_req_peer in torch (tests): ids [T, 16] with -1 except the picks of B's map's experts
    that this station does not hold (row_map / band_map >= 0) and whose rank in their row (by weight, ties to the lower
    position, as unitk ranks) is under caps[row]."""
    e = ids.clamp_min(0).long()
    m = (ids >= 0) & (pmap[e] >= 0)
    if row_map is not None:
        m = m & (row_map[e] < 0)
    if band_map is not None:
        m = m & (band_map[e] < 0)
    if caps:
        T, K = ids.shape
        wv = torch.where(ids >= 0, w.float(), torch.full_like(w, float("-inf"), dtype=torch.float32))
        kk = torch.arange(K, device=ids.device)
        beats = (wv[:, None, :] > wv[:, :, None]) | ((wv[:, None, :] == wv[:, :, None]) &
                                                     (kk[None, None, :] < kk[None, :, None]))
        rank = beats.sum(-1)
        cap = torch.tensor([caps[min(t, len(caps) - 1)] for t in range(T)], device=ids.device)
        m = m & (rank < cap[:, None])
    return torch.where(m, ids, torch.full_like(ids, -1)).contiguous()


def setup(dev) -> None:
    if SHARED and _D["duo"] is None:
        _D["duo"] = Duo(dev)


def get():
    return _D["duo"]
