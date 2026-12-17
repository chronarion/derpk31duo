"""The prompt rows' crossing in the engine (K31_PROMPT_ROWS_SPLIT, docs/prompt-rows.md): the lockstep's registered
region for it, one ring channel per cable, and the calls of duo/ycx.cu (libycx.so). prows.py decides what crosses;
this module moves bytes.

The region (registered on both cables, as the lockstep's other regions):
  Y[0], Y[1]      [K31_LS_TBIG, 7168] BF16 each: a split layer's attention output, both stations' rows at their own
                  offsets (layer L uses Y[L % 2]); a station's rows go to the same offsets of the peer's Y[L % 2]
  M1 send / land  one KDA state (the first station's state at the second station's first row, prows.py)
  M2 send / land  one KDA state and one convolution window (the piece's last state, back to the first station)
  records         flag records [2 parities][24 slots][64 B], sources and landing slots (Y blocks 0-15, M1 16, M2 17)

A block or message is: its checksum words into its record (k_y_sum), then one ring of two descriptors (the bytes, the
record) on channel slot % cables; the receiver waits for the records (k_y_wait), then sums what landed and compares
(k_y_sum, check): status [1] counts a wrong landing as the lockstep counts a desync of the MoE inputs. Keys carry the
lockstep's forward counter and the layer's tag, so a record from an earlier forward or layer never matches.
"""
import ctypes
import os
import struct
import sys

import torch

V, U32, U64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
LIB = os.environ.get("K31_YCX_LIB", "/duo/libycx.so")
HID = 7168
ROWB = HID * 2
Y_MAXB = 24                         # duo/ycx.cu Y_MAXB
Y_FLAG_STRIDE = 64                  # duo/ycx.cu Y_FLAG_STRIDE
MAX_RANKS = 8
M1, M2 = 16, 17                     # the messages' record slots
RING_K = 64                         # descriptors a channel's ring holds (a block or message takes two)
MAGIC = 0x59524F57                  # "YROW" (N = 2 wire-compatible handshake)
MAGIC_N = 0x52585232                # "RXR2" (N > 2 rank-permutation handshake)
_HS_N_FMT = "<IIIIQQQQI"            # magic, me, n_ranks, expected_peer_rank, tbig, kda_state, kda_conv, y_region,
                                    # prows.rules_word() (the K31_PROMPT_ROWS_* settings' checksum, as at N = 2)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_TS = {torch.bfloat16: "<i2", torch.float16: "<f2", torch.float32: "<f4", torch.int64: "<i8", torch.int32: "<i4",
       torch.uint8: "|u1"}


def _al(n: int) -> int:
    return (int(n) + 65535) >> 16 << 16


def fland_bytes(n_ranks: int, ymax: int = Y_MAXB, fstride: int = Y_FLAG_STRIDE) -> int:
    """Raw bytes of the per-rank flag landing array fland[n_ranks][2][ymax][fstride]."""
    nr = int(n_ranks)
    if not 2 <= nr <= MAX_RANKS:
        raise ValueError(f"rowsx.fland_bytes: n_ranks={nr} out of range 2..{MAX_RANKS}")
    return nr * 2 * int(ymax) * int(fstride)


def fland_offset(fland_base: int, rank: int, parity: int, block: int, n_ranks: int = 2, ymax: int = Y_MAXB,
                 fstride: int = Y_FLAG_STRIDE) -> int:
    """Byte offset of sender `rank`'s flag record for (parity, block) inside `fland`.
    For N = 2, preserves the legacy single-peer layout `fland_base + (pr * ymax + block) * fstride` when used
    with legacy 2-station send/wait, while N-way rank-indexed layout uses `(rank * 2 * ymax + pr * ymax + block) * fstride`."""
    r, nr, pr, b = int(rank), int(n_ranks), int(parity) & 1, int(block)
    if not 2 <= nr <= MAX_RANKS or not 0 <= r < nr or not 0 <= b < int(ymax):
        raise ValueError(f"rowsx.fland_offset: invalid (rank={r}, n_ranks={nr}, block={b}, ymax={ymax})")
    return int(fland_base) + (r * 2 * int(ymax) + pr * int(ymax) + b) * int(fstride)


def _pack_rx_handshake_n(me: int, n_ranks: int, expected_peer_rank: int, tbig: int, kda_state: int, kda_conv: int,
                         y_region: int, rules: int = 0) -> bytes:
    return struct.pack(_HS_N_FMT, MAGIC_N, int(me), int(n_ranks), int(expected_peer_rank), int(tbig), int(kda_state),
                       int(kda_conv), int(y_region), int(rules))


def _validate_rx_handshakes_n(me: int, n_ranks: int, expected_cfg: tuple, peer_ranks: list, raw_by_peer: list,
                              loop: bool = False, rules: int = 0) -> None:
    """Validate all P = n_ranks - 1 RXR2 handshakes: exact config match (magic, n_ranks, tbig, kda_state, kda_conv,
    y_region), pairwise rank agreement, and full rank permutation."""
    if len(peer_ranks) != n_ranks - 1 or len(raw_by_peer) != n_ranks - 1:
        raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: expected {n_ranks - 1} handshakes, got {len(raw_by_peer)}")
    need_len = struct.calcsize(_HS_N_FMT)
    seen_me = []
    for p, (exp_peer, raw) in enumerate(zip(peer_ranks, raw_by_peer)):
        if len(raw) != need_len:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: peer rank {exp_peer} sent {len(raw)} handshake bytes "
                               f"(expected {need_len})")
        th_magic, th_me, th_nr, th_exp, th_tbig, th_ks, th_kc, th_reg, th_rules = struct.unpack(_HS_N_FMT, raw)
        got_cfg = (th_magic, th_nr, th_tbig, th_ks, th_kc, th_reg)
        if got_cfg != expected_cfg:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: peer rank {exp_peer} configuration {got_cfg} != ours "
                               f"{expected_cfg} (magic, n_ranks, tbig, kda_state, kda_conv, y_region)")
        if th_rules != int(rules):
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: peer rank {exp_peer}'s settings checksum {th_rules:08x} is not "
                               f"this station's {int(rules):08x} (every K31_PROMPT_ROWS_* setting must be alike)")
        if not loop:
            if th_me != exp_peer:
                raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: rank mismatch on peer slot {p}: expected peer rank "
                                   f"{exp_peer}, peer identified as rank {th_me}")
            if th_exp != me:
                raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: peer rank {exp_peer} expected rank {th_exp}, "
                                   f"but this station is rank {me}")
        seen_me.append(th_me)
    if not loop:
        want_set = set(range(n_ranks)) - {me}
        if len(set(seen_me)) != len(seen_me) or set(seen_me) != want_set:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: invalid peer rank permutation {seen_me} for rank {me} "
                               f"(expected {sorted(want_set)})")


class _Arr:
    """A CUDA array interface over raw device memory (torch.as_tensor wraps it without a copy)."""

    def __init__(self, ptr: int, shape, typestr: str):
        self.__cuda_array_interface__ = {"shape": tuple(int(s) for s in shape), "typestr": typestr,
                                         "data": (int(ptr), False), "version": 2, "strides": None}


def lib():
    so = ctypes.CDLL(LIB)
    ymax = so.ycx_max_blocks()

    class YRing(ctypes.Structure):
        _fields_ = [("bells", V), ("ringst", V), ("flag_src", V), ("stamps", V), ("status", V), ("seq_ctr", V),
                    ("timeout_ns", U64), ("key_base", U64), ("bell_stride", U32), ("ring_k", U32), ("nchan", U32),
                    ("b0", U32), ("b1", U32), ("tag", U32), ("len", U32 * ymax), ("src_off", U32 * ymax),
                    ("dst_off", U64 * ymax), ("flag_src_off", U32 * ymax), ("flag_dst_off", U64 * ymax)]

    class YSum(ctypes.Structure):
        _fields_ = [("base", V), ("recs", V), ("part", V), ("cnt", V), ("status", V), ("seq_ctr", V), ("key_base", U64),
                    ("nb", U32), ("check", U32), ("tag", U32), ("mtag", U32), ("blk", U32 * ymax), ("off", U64 * ymax),
                    ("len", U64 * ymax)]

    if so.ycx_ring_size() != ctypes.sizeof(YRing) or so.ycx_sum_size() != ctypes.sizeof(YSum):
        raise RuntimeError(f"{LIB}: its structures take {so.ycx_ring_size()} / {so.ycx_sum_size()} bytes, this module's "
                           f"{ctypes.sizeof(YRing)} / {ctypes.sizeof(YSum)}: rebuild it (duo/build.sh)")
    so.ycx_ring.argtypes = [V, ctypes.POINTER(YRing)]
    so.ycx_sum.argtypes = [V, ctypes.POINTER(YSum)]
    so.ycx_wait.argtypes = [V, V, U32, U32, V, U32, ctypes.c_ulonglong, ctypes.c_ulonglong, V, V]
    for f in ("ycx_ring", "ycx_sum", "ycx_wait"):
        getattr(so, f).restype = ctypes.c_int
    return so, YRing, YSum, ymax


class Rows:
    """The region, its channels and the calls, for LockStep ls (built in its __init__, before its proxy starts:
    chans() are added to the proxy's channels). cap: the most rows of a piece (K31_LS_TBIG); state_bytes /
    conv_bytes: a KDA state's and a convolution window's bytes at most (0: no KDA messages)."""

    def __init__(self, ls, cap: int, state_bytes: int, conv_bytes: int, dev):
        import duolink
        self.so, self.YRing, self.YSum, self.ymax = lib()
        self.fstride = int(self.so.ycx_flag_stride())
        self.ctas = int(self.so.ycx_sum_ctas())
        self.ls, self.dev, self.cap = ls, dev, int(cap)
        self.n_ranks = int(getattr(ls, "n_ranks", 2))
        self.n_peers = self.n_ranks - 1
        self.me = int(ls.me)
        self.peer_ranks = list(getattr(ls, "peer_ranks", [1 - self.me]))
        lnk = ls.lnk
        self.yb = self.cap * ROWB
        self.state_bytes, self.conv_bytes = int(state_bytes), int(conv_bytes)
        mb1, mb2 = max(64, self.state_bytes), max(64, self.state_bytes + self.conv_bytes)
        off = 0
        self.y_off = (0, _al(self.yb))
        off = 2 * _al(self.yb)
        self.m1s, self.m1l = off, off + _al(mb1)
        off += 2 * _al(mb1)
        self.m2s, self.m2l = off, off + _al(mb2)
        off += 2 * _al(mb2)
        rec_src = 2 * self.ymax * self.fstride
        rec_land = fland_bytes(self.n_ranks, self.ymax, self.fstride)
        self.fsrc, self.fland = off, off + _al(rec_src)
        off += _al(rec_src) + _al(rec_land)
        self.size = _al(off)
        self.base = lnk.device_alloc(self.size)
        self.view(self.fsrc, (_al(rec_src) + _al(rec_land),), torch.uint8).zero_()   # (no record holds a key yet)
        self._chans = []
        self._chans2 = []
        if self.n_ranks == 2:
            cables = [(ls.q, lnk.reg_gpu(ls.d1, self.base, self.size))]
            if getattr(ls, "q2", None) is not None:                      # K31_LS_DEV2: the second cable
                cables.append((ls.q2, lnk.reg_gpu(ls.d2, self.base, self.size)))
            self.mrs = [mr for _, mr in cables]
            from . import prows
            fmt = "<IIIQQ" + "QI" * len(cables)
            mine = struct.pack(fmt, MAGIC, len(cables), prows.rules_word(), self.cap, self.size,
                               *[x for _, mr in cables for x in (self.base, mr.rkey)])
            th = struct.unpack(fmt, ls._swap(mine))
            if th[:5] != (MAGIC, len(cables), prows.rules_word(), self.cap, self.size):
                raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: the peer's rows region (cables, settings checksum, rows, "
                                   f"bytes) {th[1:5]} is not this station's "
                                   f"{(len(cables), prows.rules_word(), self.cap, self.size)} (K31_LS_TBIG, K31_LS_DEV2 "
                                   f"and every K31_PROMPT_ROWS_* setting must be alike)")
            theirs = [(th[5 + 2 * i], th[6 + 2 * i]) for i in range(len(cables))]
            self.stride = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
            self.bells_h, self.bells_d = lnk.host_alloc(len(cables) * self.stride)
            self._chans = [duolink.Chan(q, ctypes.pointer(mr), addr, rkey, self.bells_h + c * self.stride, RING_K)
                           for c, ((q, mr), (addr, rkey)) in enumerate(zip(cables, theirs))]
            self.nchan = len(cables)
        else:
            # N > 2: register on each unique device in ls.devs, RXR2 handshake + (base, rkey) via ls._swap_all,
            # 1 -> P fan-out Chan2 over ls.qs[0..P-1] (no DEV2 required)
            self.mrs_by_dev = {key: lnk.reg_gpu(d, self.base, self.size) for key, d in ls.devs.items()}
            self.mrs = list(self.mrs_by_dev.values())
            from . import prows
            mines_hs = [_pack_rx_handshake_n(self.me, self.n_ranks, self.peer_ranks[p], self.cap, self.state_bytes,
                                             self.conv_bytes, self.size, prows.rules_word())
                        for p in range(self.n_peers)]
            raws_hs = ls._swap_all(mines_hs)
            expected_cfg = (MAGIC_N, self.n_ranks, self.cap, self.state_bytes, self.conv_bytes, self.size)
            _validate_rx_handshakes_n(self.me, self.n_ranks, expected_cfg, self.peer_ranks, raws_hs, loop=ls.loop,
                                      rules=prows.rules_word())
            mines_mr = [struct.pack("<QI", self.base, self.mrs_by_dev[ls.peer_dev_keys[p]].rkey)
                        for p in range(self.n_peers)]
            raws_mr = ls._swap_all(mines_mr)
            theirs = [struct.unpack("<QI", raw) for raw in raws_mr]
            self._mr_ptrs = {key: ctypes.pointer(mr) for key, mr in self.mrs_by_dev.items()}
            dests_rows = [duolink.Dest(ls.qs[p], self._mr_ptrs[ls.peer_dev_keys[p]], theirs[p][0], theirs[p][1])
                          for p in range(self.n_peers)]
            self.stride = duolink.BELL_BYTES + duolink.DESC_BYTES * RING_K + duolink.FLAG_BYTES
            self.bells_h, self.bells_d = lnk.host_alloc(self.stride)
            self._chans2 = [duolink.make_chan2(dests_rows, self.bells_h, RING_K)]
            self.nchan = 1
        self.ringst = torch.zeros(2 * self.nchan, dtype=torch.int64, device=dev)
        self.part = torch.zeros(self.ymax * self.ctas * 2, dtype=torch.int64, device=dev)
        self.cnt = torch.zeros(self.ymax, dtype=torch.int32, device=dev)
        self.n = {"blocks": 0, "rows": 0, "msgs": 0, "waits": 0}
        self._views = {}
        self._y = [self.view(self.y_off[p], (self.cap, HID), torch.bfloat16) for p in (0, 1)]
        _LOG(f"K31_PROMPT_ROWS_SPLIT: rows region {self.size / 2 ** 20:.0f} MiB (Y 2 x {self.cap} rows, "
             f"{self.n_ranks} ranks, KDA messages {mb1} / {mb2} B) on {self.nchan} channel(s)")

    # ------------------------------------------------------------------------------------------- views
    def chans(self) -> list:
        return list(self._chans)

    def chans2(self) -> list:
        return list(self._chans2)

    def view(self, off: int, shape, dtype) -> torch.Tensor:
        """A tensor over the region's bytes [off, off + its size)."""
        n = 1
        for s in shape:
            n *= int(s)
        if off < 0 or off + n * torch.tensor([], dtype=dtype).element_size() > self.size:
            raise ValueError(f"rows region view [{off}, +{n} x {dtype}) outside {self.size} B")
        t = torch.as_tensor(_Arr(self.base + off, shape, _TS[dtype]), device=self.dev)
        return t.view(dtype) if dtype == torch.bfloat16 else t

    def y(self, parity: int, rows: int) -> torch.Tensor:
        """Y[parity]'s first `rows` rows, [rows, 7168] BF16."""
        if not 0 < rows <= self.cap:
            raise ValueError(f"{rows} rows (Y holds {self.cap}: K31_LS_TBIG)")
        return self._y[parity & 1][:rows]

    # ------------------------------------------------------------------------------------------- calls
    def _st(self):
        return torch.cuda.current_stream().cuda_stream

    def _sum(self, recs: int, items, check: bool, tag: int = 0, mtag: int = 0) -> None:
        """k_y_sum over items [(slot, byte offset, bytes)]: into the records at recs (a sender) or checked there."""
        s = self.YSum(base=self.base, recs=self.base + recs, part=self.part.data_ptr(), cnt=self.cnt.data_ptr(),
                      status=self.ls.status_d if check else None, seq_ctr=self.ls.seq.data_ptr(), key_base=0,
                      nb=len(items), check=1 if check else 0, tag=tag, mtag=mtag)
        for i, (b, o, n) in enumerate(items):
            s.blk[i], s.off[i], s.len[i] = b, o, n
        rc = self.so.ycx_sum(self._st(), ctypes.byref(s))
        if rc:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: ycx_sum failed ({rc}): {items}")

    def _ring(self, parity: int, items, tag: int, bound: int) -> None:
        """Records' sums already written: one ring per item [(slot, source offset, bytes, destination offset)]."""
        pr = parity & 1
        src = self.fsrc + pr * self.ymax * self.fstride
        if self.n_ranks == 2:
            dst = self.fland + pr * self.ymax * self.fstride
        else:
            dst = fland_offset(self.fland, self.me, pr, 0, self.n_ranks, self.ymax, self.fstride)
        a = self.YRing(bells=self.bells_d, ringst=self.ringst.data_ptr(), flag_src=self.base + src, stamps=None,
                       status=self.ls.status_d, seq_ctr=self.ls.seq.data_ptr(), timeout_ns=bound, key_base=0,
                       bell_stride=self.stride, ring_k=RING_K, nchan=self.nchan, tag=tag)
        for b, so, n, do in items:
            a.b0, a.b1 = b, b + 1
            a.len[b], a.src_off[b], a.dst_off[b] = n, so, do
            a.flag_src_off[b], a.flag_dst_off[b] = src + b * self.fstride, dst + b * self.fstride
            rc = self.so.ycx_ring(self._st(), ctypes.byref(a))
            if rc:
                raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: ycx_ring failed ({rc}): slot {b}, {n} B")

    def send_rows(self, parity: int, b: int, r0: int, r1: int, tag: int, bound: int) -> None:
        """Block b of this station's rows [r0, r1) of Y[parity] (written) to the same rows of peers' Y[parity]."""
        o, n = self.y_off[parity & 1] + r0 * ROWB, (r1 - r0) * ROWB
        self._sum(self.fsrc + (parity & 1) * self.ymax * self.fstride, [(b, o, n)], False)
        self._ring(parity, [(b, o, n, o)], tag, bound)
        self.n["blocks"] += 1
        self.n["rows"] += r1 - r0

    def wait_rows(self, parity: int, blocks, tag: int, mtag: int, bound: int, check: bool = True) -> None:
        """The peer's blocks [(r0, r1), ...] (its slots 0, 1, ...) of Y[parity] landed (and checked) (N = 2)."""
        pr = parity & 1
        recs = self.fland + pr * self.ymax * self.fstride
        rc = self.so.ycx_wait(self._st(), self.base + recs, 0, len(blocks), self.ls.seq.data_ptr(), tag, 0, bound,
                              self.ls.status_d, None)
        if rc:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: ycx_wait failed ({rc})")
        if check:
            self._sum(recs, [(b, self.y_off[pr] + r0 * ROWB, (r1 - r0) * ROWB) for b, (r0, r1) in enumerate(blocks)],
                      True, tag, mtag)
        self.n["waits"] += 1

    def wait_and_check(self, parity: int, blocks_by_rank: dict, tag: int, mtag: int, bound: int,
                       check: bool = True) -> None:
        """N-way receive: await and optionally checksum every peer rank r != me's blocks in Y[parity] against
        fland[r][pr][0..len(blocks_r)-1] (zero changes to duo/ycx.cu)."""
        pr = parity & 1
        for r in self.peer_ranks:
            blocks_r = blocks_by_rank[r]
            recs = (self.fland + pr * self.ymax * self.fstride) if self.n_ranks == 2 else fland_offset(
                self.fland, r, pr, 0, self.n_ranks, self.ymax, self.fstride)
            rc = self.so.ycx_wait(self._st(), self.base + recs, 0, len(blocks_r), self.ls.seq.data_ptr(), tag, 0,
                                  bound, self.ls.status_d, None)
            if rc:
                raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: ycx_wait failed ({rc}) for peer rank {r}")
            if check:
                self._sum(recs, [(b, self.y_off[pr] + r0 * ROWB, (r1 - r0) * ROWB)
                                 for b, (r0, r1) in enumerate(blocks_r)], True, tag, mtag)
        self.n["waits"] += 1

    def send_msg(self, slot: int, nbytes: int, tag: int, bound: int) -> None:
        """M1 (slot 16) or M2 (17): its send area's first nbytes (written) to the peer's landing area."""
        so, do = (self.m1s, self.m1l) if slot == M1 else (self.m2s, self.m2l)
        self._sum(self.fsrc, [(slot, so, nbytes)], False)
        self._ring(0, [(slot, so, nbytes, do)], tag, bound)
        self.n["msgs"] += 1

    def wait_msg(self, slot: int, nbytes: int, tag: int, mtag: int, bound: int, check: bool = True) -> None:
        """The peer's M1 / M2 landed in this station's landing area (and checked)."""
        land = self.m1l if slot == M1 else self.m2l
        rc = self.so.ycx_wait(self._st(), self.base + self.fland, slot, slot + 1, self.ls.seq.data_ptr(), tag, 0,
                              bound, self.ls.status_d, None)
        if rc:
            raise RuntimeError(f"K31_PROMPT_ROWS_SPLIT: ycx_wait failed ({rc})")
        if check:
            self._sum(self.fland, [(slot, land, nbytes)], True, tag, mtag)

    def msg_view(self, slot: int, land: bool, off: int, shape, dtype) -> torch.Tensor:
        """A tensor over M1's / M2's send or landing area at byte offset off."""
        base = (self.m1l if land else self.m1s) if slot == M1 else (self.m2l if land else self.m2s)
        key = (base + off, tuple(shape), dtype)
        t = self._views.get(key)
        if t is None:
            t = self._views[key] = self.view(base + off, shape, dtype)
        return t

    def line(self) -> str:
        return (f"prompt rows: {self.n['blocks']} blocks sent ({self.n['rows']} rows), {self.n['waits']} layers received, "
                f"{self.n['msgs']} KDA messages sent")
