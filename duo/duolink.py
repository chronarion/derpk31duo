"""ctypes bindings of libduolink (duolink.h) and libduok (duok.cu) for Python services (duo/bsvc.py)."""
import ctypes
import os

V, U32, U64, I32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int


class MR(ctypes.Structure):
    _fields_ = [("addr", V), ("len", ctypes.c_size_t), ("lkey", U32), ("rkey", U32), ("ibv_mr", V)]


class Remote(ctypes.Structure):
    _fields_ = [("addr", U64), ("len", U64), ("rkey", U32), ("qpn", U32), ("psn", U32), ("gid", ctypes.c_uint8 * 16)]


DUO_MAX_PEERS = 7


class Chan(ctypes.Structure):
    _fields_ = [("qp", V), ("src", ctypes.POINTER(MR)), ("dst_addr", U64), ("rkey", U32), ("bell", V), ("ring", U32),
                ("part", U32)]


class Dest(ctypes.Structure):
    _fields_ = [("qp", V), ("src", ctypes.POINTER(MR)), ("dst_addr", U64), ("rkey", U32)]


class Chan2(ctypes.Structure):
    _fields_ = [("dests", Dest * DUO_MAX_PEERS), ("ndests", I32), ("bell", V), ("ring", U32), ("part", U32)]


class XRecvNArgs(ctypes.Structure):
    """duo/duok.cu XRecvNArgs: multi-peer canonical FP32 reduction receive."""
    _fields_ = [("peers", V * DUO_MAX_PEERS), ("own", V), ("my_cks", V), ("owner_p", V), ("out", V),
                ("stamps", V), ("status", V), ("seq_ctr", V), ("hsrc", V), ("nrows", V), ("dump", V),
                ("seq", U64), ("my_owner", U64), ("timeout_ns", U64), ("row0", ctypes.c_longlong),
                ("T", I32), ("H", I32), ("nch", I32), ("wire", I32), ("hcols", I32), ("dump_rows", I32),
                ("stamp_mask", U32), ("seq_col", I32), ("n_ranks", I32), ("me", I32)]


class GatherArgsN(ctypes.Structure):
    """duo/duok.cu GatherArgsN (200 bytes): multi-peer variable-width BF16 column gather."""
    _fields_ = [("peers", V * DUO_MAX_PEERS), ("own", V), ("owner_p", V), ("out", V), ("status", V), ("seq_ctr", V),
                ("seq", U64), ("my_owner", U64), ("timeout_ns", U64),
                ("col0", I32 * (DUO_MAX_PEERS + 1)), ("cols", I32 * (DUO_MAX_PEERS + 1)),
                ("T", I32), ("H_total", I32), ("n_ranks", I32), ("me", I32)]


assert ctypes.sizeof(GatherArgsN) == 200, "duok.cu GatherArgsN is 200 bytes"


def make_chan2(dests: list, bell: int, ring: int = 0, part: int = 0) -> Chan2:
    """Build a Chan2 from 1..DUO_MAX_PEERS Dest objects."""
    if not 1 <= len(dests) <= DUO_MAX_PEERS:
        raise ValueError(f"make_chan2: {len(dests)} dests (expected 1..{DUO_MAX_PEERS})")
    arr = (Dest * DUO_MAX_PEERS)(*dests)
    return Chan2(arr, len(dests), bell, ring, part)


def port_for(addr: str = "", dev: str = "", gid: int = -1) -> tuple:
    """(RDMA device, RoCE v2 GID index) of the cable: dev and gid as given when both are (duo.sh sets them from the
    cable's address); else found in sysfs by rdmaaddr.py: the port that carries addr (this station's address or the
    other station's), or a given device's own RoCE v2 IPv4 entry; addr empty (one-station tests): this station's
    lowest address on an active port."""
    if dev and gid >= 0:
        return dev, gid
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rdmaaddr
    if dev:
        es = [e for e in rdmaaddr.entries() if e.dev == dev]
        if not es:
            raise RuntimeError(f"RDMA device {dev} has no RoCE v2 IPv4 address: give its GID index (K31_DUO_GID)")
        return dev, es[0].gid
    e = rdmaaddr.find(addr) if addr else rdmaaddr.pick()
    if e is None:
        raise RuntimeError(f"no RDMA (RoCE v2) port here carries {addr or 'an IPv4 address'}: set K31_DUO_DEV and "
                           f"K31_DUO_GID (duo/rdmaaddr.py --list shows the ports)")
    return e.dev, (gid if gid >= 0 else e.gid)


BELL_BYTES = 64
DESC_BYTES = 16                                             # a ring-mode channel's descriptor
FLAG_BYTES = 128                                            # its part flags, behind the descriptors (Chan.part)


def _load(dirname: str):
    lk = ctypes.CDLL(os.path.join(dirname, "libduolink.so"))
    lk.duo_dev_open.restype = V
    lk.duo_dev_open.argtypes = [ctypes.c_char_p, I32, I32]
    lk.duo_err.restype = ctypes.c_char_p
    for f in ("duo_reg_gpu", "duo_reg_host"):
        getattr(lk, f).argtypes = [V, V, ctypes.c_size_t, ctypes.POINTER(MR)]
        getattr(lk, f).restype = I32
    lk.duo_dd_query.argtypes = [V, ctypes.c_char_p, I32]
    lk.duo_dd_query.restype = I32
    lk.duo_dd_counts.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
                                 ctypes.POINTER(I32)]
    if hasattr(lk, "duo_dd_way"):
        lk.duo_dd_way.restype, lk.duo_dd_way.argtypes = I32, []
    lk.duo_qp_create.restype = V
    lk.duo_qp_create.argtypes = [V, I32]
    lk.duo_qp_connect.argtypes = [V, I32, ctypes.POINTER(MR), ctypes.POINTER(Remote)]
    lk.duo_qp_connect.restype = I32
    if hasattr(lk, "duo_qp_in_order"):                 # (1.9.1: an RDMA write's data placement, duolink.cc)
        lk.duo_qp_in_order.argtypes, lk.duo_qp_in_order.restype = [V], I32
    if hasattr(lk, "duo_qp_card_order"):               # (2.0: the card's own answer, read through DEVX)
        lk.duo_qp_card_order.argtypes = [V, ctypes.POINTER(I32), ctypes.POINTER(I32), ctypes.c_char_p, I32]
        lk.duo_qp_card_order.restype = I32
    if hasattr(lk, "duo_proxy_tear"):                  # (2.0, tests only: a torn landing made on purpose)
        lk.duo_proxy_tear.argtypes, lk.duo_proxy_tear.restype = [V, U64, U32, U64], None
        lk.duo_proxy_tears.argtypes, lk.duo_proxy_tears.restype = [V], U64
    lk.duo_tcp_accept.argtypes = [ctypes.c_char_p, I32, I32]
    lk.duo_tcp_accept.restype = I32
    lk.duo_tcp_connect.argtypes = [ctypes.c_char_p, I32, I32]
    lk.duo_tcp_connect.restype = I32
    lk.duo_tcp_swap.argtypes = [I32, V, V, ctypes.c_size_t]
    lk.duo_tcp_swap.restype = I32
    lk.duo_proxy_start.restype = V
    lk.duo_proxy_start.argtypes = [ctypes.POINTER(Chan), I32, I32]
    if hasattr(lk, "duo_proxy_start_fanout"):
        lk.duo_proxy_start_fanout.restype = V
        lk.duo_proxy_start_fanout.argtypes = [ctypes.POINTER(Chan2), I32, I32]
    if hasattr(lk, "duo_chan2_size"):
        lk.duo_chan2_size.restype = I32
        lk.duo_chan2_size.argtypes = []
        if lk.duo_chan2_size() != ctypes.sizeof(Chan2):
            raise RuntimeError(f"{dirname}/libduolink.so: duo_chan2 takes {lk.duo_chan2_size()} bytes there, "
                               f"{ctypes.sizeof(Chan2)} here: rebuild duo/build.sh")
    for f in ("duo_proxy_posts", "duo_proxy_parts"):
        getattr(lk, f).restype = U64
        getattr(lk, f).argtypes = [V]
    lk.duo_proxy_failed.restype = I32
    lk.duo_proxy_failed.argtypes = [V]
    lk.duo_proxy_stop.argtypes = [V]
    lk.duo_poll.argtypes = [V]
    lk.duo_inflight.argtypes = [V]
    lk.duo_qp_destroy.argtypes = [V]
    lk.duo_qp_loopback.argtypes = [V]
    lk.duo_qp_loopback.restype = I32
    dk = ctypes.CDLL(os.path.join(dirname, "libduok.so"))
    dk.duok_req_magic.restype = U32
    dk.duok_wait.argtypes = [V, V, U32, I32, I32, U32, I32, V, V, V, V, V, I32, I32, V, ctypes.c_ulonglong]
    dk.duok_send.argtypes = [V, V, U32, U32, V, V, U32, ctypes.c_ulonglong, V, V, I32, I32, V]
    dk.duok_req_shared.argtypes = [V, V, I32, I32, U32, V, V, U32, V, U32, V, I32, V, V, ctypes.c_ulonglong]
    dk.duok_req_peer.argtypes = [V, V, I32, I32, V, V, U32, ctypes.c_ulonglong, U32, V, I32, V, V, V, V, V, V, V, I32, V,
                                 V]
    dk.duok_req_peer.restype = I32
    dk.duok_fold.argtypes = [V, V, I32, V, ctypes.c_ulonglong, V, V, I32, V, V, V, V, I32, V]
    dk.duok_fold.restype = I32
    dk.duok_req_shared.restype = I32
    dk.duok_ans_wait.argtypes = [V, V, V, V, ctypes.c_ulonglong, V, I32]
    dk.duok_ans_wait.restype = I32
    dk.duok_disp_start.restype = V
    dk.duok_disp_start.argtypes = [V, U32, V, I32, V, I32, V, U32]
    dk.duok_disp_stop.argtypes = [V, V]
    dk.duok_disp_counts.argtypes = [V, V]
    dk.duok_stamp.argtypes = [V, V, V, I32, I32]
    dk.duok_alloc.restype = V
    dk.duok_alloc.argtypes = [ctypes.c_size_t]
    dk.duok_host_alloc.restype = V
    dk.duok_host_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(V)]
    for f in ("duok_wait", "duok_send", "duok_stamp"):
        getattr(dk, f).restype = I32
    dk.duok_stream_slot.restype = ctypes.c_ulonglong
    dk.duok_stream_slot.argtypes = [I32, I32, I32, I32]
    dk.duok_stream_send.argtypes = [V, V, I32, I32, I32, I32, V, U32, V, ctypes.c_ulonglong, ctypes.c_ulonglong, V]
    dk.duok_stream_send.restype = I32
    dk.duok_stream_gemv.argtypes = [V, V, I32, I32, I32, I32, V, V, V, I32, ctypes.c_float, ctypes.c_ulonglong, V, V,
                                    ctypes.c_ulonglong, V]
    dk.duok_stream_gemv.restype = I32
    # the lockstep's exchange (both ways) and its checksums
    dk.duok_x_slot.restype = U64
    dk.duok_x_slot.argtypes = [I32, I32, I32, I32]
    dk.duok_cksum.argtypes = [V, V, I32, V]
    dk.duok_cksum.restype = I32
    dk.duok_cksum_rows.argtypes = [V, V, I32, V, V, I32, ctypes.c_longlong]
    dk.duok_cksum_rows.restype = I32
    dk.duok_cksum_rows2.argtypes = [V, V, I32, V, V, I32, ctypes.c_longlong, V, V, U64, U32]   # (lean X2's h-ready stamp)
    dk.duok_cksum_rows2.restype = I32
    dk.duok_d2h.argtypes = [V, V, ctypes.c_size_t]
    dk.duok_d2h.restype = I32
    dk.duok_x_send.argtypes = [V, V, I32, I32, I32, I32, V, U32, V, U64, V, U64, V, V, U64, V, U64, V]
    dk.duok_x_send.restype = I32
    dk.duok_x_recv.argtypes = [V, V, I32, I32, I32, I32, V, U64, V, U64, V, V, U64, V, V]
    dk.duok_x_recv.restype = I32
    dk.duok_x_recv2.argtypes = [V, V, I32, I32, I32, I32, V, U64, V, U64, V, V, U64, V, V, V, I32, V,
                                ctypes.c_longlong, V, I32]
    dk.duok_x_recv2.restype = I32
    # the plan word by pointer and latched stamps (duok_x_send3 / duok_x_recv3: stamp_mask, seq_col last)
    dk.duok_x_send3.argtypes = [V, V, I32, I32, I32, I32, V, U32, V, U32, U32, V, U64, V, V, V, V, U64, V, U64, V,
                                U32, I32]
    dk.duok_x_send3.restype = I32
    dk.duok_x_recv3.argtypes = [V, V, I32, I32, I32, I32, V, U64, V, V, V, V, U64, V, V, V, I32, V,
                                ctypes.c_longlong, V, I32, U32, I32]
    dk.duok_x_recv3.restype = I32
    if hasattr(dk, "duok_x_blocks"):                                # (a library built before it keeps eight a chunk)
        dk.duok_x_blocks.argtypes = [I32]
        dk.duok_x_blocks.restype = I32
    if hasattr(dk, "duok_cksum_mode"):                              # (K31_LS_CKSUM_V: k_cksum_v for calls past 65,536 words)
        dk.duok_cksum_mode.argtypes = [I32]
        dk.duok_cksum_mode.restype = I32
    if hasattr(dk, "duok_x_recv_n"):
        dk.duok_x_recv_n_size.argtypes = []
        dk.duok_x_recv_n_size.restype = I32
        if dk.duok_x_recv_n_size() != ctypes.sizeof(XRecvNArgs):
            raise RuntimeError(f"{dirname}/libduok.so: XRecvNArgs takes {dk.duok_x_recv_n_size()} bytes there, "
                               f"{ctypes.sizeof(XRecvNArgs)} here: rebuild duo/build.sh")
        dk.duok_x_recv_n.argtypes = [V, ctypes.POINTER(XRecvNArgs)]
        dk.duok_x_recv_n.restype = I32
    if hasattr(dk, "duok_x_gather_n"):
        dk.duok_gather_args_n_size.argtypes = []
        dk.duok_gather_args_n_size.restype = I32
        if dk.duok_gather_args_n_size() != ctypes.sizeof(GatherArgsN):
            raise RuntimeError(f"{dirname}/libduok.so: GatherArgsN takes {dk.duok_gather_args_n_size()} bytes there, "
                               f"{ctypes.sizeof(GatherArgsN)} here: rebuild duo/build.sh")
        dk.duok_x_gather_n.argtypes = [V, ctypes.POINTER(GatherArgsN)]
        dk.duok_x_gather_n.restype = I32
    return lk, dk


class Link:
    """libduolink + libduok from the build directory (default /duo, where duo/dp.sh mounts build/duo)."""

    def __init__(self, dirname: str = "/duo"):
        self.lk, self.dk = _load(dirname)

    def err(self) -> str:
        return self.lk.duo_err().decode()

    def check(self, r, what):
        if (r is None) or (isinstance(r, int) and r < 0):
            raise RuntimeError(f"{what}: {self.err()}")
        return r

    def dev(self, name: str = "", gid: int = -1, addr: str = ""):
        """Open an RDMA device's port 1 with a RoCE v2 GID index; either left out: found by port_for (addr: an
        address the port carries or reaches)"""
        name, gid = port_for(addr, name, gid)
        return self.check(self.lk.duo_dev_open(name.encode(), 1, gid), f"open {name} (GID index {gid})")

    def reg_gpu(self, d, ptr: int, n: int) -> MR:
        m = MR()
        self.check(self.lk.duo_reg_gpu(d, ptr, n, ctypes.byref(m)), "register GPU memory")
        return m

    def dd(self, d) -> str:
        """How this process registers GPU memory (K31_LS_DD, duolink.cc): the mode, whether device d has a Data Direct
        function, and the registrations so far through Data Direct and plain dma-buf"""
        buf = ctypes.create_string_buffer(512)
        q = self.lk.duo_dd_query(d, buf, 512)
        a, b, e = ctypes.c_longlong(), ctypes.c_longlong(), I32()
        self.lk.duo_dd_counts(ctypes.byref(a), ctypes.byref(b), ctypes.byref(e))
        mode = os.environ.get("K31_LS_DD", "0")
        where = {1: f"Data Direct function {buf.value.decode()}", 0: buf.value.decode(),
                 -1: f"no Data Direct function ({buf.value.decode()})"}[q]
        way = self.lk.duo_dd_way() if hasattr(self.lk, "duo_dd_way") else -1
        how = {1: "every region through Data Direct", 0: "every region plain", -1: "no region yet"}.get(way, "?")
        return (f"GPU memory: K31_LS_DD={mode}, {how} (never both: one ordering domain): {a.value} region(s) through Data "
                f"Direct, {b.value} plain dma-buf ({where}"
                + (f"; the last Data Direct registration failed: {os.strerror(e.value)}" if e.value else "") + ")")

    def reg_host(self, d, ptr: int, n: int) -> MR:
        m = MR()
        self.check(self.lk.duo_reg_host(d, ptr, n, ctypes.byref(m)), "register host memory")
        return m

    def accept(self, addr: str, port: int, timeout_s: int) -> int:
        return self.check(self.lk.duo_tcp_accept(addr.encode() if addr else None, port, timeout_s), "accept")

    def swap(self, sock: int, mine: bytes) -> bytes:
        buf = ctypes.create_string_buffer(mine, len(mine))
        out = ctypes.create_string_buffer(len(mine))
        self.check(self.lk.duo_tcp_swap(sock, buf, out, len(mine)), "control socket")
        return out.raw

    def qp_loopback(self, d):
        """A queue pair connected to itself (the NIC's loopback on this station)."""
        q = self.check(self.lk.duo_qp_create(d, 256), "create queue pair")
        self.check(self.lk.duo_qp_loopback(q), "loopback queue pair")
        return q

    def qp(self, d, sock: int, local: MR):
        q = self.check(self.lk.duo_qp_create(d, 256), "create queue pair")
        rem = Remote()
        self.check(self.lk.duo_qp_connect(q, sock, ctypes.byref(local), ctypes.byref(rem)), "connect queue pair")
        return q, rem

    def proxy(self, chans: list, core: int):
        arr = (Chan * len(chans))(*chans)
        self._chans = (arr, chans)          # keep the structures (and the MRs they point to) alive
        self._chans_keep = getattr(self, "_chans_keep", []) + [(arr, chans)]
        return self.check(self.lk.duo_proxy_start(arr, len(chans), core), "proxy")

    def proxy_fanout(self, chans: list, core: int):
        if not hasattr(self.lk, "duo_proxy_start_fanout"):
            raise RuntimeError("libduolink.so lacks duo_proxy_start_fanout: rebuild duo/build.sh")
        arr = (Chan2 * len(chans))(*chans)
        self._chans = (arr, chans)
        self._chans_keep = getattr(self, "_chans_keep", []) + [(arr, chans)]
        return self.check(self.lk.duo_proxy_start_fanout(arr, len(chans), core), "proxy_fanout")

    def device_alloc(self, n: int) -> int:
        p = self.dk.duok_alloc(n)
        if not p:
            raise RuntimeError(f"cudaMalloc of {n} bytes failed")
        return p

    def host_alloc(self, n: int):
        dptr = V()
        p = self.dk.duok_host_alloc(n, ctypes.byref(dptr))
        if not p:
            raise RuntimeError(f"cudaHostAlloc of {n} bytes failed")
        return p, dptr.value
