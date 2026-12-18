"""The Grace pool (K31_POOL=1): pinned threads of the engine process that compute 2-bit expert records where they lie
in the layers' pinned banks (st.bank_cpu), for jobs the GB300 posts into a pinned segment: the job ring of
engine/pool/cpustage_seg2.h, served by engine/band/libcpustage.so (engine/pool/build.sh, cpustage.cpp).

A job (one MoE call of T <= 8 rows, up to 8 records): the GB300 writes the header (CpuJob2: its tag, the records' bank
indices, the routing weights) and the call's rows quantized to int8 with a power-of-two scale per 32 (row-planar)
into slot seq % 4, then the door (the newest tag) with a system-scope release store. The pool runs the jobs in
sequence order and publishes float32 rows [T, 3584] in the slot's result area, then the slot's done tag (and a status
word: 1 = refused). The GB300's landing (late job) or finish (on-time job) waits for the tag it sent, with a bound.
The sender's sequence numbers start at POOL.next_seq() (1: the bind's self-check leaves a fresh ring) and grow by one
per job; the pool keeps the newest 3 jobs wanted (an older one is skipped or abandoned and publishes nothing), and a
state word (+0 of the state block) reads 1 while the threads run.
Arithmetic and its tests: engine/pool/cpustage.h, cpustage_test.cpp (bit-exact against a scalar reference),
engine/tests/test_cpustage_ref.py (against band.reference on real records).
Record formats (recfmt.py): hi2-k1 (9,289,728 B, one scale byte per 32 codes at fixed offsets) and hi2-k2
(8,527,872 B: the same code bytes, the scales as row bases + 2-bit offsets + exception entries). The kernels read a
record's codes where they lie in either format. A hi2-k2 record's scales are read in one of two ways, chosen with
K31_POOL_K2 (engine/pool/cpustage_k2.h; the same result bits as the hi2-k1 record of the same expert either way):
  inplace (default)  each scale word is built from the row base and the code byte inside the kernel
  unpack             the pool's threads first unpack the job's records' scales into a buffer in the hi2-k1 layout
                     (one more step and barrier per job), then the hi2-k1 kernels read that copy
A pool holds banks of one format (the store's); a bank whose rows are not that format's size is refused.

Sparse jobs (engine/pool/cpustage_sparse.h; off unless a job's flags ask): the pool computes only part of a record's
3,072 hidden neurons, the others' activations are +0. A neuron mask is 96 uint32 words (bit n & 31 of word n >> 5 =
neuron n is computed); a unit is 32 consecutive neurons, a pair two (2 i, 2 i + 1: the kernel reads their weight rows
together). Time follows the block steps read: (2/3) x the share of pairs with a kept neuron + (1/3) x the share of
units with one, a unit of linear 2 costing less when its kept pairs share a parity (even pairs lie in two of the
K-block's four planes, odd ones in the other two: `mask_cost`, `work_cost`). Sources, ANDed per pick:
  FLAG_MASK_TABLE    the layer's table, one row per bank slot (`set_masks` before `start`; `set_slot_mask` when a
                     slot's record changes, while no job can name the slot). `mask_from_energy` builds a row from a
                     record's per-neuron activation energy on calibration text
  FLAG_MASK_UNITS    unit masks in the job slot (uint32 [8][3] at byte OFF_UMASK)
  FLAG_MASK_NEURONS  neuron masks in the job's activation slot (uint32 [8][96] at byte X_OFF_NMASK)
  FLAG_GATE_KEEP     the gate-first rule: the header's `pad` word = k (1..16): per unit the gate rows first, then the up
                     rows of the k pairs with the largest gate factor only
`run_sparse` is run_single with masks and / or the rule (and the job's work, and its activations on request).

Anytime jobs (cpustage_seg2.h, FLAG_ANYTIME; derpk31duo 1.9's late tier): the header has no picks, CAND[s] the call's
candidate picks (row, expert, bank record, routing weight) with a cap (1..4 records) and row weights. The pool merges
them by expert, orders the experts by value (the sum over rows of roww x w^2, float32, ties to the lower id), and
computes at most `cap` records one after another with all its threads; after record k it writes prefix k =
bf16(S_k - M_k) ([T, 3584] bf16; S_k the first k records' rows, bit for bit a classic job of those picks, M_k their
share of the layer's mean table, `set_mean`) and then the progress word (seq << 8 | final << 7 | k). The taker writes
the taken word (seq << 8 | k); the pool stops there (a record cut short is not published) and releases the done tag.
`any` says whether the library has them; `post_any`, `take`, `prog`, `prefix` are the host's halves for tests.

Switches (nothing here runs unless the hook calls `from_env`, and that returns None unless K31_POOL=1):
  K31_POOL=1                start the pool at bind (the late / on-time tiers post its jobs)
  K31_POOL_THREADS=48       one thread per core on K31_POOL_CORE0 .. K31_POOL_CORE0 + THREADS - 1
  K31_POOL_CORE0=24
  K31_POOL_NICE=0           nice value of the pool threads (< 0 needs CAP_SYS_NICE, which the engine container has)
  K31_POOL_HOST_CPUS        where every other thread of the engine process goes before the pool starts (new threads
                            inherit it): default the process's CPU set without the pool's cores; "-" = leave them
  K31_POOL_SELFCHECK=1      one job through the pool against the single-thread kernel at start (bit-equal, a few
                            ms), then a fresh ring
  K31_POOL_LIB              the library (default band/libcpustage.so beside this package)
  K31_POOL_K2=inplace       how a hi2-k2 store's scales are read: inplace | unpack (see above)
The engine container needs the pool's cores in its CPU set (CPUS=0-71; the band sidecar off them: BAND_CPUS=22-23,
K31_POOL_HOST_CPUS=0-21).
"""
import ctypes
import mmap
import os

import numpy as np

H, KB, MAXT, PMAX, NSLOT = 3584, 112, 8, 8, 4
REC_BYTES = 9289728                            # a hi2-k1 record
REC_BYTES_K2 = 8527872                         # a hi2-k2 record
K1, K2 = "hi2-k1", "hi2-k2"                    # recfmt's names
FMT_BYTES = {K1: REC_BYTES, K2: REC_BYTES_K2}
K2_MODES = ("inplace", "unpack")
# cpustage_seg2.h
SEG_BYTES = 1638400                             # (655,360 before the anytime job's regions, 12-17)
OFF_DOOR, OFF_STATE, OFF_DONE, OFF_JOB, JOB_BYTES = 128, 256, 512, 4096, 512
OFF_X, X_STRIDE, X_OFF_E = 8192, 32768, MAXT * H
OFF_RES, RES_BYTES = 139264, MAXT * H * 4
JOB2_BYTES = 328
LAYOUT = (SEG_BYTES, OFF_DOOR, OFF_STATE, OFF_DONE, OFF_JOB, JOB_BYTES, OFF_X, X_STRIDE, X_OFF_E, OFF_RES, RES_BYTES,
          NSLOT, PMAX, MAXT, JOB2_BYTES)
# the anytime job's (cpustage_seg2.h CPUSEG3_*): taken words, candidate lists, prefixes, the progress word in a done
# line, records a job at most, candidates at most, sizeof(CpuCand3); cpustage_layout's values 16..24
OFF_TAKEN, OFF_CAND, CAND_BYTES = 655360, 659456, 2048
OFF_PREFIX, PREFIX_BYTES, PROG_OFF = 671744, MAXT * H * 2, 16
CAPMAX, CMAX, CAND_SIZE = 4, 128, 1600
LAYOUT_ANY = (OFF_TAKEN, OFF_CAND, CAND_BYTES, OFF_PREFIX, PREFIX_BYTES, PROG_OFF, CAPMAX, CMAX, CAND_SIZE)
MAGIC = 0x3253555043313343                     # "C31CPUS2"
ST_ERROR = 1
FLAG_OUT_BF16, FLAG_NO_BF16, FLAG_ONTIME = 1, 2, 4
FLAG_ANYTIME = 128                             # CPUJOB3_ANYTIME
SITU_ALPHA, SITU_BETA = 4.0, 25.0
STATS = ("running", "done", "abandoned", "refused", "job_ns", "picks", "max_job_ns", "stale", "resets", "ontime",
         "queued", "queue_max", "sparse", "l1_pairs", "l2_units", "l2_planes",
         # anytime jobs (the words above count classic jobs, except abandoned, refused, stale, resets, queued)
         "any_jobs", "any_records", "any_taken", "any_cut", "any_final", "any_first_ns", "any_rec_ns", "any_job_ns",
         "any_cands", "any_k0", "any_k1", "any_k2", "any_k3", "any_k4")
# cpustage_sparse.h: sparse jobs
FLAG_MASK_TABLE, FLAG_MASK_UNITS, FLAG_MASK_NEURONS, FLAG_GATE_KEEP = 8, 16, 32, 64
SPARSE_FLAGS = FLAG_MASK_TABLE | FLAG_MASK_UNITS | FLAG_MASK_NEURONS | FLAG_GATE_KEEP
NEURONS, UNITS, UNIT_PAIRS, MASK_WORDS, UMASK_WORDS = 3072, 96, 16, 96, 3
OFF_UMASK, X_OFF_NMASK = JOB2_BYTES, MAXT * H + MAXT * KB        # in a job slot / in an activation slot
L1_PAIRS, L2_UNITS, L2_PLANES = 3072, 96, 384                    # a full record's work, as the counters count it
L2_FIXED = 0.5                # the share of a linear-2 K-block's work that does not depend on the planes read (model)


def work_cost(l1_pairs: float, l2_units: float, l2_planes: float, records: float = 1.0) -> float:
    """The share of `records` full records' work in a job's counters, by the model: linear 1 (two thirds) by its
    weight-row pairs, linear 2 (one third) by its K-blocks, each counted L2_FIXED + (1 - L2_FIXED) x planes / 4."""
    return ((2.0 / 3.0) * l1_pairs / L1_PAIRS +
            (1.0 / 3.0) * (L2_FIXED * l2_units / L2_UNITS + (1.0 - L2_FIXED) * l2_planes / L2_PLANES)) / records


def tag(seq: int, layer: int, rows: int) -> int:
    """A job's tag (cpuseg_tag): seq << 16 | layer << 8 | rows; never 0."""
    return (seq << 16) | ((layer & 0xFF) << 8) | (rows & 0xFF)


def job_header(tag_: int, slots, w: np.ndarray, T: int, layer: int, flags: int = FLAG_OUT_BF16,
               alpha: float = SITU_ALPHA, beta: float = SITU_BETA, e_min: int = -100, gate_keep: int = 0) -> np.ndarray:
    """A job's header (CpuJob2, little-endian, 328 B) as uint8: tag u64; n_pick, n_rows, layer, flags u32; alpha,
    beta f32; e_min i32; pad (with FLAG_GATE_KEEP: the pairs kept per unit); slot i32 [8]; w f32 [8][8] (w: [n, T],
    rows >= T and picks >= n zero)."""
    h = np.zeros(JOB2_BYTES, dtype=np.uint8)
    n = len(slots)
    h[0:8].view(np.uint64)[0] = tag_
    h[8:24].view(np.uint32)[:] = (n, T, layer, flags)
    h[24:32].view(np.float32)[:] = (alpha, beta)
    h[32:36].view(np.int32)[0] = e_min
    h[36:40].view(np.uint32)[0] = gate_keep
    h[40:72].view(np.int32)[:min(n, PMAX)] = np.asarray(slots, dtype=np.int32)[:PMAX]
    wa = np.asarray(w, dtype=np.float32)
    w8 = h[72:328].view(np.float32).reshape(PMAX, MAXT)
    w8[:min(n, PMAX), :min(T, wa.shape[1])] = wa[:PMAX, :T]
    return h


def planar_index() -> np.ndarray:
    """Row-planar order (cpuseg_planar): input k of a row is byte planar_index()[k] of its slot row."""
    k = np.arange(H)
    return (k & ~31) + 8 * (k & 3) + ((k & 31) >> 2)


# ------------------------------------------------------------------------------------------------ sparse-job masks
def mask_from_keep(keep) -> np.ndarray:
    """bool [..., 3072] (neuron kept) -> uint32 [..., 96] mask words."""
    k = np.asarray(keep, dtype=bool)
    b = np.packbits(k.reshape(k.shape[:-1] + (MASK_WORDS, 32)), axis=-1, bitorder="little")
    return np.ascontiguousarray(b).view("<u4").reshape(k.shape[:-1] + (MASK_WORDS,)).astype(np.uint32)


def keep_from_mask(mask) -> np.ndarray:
    """uint32 [..., 96] -> bool [..., 3072]."""
    m = np.ascontiguousarray(np.asarray(mask, dtype="<u4"))
    return np.unpackbits(m.view(np.uint8).reshape(m.shape[:-1] + (MASK_WORDS, 4)), axis=-1,
                         bitorder="little").reshape(m.shape[:-1] + (NEURONS,)).astype(bool)


def unit_mask(units) -> np.ndarray:
    """bool [..., 96] (unit kept) -> uint32 [..., 3] unit-mask words (FLAG_MASK_UNITS)."""
    u = np.asarray(units, dtype=bool)
    b = np.packbits(u.reshape(u.shape[:-1] + (UMASK_WORDS, 32)), axis=-1, bitorder="little")
    return np.ascontiguousarray(b).view("<u4").reshape(u.shape[:-1] + (UMASK_WORDS,)).astype(np.uint32)


def mask_cost(mask, gate_keep: int = 0) -> float:
    """The share of a full record's work a pick with this mask needs, by the model (`work_cost`): linear 1 by the
    weight-row pairs read, linear 2 by its K-blocks and the planes read in them. mask: uint32 [96] or None (every
    neuron); gate_keep: the gate-first rule's pairs per unit (0 or 16 = off; linear 2 is then priced by the mask's
    planes, an upper bound: the rule's kept pairs may share fewer)."""
    keep = np.ones(NEURONS, dtype=bool) if mask is None else keep_from_mask(mask)
    cand = keep.reshape(UNITS, UNIT_PAIRS, 2).any(-1).sum(-1)                  # per unit: pairs with a gate row to read
    up = np.minimum(cand, gate_keep) if 0 < gate_keep < UNIT_PAIRS else cand
    planes = keep.reshape(UNITS, 8, 4).any(1).sum(-1)                          # per unit: planes with a kept neuron
    return work_cost(float((cand + up).sum()), float((cand > 0).sum()), float(planes.sum()))


def mask_from_energy(energy, pairs_per_unit: int = None, pairs: int = None, units: int = None,
                     parity: bool = False) -> np.ndarray:
    """A static mask for one record from its per-neuron activation energy (float [3072]: e.g. the mean squared
    activation over the calibration tokens routed to the expert). Whole neuron pairs are kept (the kernel reads a
    pair's weight rows together, so half a pair saves nothing):
      pairs_per_unit=k   the k strongest pairs of every unit (every unit costs the same: even work for the threads)
      pairs=n            the n strongest of the record's 1,536 pairs, wherever they sit
      units=m            (with either) only the m strongest units, by the energy of their kept pairs: linear 2 skips
                         the other units' K-blocks
      parity=True        (with pairs_per_unit=k <= 8) the k pairs of a unit all even-numbered or all odd-numbered,
                         whichever k hold more energy: linear 2 then reads two of the K-block's four planes
    -> uint32 [96]."""
    e = np.asarray(energy, dtype=np.float64).reshape(UNITS, UNIT_PAIRS, 2).sum(-1)       # [96, 16] pair energy
    keep = np.ones((UNITS, UNIT_PAIRS), dtype=bool)
    if pairs_per_unit is not None and parity:
        k = max(0, min(UNIT_PAIRS // 2, int(pairs_per_unit)))
        keep = np.zeros_like(keep)
        for u in range(UNITS):
            best = None
            for par in (0, 1):
                idx = np.arange(par, UNIT_PAIRS, 2)
                top = idx[np.argsort(-e[u, idx], kind="stable")[:k]]
                tot = float(e[u, top].sum())
                if best is None or tot > best[0]:
                    best = (tot, top)
            keep[u, best[1]] = True
    elif pairs_per_unit is not None:
        order = np.argsort(-e, axis=1, kind="stable")
        keep = np.zeros_like(keep)
        np.put_along_axis(keep, order[:, :max(0, min(UNIT_PAIRS, int(pairs_per_unit)))], True, axis=1)
    elif pairs is not None:
        order = np.argsort(-e.reshape(-1), kind="stable")[:max(0, int(pairs))]
        keep = np.zeros(UNITS * UNIT_PAIRS, dtype=bool)
        keep[order] = True
        keep = keep.reshape(UNITS, UNIT_PAIRS)
    if units is not None:
        ue = np.where(keep, e, 0.0).sum(-1)
        drop = np.argsort(-ue, kind="stable")[max(0, int(units)):]
        keep[drop] = False
    return mask_from_keep(np.repeat(keep, 2, axis=1).reshape(NEURONS))


def parse_cpus(spec: str) -> set:
    """"0-21,30" -> {0, ..., 21, 30}."""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if part:
            lo, _, hi = part.partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    return out


def pin_threads(cpus) -> int:
    """Every thread this process has now goes to `cpus` (threads created later inherit their creator's set).
    Returns the number of threads moved."""
    n = 0
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), cpus)
            n += 1
        except (ProcessLookupError, PermissionError):
            pass                                  # a thread that ended meanwhile
    return n


def _default_lib() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "band", "libcpustage.so")


def _ptr(a) -> int:
    """Address of a host buffer: an int, a numpy array or a CPU torch tensor."""
    if isinstance(a, int):
        return a
    if isinstance(a, np.ndarray):
        return a.ctypes.data
    return a.data_ptr()


class CpuPool:
    """The segment (anonymous, page-aligned, zeroed; `map_device` pins it and gives the GB300's pointer), the
    library's pool (one per process) and the host-side helpers that tests and a host-driven engine use."""

    def __init__(self, lib: str = None, threads: int = 48, core0: int = 24, nice: int = 0, fmt: str = K1,
                 k2_mode: str = "inplace"):
        """fmt: the record format of every bank (and of run_single's records): hi2-k1 or hi2-k2; k2_mode: how hi2-k2
        scales are read (inplace | unpack). The library keeps one format per process: a CpuPool made with another
        format changes it (not while a pool runs)."""
        if fmt not in FMT_BYTES or k2_mode not in K2_MODES:
            raise ValueError(f"K31 pool: record format {fmt!r} ({' | '.join(FMT_BYTES)}), K31_POOL_K2 {k2_mode!r} "
                             f"({' | '.join(K2_MODES)})")
        self.fmt, self.k2_mode, self.rec_bytes = fmt, k2_mode, FMT_BYTES[fmt]
        self.lib = ctypes.CDLL(lib or _default_lib())
        L, V, I, F, U, ULL = (self.lib, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint,
                              ctypes.c_ulonglong)
        L.cpustage_init.argtypes = [V, I, I, I]
        L.cpustage_set_layer.argtypes = [I, V, ctypes.c_longlong]
        L.cpustage_stats_n.argtypes = [ctypes.POINTER(ULL), I]
        L.cpustage_stop.restype = None
        L.cpustage_record_bytes.restype = ctypes.c_longlong
        L.cpustage_layout.argtypes = [ctypes.POINTER(ctypes.c_longlong), I]
        L.cpustage_run_single.argtypes = [V, I, V, V, I, F, F, U, I, V, V, V]
        L.cpustage_test_post.argtypes = [V, ULL, I, V, I, V, V, I, F, F, U, I]
        L.cpustage_test_post.restype = ULL
        L.cpustage_test_wait.argtypes = [V, ULL, ULL, ctypes.POINTER(ULL)]
        L.cpustage_test_land.argtypes = [V, ULL, V, I, ULL]
        L.cpustage_test_land.restype = None
        L.cpustage_test_hold.argtypes = [I]
        L.cpustage_test_hold.restype = None
        self.sparse = hasattr(L, "cpustage_run_single_sparse")      # a library built before the sparse jobs has none
        if self.sparse:
            L.cpustage_set_masks.argtypes = [I, V, ctypes.c_longlong]
            L.cpustage_run_single_sparse.argtypes = [V, I, V, V, I, F, F, U, I, V, V, I, V, V]
            L.cpustage_test_post_sparse.argtypes = [V, ULL, I, V, I, V, V, I, F, F, U, I, U, V, V]
            L.cpustage_test_post_sparse.restype = ULL
        self.masks = {}
        self.k2 = hasattr(L, "cpustage_set_format")                 # a library built before hi2-k2 reads hi2-k1 only
        if self.k2:
            L.cpustage_set_format.argtypes = [I, I]
            L.cpustage_test_k1_to_k2.argtypes = [V, V]
            L.cpustage_test_k1_to_k2.restype = ctypes.c_long
            L.cpustage_test_k2_to_k1.argtypes = [V, V]
            L.cpustage_test_k2_to_k1.restype = ctypes.c_long
            if L.cpustage_set_format(1 if fmt == K2 else 0, 1 if (fmt == K2 and k2_mode == "unpack") else 0) != 0:
                raise RuntimeError("K31 pool: the library refused the record format (a pool is running)")
        elif fmt != K1:
            raise RuntimeError(f"K31 pool: this libcpustage.so reads hi2-k1 records only; rebuild engine/pool for "
                               f"{fmt}")
        if L.cpustage_record_bytes() != self.rec_bytes:
            raise RuntimeError(f"K31 pool: the library's record size is not {fmt}'s")
        self.any = hasattr(L, "cpustage_set_mean")                  # anytime jobs (a library before 1.9 has none)
        if self.any:
            L.cpustage_set_mean.argtypes = [I, V, I]
            L.cpustage_test_post_any.argtypes = [V, ULL, I, I, V, I, I, V, V, V, V, V, F, F, U, I, I]
            L.cpustage_test_post_any.restype = ULL
            L.cpustage_test_take.argtypes = [V, ULL, I]
            L.cpustage_test_take.restype = None
            L.cpustage_test_any_pause.argtypes = [I, I]
            L.cpustage_test_any_pause.restype = None
            L.cpustage_test_any_order.argtypes = [I, ctypes.POINTER(I), ctypes.POINTER(ULL)]
        self.means = {}                                             # layer -> the host copy the pool reads
        self._retired = []                                          # replaced copies (a job may still read one)
        lay = (ctypes.c_longlong * 32)()
        n = L.cpustage_layout(lay, 32)
        if tuple(lay[:len(LAYOUT)]) != LAYOUT or n < len(LAYOUT):
            raise RuntimeError(f"K31 pool: the library's segment {tuple(lay[:n])} is not this module's {LAYOUT}")
        if self.any and (n < 16 + len(LAYOUT_ANY) or tuple(lay[16:16 + len(LAYOUT_ANY)]) != LAYOUT_ANY):
            raise RuntimeError(f"K31 pool: the library's anytime regions {tuple(lay[16:n])} are not this module's "
                               f"{LAYOUT_ANY}")
        self.threads, self.core0, self.nice = threads, core0, nice
        self.buf = mmap.mmap(-1, SEG_BYTES)                   # anonymous: zeroed, page-aligned
        self.u8 = np.frombuffer(self.buf, dtype=np.uint8)
        self.u64 = np.frombuffer(self.buf, dtype=np.uint64)
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.seg_t = self.seg_dev = None
        self.started = False
        self.layers = {}
        rc = L.cpustage_init(self.addr, threads, core0, nice)
        if rc != 0:
            raise RuntimeError(f"K31 pool: init failed ({rc}: threads {threads}, core0 {core0})")

    # ------------------------------------------------------------------------------------------------ set-up
    def map_device(self) -> int:
        """Pin the segment and map it for the GPU (as hook._load_bank pins a bank): returns the device pointer the
        GB300 kernels use (`seg_dev`); the pool threads keep using the host address."""
        import torch
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        try:                        # registers torch.ops._C.get_cuda_view_from_cpu_tensor (vLLM's CUDA platform does
            import vllm._C_stable_libtorch  # noqa: F401   too, when it is first resolved)
        except ImportError:
            pass
        if self.seg_dev is None:
            t = torch.frombuffer(self.buf, dtype=torch.uint8)
            if int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel(), 0x3)) != 0:
                raise RuntimeError("K31 pool: could not pin the segment")
            self._host_t = t
            self.seg_t = get_accelerator_view_from_cpu_tensor(t)
            self.seg_dev = self.seg_t.data_ptr()
        return self.seg_dev

    def set_layer(self, idx: int, bank, nrec: int = None) -> None:
        """Layer idx's bank: a host uint8 tensor / array [G, record bytes] (st.bank_cpu), or an address with nrec."""
        if nrec is None:
            nrec = int(bank.shape[0])
            if int(bank.shape[1]) != self.rec_bytes:
                raise ValueError(f"K31 pool: layer {idx}'s bank rows are {bank.shape[1]} B; this pool computes "
                                 f"{self.fmt} records ({self.rec_bytes} B) in place")
        if self.lib.cpustage_set_layer(int(idx), _ptr(bank), int(nrec)) != 0:
            raise RuntimeError(f"K31 pool: set_layer({idx}) refused (pool running?)")
        self.layers[int(idx)] = (bank, int(nrec))           # keeps the memory referenced
        self.masks.pop(int(idx), None)                      # (the library drops a layer's table with its bank)

    def set_masks(self, idx: int, table) -> None:
        """Layer idx's mask table for jobs flagged FLAG_MASK_TABLE: uint32 [nrec, 96], row = bank slot (after
        set_layer, before start). The pool reads the array in place: keep its rows in step with the bank through
        set_slot_mask. None: no table (those jobs then compute every neuron)."""
        if not self.sparse:
            raise RuntimeError("K31 pool: this libcpustage.so has no sparse jobs (rebuild engine/pool)")
        if table is None:
            if self.lib.cpustage_set_masks(int(idx), None, 0) != 0:
                raise RuntimeError(f"K31 pool: set_masks({idx}) refused (pool running?)")
            self.masks.pop(int(idx), None)
            return
        t = np.ascontiguousarray(table, dtype=np.uint32)
        nrec = self.layers.get(int(idx), (None, -1))[1]
        if t.ndim != 2 or t.shape != (nrec, MASK_WORDS):
            raise ValueError(f"K31 pool: layer {idx}'s mask table is {t.shape}, its bank has {nrec} records "
                             f"(uint32 [records, {MASK_WORDS}])")
        if self.lib.cpustage_set_masks(int(idx), t.ctypes.data, nrec) != 0:
            raise RuntimeError(f"K31 pool: set_masks({idx}) refused (pool running, or no bank for the layer)")
        self.masks[int(idx)] = t                            # keeps the memory referenced

    def set_slot_mask(self, idx: int, slot: int, mask) -> None:
        """Bank slot `slot` of layer idx holds another record now: its row of the layer's table (uint32 [96]; None =
        every neuron). Call while no job can name the slot, as for the record's own bytes."""
        t = self.masks.get(int(idx))
        if t is not None:
            t[int(slot)] = 0xFFFFFFFF if mask is None else np.asarray(mask, dtype=np.uint32)

    def set_mean(self, idx: int, table) -> None:
        """Layer idx's mean table for anytime jobs: a torch bf16 tensor [experts, 3584] on the GPU or the CPU (row =
        expert id; the late tier's cut_mean), or None to clear it. The pool keeps a contiguous host copy (about 6.4 MB
        a layer) and reads it in place; may be called while the pool runs (each job reads its layer's table once).
        A copy that is replaced stays referenced for the pool's life (a running job may still read it)."""
        if not self.any:
            raise RuntimeError("K31 pool: this libcpustage.so has no anytime jobs (rebuild engine/pool)")
        if table is None:
            if self.lib.cpustage_set_mean(int(idx), None, 0) != 0:
                raise RuntimeError(f"K31 pool: set_mean({idx}) refused")
            if int(idx) in self.means:
                self._retired.append(self.means.pop(int(idx)))
            return
        import torch
        if not isinstance(table, torch.Tensor) or table.dtype != torch.bfloat16 or table.dim() != 2 or \
                int(table.shape[1]) != H or not 1 <= int(table.shape[0]) <= 65536:
            raise ValueError(f"K31 pool: layer {idx}'s mean table must be a bf16 tensor [experts, {H}] "
                             f"(got {getattr(table, 'dtype', type(table))} {tuple(getattr(table, 'shape', ()))})")
        # our own copy, contiguous, in host memory; its pages touched before the copy (a device-to-host copy into
        # fresh pageable pages can stall)
        host = torch.zeros(tuple(table.shape), dtype=torch.bfloat16)
        host.copy_(table.detach())
        rc = self.lib.cpustage_set_mean(int(idx), host.data_ptr(), int(host.shape[0]))
        if rc != 0:
            raise RuntimeError(f"K31 pool: set_mean({idx}) refused ({rc})")
        if int(idx) in self.means:
            self._retired.append(self.means[int(idx)])
        self.means[int(idx)] = host

    def start(self, host_cpus=None) -> None:
        """Move the process's other threads to host_cpus (None: leave them), then start the pool's threads (each pins
        itself to its core; a core outside the process's CPU set fails the start)."""
        if host_cpus:
            pin_threads(set(host_cpus))
        rc = self.lib.cpustage_start()
        if rc == -3:
            raise RuntimeError(f"K31 pool: cores {self.core0}-{self.core0 + self.threads - 1} are not all in this "
                               f"process's CPU set (container CPUS?)")
        if rc != 0:
            raise RuntimeError(f"K31 pool: start failed ({rc})")
        self.started = True

    def stop(self) -> None:
        """Stop the threads (no job may be in flight: the GPU idle)."""
        if self.started:
            self.lib.cpustage_stop()
            self.started = False

    def close(self) -> None:
        self.stop()
        if self.seg_dev is not None:
            import torch
            torch.cuda.cudart().cudaHostUnregister(self._host_t.data_ptr())
            self.seg_t = self.seg_dev = None

    # ------------------------------------------------------------------------------------------------ reading
    def stats(self) -> dict:
        v = (ctypes.c_ulonglong * len(STATS))()
        self.lib.cpustage_stats_n(v, len(STATS))
        d = dict(zip(STATS, (int(x) for x in v)))
        d["mean_job_us"] = d["job_ns"] / d["done"] / 1000.0 if d["done"] else 0.0
        # the share of full jobs' block steps the done jobs read (1 with no sparse job; 0 from an older library)
        d["work_share"] = work_cost(d["l1_pairs"], d["l2_units"], d["l2_planes"], d["picks"]) if d["picks"] else 0.0
        # anytime jobs: us from taking a job to its first prefix (jobs with one), per published record, per job
        first = d["any_jobs"] - d["any_k0"]
        d["any_first_us"] = d["any_first_ns"] / first / 1000.0 if first > 0 else 0.0
        d["any_record_us"] = d["any_rec_ns"] / d["any_records"] / 1000.0 if d["any_records"] else 0.0
        d["any_job_us"] = d["any_job_ns"] / d["any_jobs"] / 1000.0 if d["any_jobs"] else 0.0
        return d

    def word(self, off: int) -> int:
        return int(self.u64[off // 8])

    def door(self) -> int:
        return self.word(OFF_DOOR)

    def next_seq(self) -> int:
        """The first sequence number a GB300 sender should use: above the door, every done tag and every anytime
        job's progress and taken word (a sender that restarts from a number the pool has already published could match
        a stale done tag, or a stale taken word could stop its job)."""
        top = self.door() >> 16
        for s in range(NSLOT):
            top = max(top, self.word(OFF_DONE + 128 * s) >> 16, self.word(OFF_DONE + 128 * s + PROG_OFF) >> 8,
                      self.word(OFF_TAKEN + 128 * s) >> 8)
        return top + 1

    def done(self, slot: int):
        """(done tag, status) of a result slot."""
        return self.word(OFF_DONE + 128 * slot), self.word(OFF_DONE + 128 * slot + 8)

    def result(self, tag_or_slot: int, T: int = MAXT) -> np.ndarray:
        """The result rows of a slot (or of a tag's slot), float32 [T, 3584], a view into the segment."""
        s = tag_or_slot if tag_or_slot < NSLOT else (tag_or_slot >> 16) % NSLOT
        o = OFF_RES + s * RES_BYTES
        return self.u8[o:o + T * H * 4].view(np.float32).reshape(T, H)

    # ------------------------------------------------------------------------------------------------ host-side jobs
    def run_single(self, recs, x: np.ndarray, w: np.ndarray, alpha: float = SITU_ALPHA, beta: float = SITU_BETA,
                   flags: int = FLAG_OUT_BF16, e_min: int = -100, want_q: bool = False):
        """One job on the calling thread: recs (addresses / host buffers of n records), x float32 [T, 3584], w
        float32 [n, T] (or [n, 8]) routing weights. Returns out float32 [T, 3584] (and with want_q the quantized rows
        int8 [T, 3584] in input order and their exponent bytes uint8 [T, 112])."""
        n, T = len(recs), int(x.shape[0])
        xs = np.ascontiguousarray(x, dtype=np.float32)
        wa = np.asarray(w, dtype=np.float32)
        w8 = np.zeros((n, MAXT), dtype=np.float32)
        w8[:, :min(T, wa.shape[1])] = wa[:, :T]
        ptrs = (ctypes.c_void_p * PMAX)(*[_ptr(r) for r in recs])
        out = np.zeros((T, H), dtype=np.float32)
        xq = np.zeros((T, H), dtype=np.int8) if want_q else None
        xe = np.zeros((T, KB), dtype=np.uint8) if want_q else None
        rc = self.lib.cpustage_run_single(ptrs, n, xs.ctypes.data, w8.ctypes.data, T, alpha, beta, flags, e_min,
                                          out.ctypes.data, xq.ctypes.data if want_q else None,
                                          xe.ctypes.data if want_q else None)
        if rc != 0:
            raise ValueError(f"K31 pool: run_single refused the job ({rc})")
        return (out, xq, xe) if want_q else out

    def k1_to_k2(self, rec) -> tuple:
        """One hi2-k1 record (uint8 [>= 9,289,728]) -> (the hi2-k2 record uint8 [8,527,872], the number of scale
        bytes that did not fit: 0 = usable) by the library's encoder (the bytes recfmt.k1_to_k2 writes)."""
        a = np.ascontiguousarray(np.asarray(rec, dtype=np.uint8)[:REC_BYTES])
        out = np.zeros(REC_BYTES_K2, dtype=np.uint8)
        return out, int(self.lib.cpustage_test_k1_to_k2(a.ctypes.data, out.ctypes.data))

    def k2_to_k1(self, rec) -> tuple:
        """One hi2-k2 record -> (the hi2-k1 record uint8 [9,289,728], its status sum) by the pool's own unpacking."""
        a = np.ascontiguousarray(np.asarray(rec, dtype=np.uint8)[:REC_BYTES_K2])
        out = np.zeros(REC_BYTES, dtype=np.uint8)
        return out, int(self.lib.cpustage_test_k2_to_k1(a.ctypes.data, out.ctypes.data))

    def run_sparse(self, recs, x: np.ndarray, w: np.ndarray, masks=None, gate_keep: int = 0,
                   alpha: float = SITU_ALPHA, beta: float = SITU_BETA, flags: int = FLAG_OUT_BF16, e_min: int = -100,
                   want_act: bool = False):
        """run_single as a sparse job: masks uint32 [n, 96] (None: every neuron), gate_keep the gate-first rule's
        pairs per unit (0 = off). Returns (out float32 [T, 3584], work) with work = (linear-1 weight-row pairs,
        linear-2 K-blocks, planes read in them) of the job (a full record with rows: 3072, 96, 384; `work_cost`
        turns it into a share of full records); with want_act also the activations
        float32 [n, T, 3072] (after the routing weight; +0 for a neuron that is not kept or a row that does not use
        the pick)."""
        if not self.sparse:
            raise RuntimeError("K31 pool: this libcpustage.so has no sparse jobs (rebuild engine/pool)")
        n, T = len(recs), int(x.shape[0])
        xs = np.ascontiguousarray(x, dtype=np.float32)
        wa = np.asarray(w, dtype=np.float32)
        w8 = np.zeros((n, MAXT), dtype=np.float32)
        w8[:, :min(T, wa.shape[1])] = wa[:, :T]
        ptrs = (ctypes.c_void_p * PMAX)(*[_ptr(r) for r in recs])
        out = np.zeros((T, H), dtype=np.float32)
        m = None
        if masks is not None:
            m = np.ascontiguousarray(masks, dtype=np.uint32)
            if m.shape != (n, MASK_WORDS):
                raise ValueError(f"K31 pool: masks are {m.shape}, want ({n}, {MASK_WORDS})")
        raw = np.zeros((n, MAXT, NEURONS), dtype=np.float32) if want_act else None
        work = np.zeros(3, dtype=np.uint32)
        rc = self.lib.cpustage_run_single_sparse(ptrs, n, xs.ctypes.data, w8.ctypes.data, T, alpha, beta, flags, e_min,
                                                 out.ctypes.data, None if m is None else m.ctypes.data,
                                                 int(gate_keep), raw.ctypes.data if want_act else None,
                                                 work.ctypes.data)
        if rc != 0:
            raise ValueError(f"K31 pool: run_sparse refused the job ({rc})")
        wk = (int(work[0]), int(work[1]), int(work[2]))
        if not want_act:
            return out, wk
        act = np.zeros((n, T, NEURONS), dtype=np.float32)
        for p in range(n):                                   # the library's rows are by the pick's row position
            used = np.nonzero(w8[p, :T])[0]
            act[p, used] = raw[p, :len(used)]
        return out, wk, act

    def post(self, seq: int, layer: int, slots, x: np.ndarray, w: np.ndarray, flags: int = FLAG_OUT_BF16,
             alpha: float = SITU_ALPHA, beta: float = SITU_BETA, e_min: int = -100, gate_keep: int = 0,
             umasks=None, nmasks=None) -> int:
        """The GB300's half of a job, from the host: header, quantized rows, door. slots: bank indices of the records,
        w float32 [n, T]. Returns the tag. Sparse jobs: `flags` carries the FLAG_MASK_* / FLAG_GATE_KEEP bits;
        gate_keep goes to the header's pad word, umasks (uint32 [n, 3]) to the job slot, nmasks (uint32 [n, 96]) to
        the activation slot (each written when given, whatever the flags say)."""
        n, T = len(slots), int(x.shape[0])
        sl = np.zeros(PMAX, dtype=np.int32)
        sl[:min(n, PMAX)] = np.asarray(slots, dtype=np.int32)[:PMAX]
        wa = np.asarray(w, dtype=np.float32)
        w8 = np.zeros((PMAX, MAXT), dtype=np.float32)
        w8[:min(n, PMAX), :min(T, wa.shape[1])] = wa[:PMAX, :T]
        xs = np.ascontiguousarray(x, dtype=np.float32)
        if (flags & SPARSE_FLAGS) or gate_keep or umasks is not None or nmasks is not None:
            if not self.sparse:
                raise RuntimeError("K31 pool: this libcpustage.so has no sparse jobs (rebuild engine/pool)")
            um = None if umasks is None else np.ascontiguousarray(umasks, dtype=np.uint32)
            nm = None if nmasks is None else np.ascontiguousarray(nmasks, dtype=np.uint32)
            if (um is not None and um.shape != (n, UMASK_WORDS)) or (nm is not None and nm.shape != (n, MASK_WORDS)):
                raise ValueError("K31 pool: umasks are uint32 [n, 3], nmasks uint32 [n, 96]")
            return int(self.lib.cpustage_test_post_sparse(self.addr, seq, layer, sl.ctypes.data, n, xs.ctypes.data,
                                                          w8.ctypes.data, T, alpha, beta, flags, e_min, int(gate_keep),
                                                          None if um is None else um.ctypes.data,
                                                          None if nm is None else nm.ctypes.data))
        return int(self.lib.cpustage_test_post(self.addr, seq, layer, sl.ctypes.data, n, xs.ctypes.data,
                                               w8.ctypes.data, T, alpha, beta, flags, e_min))

    def wait(self, tag_: int, timeout_s: float = 10.0):
        """Spin until the tag's slot shows it done: its status (0 rows, 1 refused), or None on timeout."""
        st = ctypes.c_ulonglong(0)
        if self.lib.cpustage_test_wait(self.addr, tag_, int(timeout_s * 1e9), ctypes.byref(st)) != 0:
            return None
        return int(st.value)

    def land(self, tag_: int, rows: np.ndarray = None, status: int = 0) -> None:
        """The pool's half of one job without the pool (tests of the GB300's landing): rows float32 [T, 3584] into
        the tag's result slot, the status, then the done tag."""
        r = None if rows is None else np.ascontiguousarray(rows, dtype=np.float32)
        self.lib.cpustage_test_land(self.addr, tag_, None if r is None else r.ctypes.data,
                                    0 if r is None else int(r.shape[0]), status)

    def hold(self, on: bool) -> None:
        """Tests: while on, the pool takes no job (they queue up as behind a busy pool)."""
        self.lib.cpustage_test_hold(1 if on else 0)

    # ------------------------------------------------------------------------------------------------ anytime jobs
    def post_any(self, seq: int, layer: int, x: np.ndarray, picks, cap: int = CAPMAX, roww=None,
                 flags: int = FLAG_OUT_BF16 | FLAG_ANYTIME, alpha: float = SITU_ALPHA, beta: float = SITU_BETA,
                 e_min: int = -100, n_pick: int = 0) -> int:
        """The GB300's half of an anytime job, from the host: CAND[s] (picks: (row, expert, bank slot, weight) in pick
        order; cap; roww float [8], None = 1 on rows t < T), the header (n_pick 0), the quantized rows x float32
        [T, 3584], the door. Returns the tag."""
        if not self.any:
            raise RuntimeError("K31 pool: this libcpustage.so has no anytime jobs (rebuild engine/pool)")
        T = int(x.shape[0])
        n = len(picks)
        rows = np.zeros(max(n, 1), dtype=np.int32)
        experts = np.zeros(max(n, 1), dtype=np.int32)
        slots = np.zeros(max(n, 1), dtype=np.int32)
        w = np.zeros(max(n, 1), dtype=np.float32)
        for i, (r, e, s, wt) in enumerate(picks):
            rows[i], experts[i], slots[i], w[i] = int(r), int(e), int(s), float(wt)
        rw = None if roww is None else np.ascontiguousarray(np.asarray(roww, dtype=np.float32).reshape(MAXT))
        xs = np.ascontiguousarray(x, dtype=np.float32)
        return int(self.lib.cpustage_test_post_any(self.addr, seq, layer, T, xs.ctypes.data, n, cap,
                                                   None if rw is None else rw.ctypes.data, rows.ctypes.data,
                                                   experts.ctypes.data, slots.ctypes.data, w.ctypes.data, alpha, beta,
                                                   flags, e_min, n_pick))

    def take(self, seq: int, k: int) -> None:
        """The taker's half: the taken word of seq's slot = seq << 8 | k (release)."""
        self.lib.cpustage_test_take(self.addr, seq, int(k))

    def prog(self, slot: int):
        """The progress word of a slot as (seq, k, final)."""
        v = self.word(OFF_DONE + 128 * slot + PROG_OFF)
        return v >> 8, v & 0x7F, bool(v & 0x80)

    def prefix(self, slot: int, k: int, T: int = MAXT) -> np.ndarray:
        """Prefix k (1-based) of a slot's job: its first T rows as bf16 bits (int16 [T, 3584]), a view."""
        o = OFF_PREFIX + (slot * CAPMAX + k - 1) * PREFIX_BYTES
        return self.u8[o:o + T * H * 2].view(np.int16).reshape(T, H)

    def any_pause(self, where: int, k: int = 0) -> None:
        """Tests: the pool's thread 0 waits at a point of the next anytime job that reaches it (1: after record k's
        progress word; 2: inside record k, between its linears) until any_pause(0) lets it go on."""
        self.lib.cpustage_test_any_pause(int(where), int(k))

    def any_paused(self) -> int:
        """The point the pool waits at (16 where + k), or 0."""
        return int(self.lib.cpustage_test_any_paused())

    def any_order(self, slot: int):
        """(seq, [experts]) of the last anytime job the pool ordered in a slot (read after its done tag)."""
        ex = (ctypes.c_int * CAPMAX)()
        sq = ctypes.c_ulonglong(0)
        n = self.lib.cpustage_test_any_order(int(slot), ex, ctypes.byref(sq))
        return int(sq.value), [int(ex[i]) for i in range(max(0, n))]

    def reset_ring(self, timeout_s: float = 1.0) -> None:
        """A fresh ring: every done line (with an anytime job's progress word), every taken word and the door to 0 (no
        GB300 job may be in flight). A running pool follows the door down (stats()["resets"]); this waits until it
        has, so that a sender starting at sequence number 1 (next_seq()) has its first job served and can never match
        a done tag, progress word or taken word of an earlier job."""
        import time
        before, door_was = self.stats()["resets"], self.door()
        for s in range(NSLOT):
            self.u64[(OFF_DONE + 128 * s) // 8] = 0
            self.u64[(OFF_DONE + 128 * s + 8) // 8] = 0
            self.u64[(OFF_DONE + 128 * s + PROG_OFF) // 8] = 0        # anytime jobs: the progress words, and the
            self.u64[(OFF_TAKEN + 128 * s) // 8] = 0                  # taken words (a stale one would stop a job)
        self.u64[OFF_DOOR // 8] = 0
        if self.started and door_was != 0:
            t0 = time.perf_counter()
            while self.stats()["resets"] == before:
                if time.perf_counter() - t0 > timeout_s:
                    raise RuntimeError("K31 pool: the pool did not follow the door back to 0")
                time.sleep(0.0002)

    def selfcheck(self, layer: int, seed: int = 0, T: int = 5, n: int = 2) -> float:
        """One job of n records of `layer`'s bank through the running pool against run_single on the same records:
        must be bit-equal. Run it before the GB300 sends anything: it posts at next_seq() and then resets the ring
        (reset_ring), so the sender's first job is sequence number 1 again. Returns the job's microseconds as the host
        saw them."""
        import time
        bank, nrec = self.layers[layer]
        if nrec < 1:
            raise RuntimeError(f"K31 pool: layer {layer} has no bank records")
        rng = np.random.default_rng(seed)
        slots = [int(s) for s in rng.integers(0, nrec, size=n)]
        x = (rng.standard_normal((T, H)) * 0.5).astype(np.float32)
        w = np.zeros((n, T), dtype=np.float32)
        for p in range(n):
            w[p, rng.integers(0, T, size=2)] = rng.uniform(0.05, 0.3, size=2)
        base = _ptr(bank)
        want = self.run_single([base + s * self.rec_bytes for s in slots], x, w)
        try:
            t0 = time.perf_counter()
            tg = self.post(self.next_seq(), layer, slots, x, w)
            st = self.wait(tg, 10.0)
            us = (time.perf_counter() - t0) * 1e6
            if st != 0:
                raise RuntimeError(f"K31 pool: self-check job {'timed out' if st is None else 'refused'} (layer "
                                   f"{layer})")
            got = self.result(tg, T)
            if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
                bad = int((got.view(np.uint32) != want.view(np.uint32)).sum())
                raise RuntimeError(f"K31 pool: self-check rows differ from the single-thread kernel ({bad} elements)")
        finally:
            self.reset_ring()
        return us


POOL = None            # the engine's pool once from_env started it (the GB300 side's send / landing take it from here)


def from_env(layers, log=print, fmt: str = K1):
    """The hook's call at bind (after the banks are loaded and pinned): None unless K31_POOL=1, else a started pool
    with every layer's bank registered, kept in POOL for the process's life (its segment and the banks must outlive
    the threads). layers: iterable of (idx, bank_cpu, nrec): bank_cpu a host uint8 [>= nrec, record bytes]
    (st.bank_cpu, nrec = len(st.bank)), or None. fmt: the store's record format (recfmt.fmt(layout))."""
    global POOL
    if os.environ.get("K31_POOL", "0") != "1":
        return None
    if POOL is not None:
        return POOL
    threads = int(os.environ.get("K31_POOL_THREADS", "48"))
    core0 = int(os.environ.get("K31_POOL_CORE0", "24"))
    nice = int(os.environ.get("K31_POOL_NICE", "0"))
    k2_mode = os.environ.get("K31_POOL_K2", "inplace") or "inplace"
    pool = CpuPool(os.environ.get("K31_POOL_LIB") or None, threads, core0, nice, fmt=fmt, k2_mode=k2_mode)
    first = None
    for idx, bank, nrec in layers:
        if bank is not None and nrec > 0:
            if int(bank.shape[0]) < nrec or int(bank.shape[1]) != pool.rec_bytes:
                raise ValueError(f"K31 pool: layer {idx}'s bank {tuple(bank.shape)} does not hold {nrec} {fmt} "
                                 f"records of {pool.rec_bytes} B")
            pool.set_layer(idx, bank, nrec)
            first = idx if first is None else first
    spec = os.environ.get("K31_POOL_HOST_CPUS", "")
    if spec == "-":
        host = None
    elif spec:
        host = parse_cpus(spec)
    else:
        host = os.sched_getaffinity(0) - set(range(core0, core0 + threads))
    if host is not None and not host:
        raise RuntimeError("K31 pool: no CPU left for the engine's own threads")
    pool.start(host)
    POOL = pool
    import atexit
    atexit.register(pool.stop)
    msg = (f"Grace pool: {threads} threads on cores {core0}-{core0 + threads - 1}, {len(pool.layers)} layers' banks "
           f"({fmt}{', scales ' + ('unpacked per job' if k2_mode == 'unpack' else 'read in place') if fmt == K2 else ''}"
           f"), the process's other threads on {_fmt_cpus(host) if host else 'their own sets'}")
    if os.environ.get("K31_POOL_SELFCHECK", "1") == "1" and first is not None:
        msg += f"; self-check on layer {first} bit-equal ({pool.selfcheck(first):.0f} us)"
    log(msg)
    return pool


def _fmt_cpus(cpus) -> str:
    c = sorted(cpus)
    out, i = [], 0
    while i < len(c):
        j = i
        while j + 1 < len(c) and c[j + 1] == c[j] + 1:
            j += 1
        out.append(f"{c[i]}-{c[j]}" if j > i else f"{c[i]}")
        i = j + 1
    return ",".join(out)
