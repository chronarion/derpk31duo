"""CPU checks of MM-D's P0 (docs/mmd-design.md: MegaMoE's decode build on K2, overlay/megamoe_k31_mmd), no GPU:
  0. The switch: both MM-D headers without their MM-D blocks (the lines from "// MMD>> K31_MM_D" to "// <<MMD") are
     overlay/megamoe_k31_k2's byte for byte; the blocks are closed and non-empty; a block that ends in "#else" (a
     replacement) is followed, after the replaced lines, by a block that starts with "#endif"; the kernel header
     defaults DRP_MMD to 1, the scheduler header to 0; the K2 headers carry no MM-D text; make_mmd.py writes the
     committed headers.
  1. With nvcc (the image's CUDA 13, the JIT's flags, the served instantiation): DRP_MMD = 0 compiles to K2's code
     (the kernel's .text equal byte for byte); DRP_MMD = 1 compiles, with and without the debug check (DRP_MMD_CHECK).
     Skipped (said so) without nvcc.
  2. The table (k31_engine/mmdtab.py's reference) against the served kernel's semantics, over random calls (T 1-16,
     cut picks, padded rows, a token with every pick cut, staged rows, experts picked by several rows): what each
     consumer reads from the table equals what it reads through the index half today: the L1 epilogue's weight per
     (row, token) (allt_slot's), the L2 epilogue's combine slot, the combine's slot mask, the cleanup's tokens per row,
     the pool blocks (the counts number them in row order, one per row at T <= 16) with create_task's row per block,
     and the host lane's pool blocks.
  python3 tests/test_mm_d_cpu.py      (in the image)"""
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
sys.path.insert(0, ENGINE)
import torch  # noqa: E402

from k31_engine import mmdtab  # noqa: E402

K2INC = os.path.join(ENGINE, "overlay", "megamoe_k31_k2", "include", "deep_gemm")
MMDINC = os.path.join(ENGINE, "overlay", "megamoe_k31_mmd", "include", "deep_gemm")
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
BEGIN, END = "// MMD>> K31_MM_D", "// <<MMD"
DGI = "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include"
NVCC = "/usr/local/cuda/bin/nvcc"
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- 0. the switch
def strip(text):
    out, blocks, inside, cur, bad = [], [], False, [], []
    for ln in text.split("\n"):
        if ln == BEGIN:
            bad += ["nested"] if inside else []
            inside, cur = True, []
        elif ln == END:
            bad += [] if inside and cur else ["empty or unopened"]
            blocks.append(cur)
            inside = False
        elif inside:
            cur.append(ln)
        else:
            out.append(ln)
    return "\n".join(out), blocks, bad + (["unclosed"] if inside else [])


def t_switch():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(ENGINE, "overlay", "make_mmd.py"), K2INC, d], check=True,
                       capture_output=True)
        for rel, default in ((IMPLS, 1), (SCHED, 0)):
            mtext, ktext = open(os.path.join(MMDINC, rel)).read(), open(os.path.join(K2INC, rel)).read()
            check(f"{rel}: make_mmd.py writes the committed header", open(os.path.join(d, rel)).read() == mtext)
            plain, blocks, bad = strip(mtext)
            check(f"{rel}: without its MM-D blocks it is K2's byte for byte", plain == ktext and not bad,
                  f"({len(blocks)} blocks; {bad[:3]})")
            pairs_ok = True
            for i, b in enumerate(blocks):
                if b and b[-1] == "#else":
                    pairs_ok &= i + 1 < len(blocks) and blocks[i + 1] and blocks[i + 1][0] == "#endif"
            dflt = f"#ifndef DRP_MMD\n#define DRP_MMD {default}\n#endif" in mtext
            check(f"{rel}: replacements pair up, DRP_MMD defaults to {default}", pairs_ok and dflt)
            check(f"{rel}: the K2 header has no MM-D text", "MMD" not in ktext and "k31mmd" not in ktext)


def t_constants():
    """The header's k31mmd constants = mmdtab.py's and k31x.py's (layout, flag, control bit, magic, clone slots)."""
    import re
    from k31_engine import k31x
    text = open(os.path.join(MMDINC, SCHED)).read()
    i = text.index("namespace deep_gemm::k31mmd {")
    ns = text[i:text.index("}  // namespace deep_gemm::k31mmd", i)]
    got = {}
    for m in re.finditer(r"\b(k[A-Z]\w*) = ([^;,]+)", ns):
        try:
            got[m.group(1)] = int(eval(m.group(2).replace("ull", "").replace("u", ""), {"kPartOffset": got.get("kPartOffset", 0)}))
        except Exception:                                  # noqa: BLE001
            pass
    want = {"kTokSlotsOff": mmdtab.TOK_SLOTS_OFF, "kRmOff": mmdtab.RM_OFF, "kSlotsOff": mmdtab.SLOTS_OFF,
            "kWOff": mmdtab.W_OFF, "kMaxEntries": mmdtab.MAX_ENTRIES, "kMaxTokens": mmdtab.MAX_TOKENS,
            "kTableBytes": mmdtab.TABLE_BYTES, "kFreshOff": mmdtab.FRESH_OFF, "kK31xOffset": k31x.OFFSET,
            "kPartOffset": k31x.EXT_BYTES,
            "kTableOffset": mmdtab.TABLE_OFFSET, "kMagic": k31x.MAGIC, "kFlag": k31x.MMD, "kCtlBit": k31x.CTL_BIT,
            "kDescOffset": k31x.DESC_OFFSET, "kMaxSMs": k31x.MAX_SMS}
    bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    check("the header's k31mmd constants = mmdtab.py's and k31x.py's", not bad and mmdtab.FLAG == k31x.MMD, f"({bad})")


# ---------------------------------------------------------------- 1. nvcc
def sections(path):
    d = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    out = {}
    for h in hdrs:
        name = d[stro + h[0]: d.index(b"\0", stro + h[0])].decode()
        out[name] = d[h[4]: h[4] + h[5]] if h[1] != 8 else b""
    return out


KERNEL_CU = """
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_situ.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_situ_impl<
        5760, 3584, 3072, 269, 0, 16, 16, 128, 128, 8, 8, 128, 128, 69120, 1105920, 11, 3584, 128, 128, 256, 152, 1,
        0x1p+2f, 0x1.9p+4f, true, cutlass::detail::float_e2m1_unpacksmem_t>);
};
"""
FLAGS = ["--cubin", "--gpu-architecture=sm_103f", "-O3", "--compiler-options=-O3",
         "--ptxas-options=--register-usage-level=10", "-std=c++20", "--compiler-options=-fPIC",
         "--compiler-options=-fconcepts", "--expt-relaxed-constexpr", "--expt-extended-lambda",
         "--diag-suppress=39,161,174,177,186,940", "--compiler-options=-Wno-deprecated-declarations,-Wno-abi"]


def t_compile():
    if not (os.path.exists(NVCC) and os.path.isdir(DGI)):
        print(f"SKIP nvcc checks: no {NVCC} or {DGI} here (run in the kimi-k31 image)", flush=True)
        return
    with tempfile.TemporaryDirectory() as d:
        jobs = {}
        for tag, inc, mmd in (("k2", K2INC, None), ("mmd-0", MMDINC, "0"), ("mmd-1", MMDINC, "1"),
                              ("mmd-check", MMDINC, "1\n#define DRP_MMD_CHECK 1")):
            root = os.path.join(d, tag)
            shutil.copytree(DGI, os.path.join(root, "inc"))
            for rel in (IMPLS, SCHED):
                shutil.copyfile(os.path.join(inc, rel), os.path.join(root, "inc", "deep_gemm", rel))
            src = os.path.join(root, "kernel.cu")
            open(src, "w").write((f"#define DRP_MMD {mmd}\n" if mmd is not None else "") + KERNEL_CU)
            jobs[tag] = (subprocess.Popen([NVCC, src, "--output-file", os.path.join(root, "k.cubin"), *FLAGS,
                                           "--include-path", os.path.join(root, "inc")],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), root)
        text = {}
        for tag, (p, root) in jobs.items():
            out, _ = p.communicate(timeout=1800)
            ok = p.returncode == 0
            if ok:
                secs = sections(os.path.join(root, "k.cubin"))
                text[tag] = b"".join(v for k, v in sorted(secs.items()) if k.startswith(".text"))
                kern = max((len(v), k) for k, v in secs.items() if k.startswith(".text"))
                others = sum(len(v) for k, v in secs.items() if k.startswith(".text") and k != kern[1])
                print(f"INFO {tag}: the kernel's own code {kern[0]} bytes, out-of-line functions {others}", flush=True)
            check(f"nvcc compiles the served instantiation ({tag})", ok,
                  f"({len(text.get(tag, b''))} bytes of code)" if ok else out[-800:])
        if "k2" in text and "mmd-0" in text:
            check("DRP_MMD = 0: the kernel's code equals K2's byte for byte", text["k2"] == text["mmd-0"],
                  f"({len(text['k2'])} / {len(text['mmd-0'])} bytes)")
        if "k2" in text and "mmd-1" in text:
            print(f"INFO DRP_MMD = 1: {len(text['mmd-1']) - len(text['k2']):+d} bytes of code against K2", flush=True)


# ---------------------------------------------------------------- 2. the table against the served semantics
def served(rows, w, T, num_host):
    """What the served kernel's consumers read through the index half (fast dispatch, the all-token head)."""
    cnt = {}
    for t in range(T):
        for k in range(16):
            r = int(rows[t][k])
            if r >= 0:
                cnt[r] = cnt.get(r, 0) + 1
    order = sorted(cnt)                              # the counts number pool blocks in row order (ceil(c / 16) = 1)

    def allt_slot(token, row):                       # the kernel's lambda: the last k whose id is the row
        slot = 16
        if token < T:
            for k in range(16):
                if int(rows[token][k]) == row:
                    slot = k
        return slot
    l1w = {(r, t): (w[t][allt_slot(t, r)] if allt_slot(t, r) < 16 else 0.0) for r in order for t in range(16)}
    l2s = {(r, t): allt_slot(t, r) for r in order for t in range(16)}
    comb = [sum(1 << k for k in range(16) if int(rows[t][k]) >= 0) if t < T else 0 for t in range(16)]
    return {"order": order, "cnt": cnt, "l1w": l1w, "l2s": l2s, "comb": comb,
            "host_blocks": sum(1 for r in order if r < num_host)}


def call(rng, T, n_rows=269, num_host=128, cut=0.2, pad_rows=(), all_cut=None, hot=40):
    """One call's picks: 16 distinct experts per token mapped to rows (some cut), hot experts shared across tokens."""
    rows = [[-1] * 16 for _ in range(T)]
    w = torch.rand((T, 16), generator=torch.Generator().manual_seed(rng.randrange(1 << 30)))
    pool = rng.sample(range(n_rows), min(n_rows, hot))
    for t in range(T):
        if t in pad_rows:
            continue
        picks = rng.sample(pool, 16) if rng.random() < 0.7 else rng.sample(range(n_rows), 16)
        for k in range(16):
            rows[t][k] = -1 if (t == all_cut or rng.random() < cut) else picks[k]
    for t in pad_rows:
        w[t] = 0.0
    return torch.tensor(rows, dtype=torch.int32), w


def t_table():
    rng = random.Random(7)
    cases = [(T, {}) for T in (1, 2, 5, 8, 16) for _ in range(40)]
    cases += [(5, {"pad_rows": (3, 4)}), (8, {"all_cut": 2}), (16, {"cut": 0.0, "hot": 300}), (1, {"cut": 1.0}),
              (16, {"num_host": 0}), (16, {"num_host": 269}), (3, {"hot": 16, "cut": 0.0})]
    bad = []
    for T, kw in cases:
        num_host = kw.get("num_host", 128)
        rows, w = call(rng, T, **kw)
        tb = mmdtab.parse(mmdtab.build(rows, w, num_host, seq=T))
        s = served(rows.tolist(), w, T, num_host)
        errs = []
        if tb["n"] != len(s["order"]) or tb["rows"] != s["order"] or tb["T"] != T:
            errs.append("entries / pool blocks")
        for i, r in enumerate(tb["rows"][:tb["n"]]):
            if bin(tb["masks"][i]).count("1") != s["cnt"][r]:
                errs.append(f"tokens of row {r}")
            for t in range(16):
                routed = (tb["masks"][i] >> t) & 1
                slot = (tb["slots"][i] >> (4 * t)) & 15 if routed else 16
                if slot != s["l2s"][(r, t)]:
                    errs.append(f"L2 slot ({r}, {t})")
                ref = torch.tensor(float(s["l1w"][(r, t)]), dtype=torch.float32)
                if not torch.equal(tb["w"][i, t].view(torch.int32), ref.view(torch.int32)):
                    errs.append(f"L1 weight ({r}, {t})")
        if tb["tok_slots"] != s["comb"]:
            errs.append("combine masks")
        if tb["D"] != s["host_blocks"]:
            errs.append("host blocks")
        if errs:
            bad.append((T, kw, errs[:4]))
    check(f"the table gives every consumer the served value ({len(cases)} calls: T 1-16, cut picks, padded rows, a "
          f"token with every pick cut, staged rows, shared experts)", not bad, f"({bad[:2]})")
    tb = mmdtab.parse(mmdtab.build(torch.full((4, 16), -1, dtype=torch.int32), torch.zeros(4, 16), 128))
    check("a call without a MegaMoE row: no entry, empty masks", tb["n"] == 0 and tb["tok_slots"] == [0] * 16)


t_switch()
t_constants()
t_table()
t_compile()
print(f"MM-D CPU TEST: {'PASS' if not fails else 'FAIL ' + str(fails)}")
sys.exit(1 if fails else 0)
