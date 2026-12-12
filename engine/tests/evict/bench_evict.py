"""Whether weights streamed with the L2's evict_first policy leave other lines (data, code) in the L2: for policy none and
evict_first, 12 rounds of [probe 2 MB / a 64 KB kernel] after streams of 40, 100 and 300 MB of fresh weights."""
import ctypes
import statistics

import torch

dev = torch.device("cuda")
l = ctypes.CDLL("/ev/libevict.so")
V, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
l.ev_stream.argtypes = [V, V, L, I, I, V]
l.ev_probe.argtypes = [V, V, I, V]
l.ev_code.argtypes = [V, I, V, V]
W = torch.zeros(8 << 30, dtype=torch.uint8, device=dev)                 # 8 GB of weights
sink = torch.zeros(4, dtype=torch.int32, device=dev)
out = torch.zeros(64, dtype=torch.int64, device=dev)
n = (2 << 20) // 128                                                    # 2 MB, a node per 128 bytes
perm = torch.randperm(n, device=dev)
chain = torch.zeros(n * 32, dtype=torch.int32, device=dev)
chain[perm * 32] = (torch.roll(perm, -1) * 32).int()
st = torch.cuda.current_stream().cuda_stream
pos = [0]
for mb in (0, 40, 100, 300):
    for pol in (0, 1):
        lat, code, strm = [], [], []
        for r in range(14):
            for i in range(8):
                if mb:
                    rows = mb * (1 << 20) // 2048
                    if pos[0] + rows > W.numel() // 2048:
                        pos[0] = 0
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    assert l.ev_stream(st, W.data_ptr() + pos[0] * 2048, rows, pol, 152, sink.data_ptr()) == 0
                    b.record()
                    strm.append((a, b))
                    pos[0] += rows
                if i == 0:
                    assert l.ev_probe(st, chain.data_ptr(), 512, out[32:].data_ptr()) == 0
                assert l.ev_code(st, i, out[i:].data_ptr(), sink.data_ptr()) == 0
            torch.cuda.synchronize()
            if r >= 2:
                o = out.tolist()
                lat.append(o[32] / 512)
                code.extend(o[:8])
        s = statistics.median(a.elapsed_time(b) for a, b in strm) if strm else 0
        print(f"streams of {mb} MB, {'evict_first' if pol else 'no policy'}: probe {statistics.median(lat):.0f} ns a load; 64 KB of code "
              f"{statistics.median(code) / 1e3:.1f} us; a stream {s * 1e3:.0f} us", flush=True)
