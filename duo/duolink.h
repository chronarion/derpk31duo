// libduolink: two-station transport for the duo. GPU kernels on one station write messages into HBM slots on the
// other through the stations' ConnectX NICs (RoCE v2, RC queue pairs), the GPU memory registered as plain dma-buf
// regions. A kernel never talks to the NIC: it writes the message into its send slot (payload then a 16-byte trailer
// {seq, len, tag}), then rings a doorbell word in pinned host memory; one spinning proxy thread per station sees the
// doorbell and posts the RDMA write; the receiving kernel spins on the trailer's seq in its own HBM.
//
//   duo_dev    one NIC port (ibv context and protection domain)
//   duo_mr     a registered region: GPU memory through dma-buf (duo_reg_gpu) or host memory (duo_reg_host)
//   duo_qp     one RC queue pair with its own completion queue, connected to the peer's through a TCP socket
//              (duo_qp_connect) or to itself (duo_qp_loopback: the NIC's loopback on one station)
//   duo_chan   one message route: source region on this station, destination address + rkey on the peer, the queue
//              pair that carries it, and the doorbell the kernel rings
//   duo_proxy  the thread that watches the doorbells and posts the writes (pinned to one core)
//
// No CUDA toolkit is needed to build or load the library: duo_reg_gpu finds cuMemGetHandleForAddressRange in the
// process's libcuda.so.1 at run time.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct duo_dev duo_dev;
typedef struct duo_qp duo_qp;
typedef struct duo_proxy duo_proxy;

typedef struct duo_mr {
  void *addr;        // local address (device pointer for GPU memory)
  size_t len;
  uint32_t lkey, rkey;
  void *ibv_mr;      // struct ibv_mr *
} duo_mr;

// what one side tells the other at connect time
typedef struct duo_remote {
  uint64_t addr;     // the peer's region (base of what it registered for us)
  uint64_t len;
  uint32_t rkey;
  uint32_t qpn, psn;
  uint8_t gid[16];
} duo_remote;

// A doorbell (in pinned host memory, written by a GPU kernel): the kernel writes len, src_off and dst_off, then seq
// after a system-scope fence; the proxy posts one RDMA write of len bytes when seq changes. A doorbell carries one
// message at a time: the kernel rings it again only after the proxy consumed the earlier ring. A ping-pong protocol
// guarantees that by itself (the message's answer came back); others wait for ack, which the proxy sets to the ring's
// seq once it has read the descriptor (the lockstep's k_x_send: a station ahead of its peer would otherwise ring the
// next layer over an unread one, and that layer's message would never leave).
typedef struct duo_bell {
  volatile uint64_t seq;
  volatile uint32_t len;
  volatile uint32_t src_off;  // offset of the message in the channel's source region
  volatile uint64_t dst_off;  // offset in the peer's region
  volatile uint64_t ack;      // the last seq whose descriptor the proxy has read (the proxy writes it)
  uint64_t pad[4];            // one 64-byte line per doorbell
} duo_bell;

typedef struct duo_chan {
  duo_qp *qp;
  const duo_mr *src;          // source region on this station
  uint64_t dst_addr;          // the peer's region base
  uint32_t rkey;
  duo_bell *bell;             // host pointer of the doorbell
  uint32_t ring;              // 0: one descriptor in the bell, acknowledged per ring; K: a ring of K duo_desc after the
                              // bell's line, the r-th ring's at (r - 1) % K: the proxy posts every ring from its last
                              // to the bell's value, then writes ack (the sender reads ack only when K rings ahead).
                              // K | DUO_RING_WORD: word mode (below)
  uint32_t part;              // ring mode: 0, or the payload bytes behind each of the up to 16 part flags (uint64) after the
                              // descriptors: a ring whose flags all hold its number is posted before the bell says so
                              // (word mode: each part's flag holds the ring's word instead of its number)
} duo_chan;

// Word mode (K31_LS_WORD; round 12): a ring is ONE 64-bit store, into the first word of descriptor slot (r - 1) % K (r:
// the channel's rings so far, counted from 1). The word says everything the proxy needs, so nothing else of the ring is
// in host memory and no system fence orders host stores: the sender releases the message at device scope and stores
// the word (or stores it with st.async.release.sys). The bell's own seq stays as it was when the proxy started; ack as
// in ring mode. A message's offset in the source region is its offset in the peer's region (every ring channel's is).
// With part flags, every part stores the ring's word as its flag when its bytes are released (the proxy posts when all
// hold it), and the last of them stores the slot's word behind their ticket, for a proxy that fell behind.
//   bits 63..56  r mod 256           (a slot's older word, K rings back, never matches: K <= 128)
//   bits 55..32  the message's bytes / 16 (16 B .. 256 MiB - 16 B)
//   bits 31..0   the message's offset in both regions (bytes)
#define DUO_RING_WORD 0x80000000u     // duo_chan.ring / a send kernel's ring_k: word mode
#define DUO_RING_ASYNC 0x40000000u    // a send kernel's ring_k: the word by st.async.release.sys (else fence.release.gpu,
                                      // then st.relaxed.sys); the proxy does not look at it
#define DUO_RING_K(x) ((x) & 0xffffu)
// (a macro: device code builds the word too)
#define DUO_RING_WORDV(r, len, off) \
  ((((uint64_t)(r) & 0xffull) << 56) | ((((uint64_t)(len) >> 4) & 0xffffffull) << 32) | ((uint64_t)(off) & 0xffffffffull))

typedef struct duo_desc {     // a descriptor of a ring-mode channel (16 B)
  volatile uint32_t len;
  volatile uint32_t src_off;
  volatile uint64_t dst_off;
} duo_desc;

// multi-peer 1 -> P fan-out (N-way lockstep, N <= 8): one doorbell replicates each write to ndests peers (each dest may
// ride a distinct RDMA device / protection domain with its own src MR and rkey)
#define DUO_MAX_PEERS 7

typedef struct duo_dest {
  duo_qp *qp;
  const duo_mr *src;          // source region registered on this qp's duo_dev
  uint64_t dst_addr;          // this peer's landing region base
  uint32_t rkey;
} duo_dest;

typedef struct duo_chan2 {
  duo_dest dests[DUO_MAX_PEERS];
  int ndests;                 // 1 .. DUO_MAX_PEERS
  duo_bell *bell;             // host pointer of the doorbell
  uint32_t ring;              // 0 or K (ring of K duo_desc after the bell's line); K | DUO_RING_WORD: word mode (above)
  uint32_t part;              // ring mode: 0, or payload bytes behind each part flag
} duo_chan2;

// dev: the RDMA device (e.g. "mlx5_1"); port 1; gid_index: its RoCE v2 IPv4 entry (duo/rdmaaddr.py finds both)
duo_dev *duo_dev_open(const char *name, int port, int gid_index);
void duo_dev_close(duo_dev *d);
const uint8_t *duo_dev_gid(duo_dev *d);                               // 16 bytes
int duo_reg_gpu(duo_dev *d, void *dptr, size_t len, duo_mr *out);    // GPU memory via dma-buf (64 KiB aligned)
int duo_reg_host(duo_dev *d, void *hptr, size_t len, duo_mr *out);   // host memory (pinned by the registration)
// K31_LS_DD (duolink.cc): 1 = GPU memory through the NIC's Data Direct function, falling back to plain dma-buf;
// 2 = Data Direct or fail. duo_dd_query: 1 the device has one (sysfs path in buf), 0 this libmlx5 cannot
// say, -1 none; duo_dd_counts: this process's GPU registrations through Data Direct and plain, the last errno
int duo_dd_query(duo_dev *d, char *buf, int len);
void duo_dd_counts(long long *dd, long long *plain, int *last_errno);
void duo_dereg(duo_mr *m);

duo_qp *duo_qp_create(duo_dev *d, int max_wr);
// 1.9.1: ibv_query_qp_data_in_order's answer for RDMA writes into this queue pair, read at RTS (-1: not offered there)
int duo_qp_in_order(duo_qp *q);
// 2.0 (G, information only): the card's own answer, read through DEVX: *qpc the queue pair context's data_in_order bit,
// *cap the device's qp_data_in_order capability (1 / 0; -1 not read); how: where they were read (this queue pair, or a
// probe queue pair of the same port on a DEVX context), or why not. Returns 1 when *qpc was read
int duo_qp_card_order(duo_qp *q, int *qpc, int *cap, char *how, int len);
// exchange queue pair and region info over a connected TCP socket and move the queue pair to RTS. `local` is the
// region the peer may write into and read from (NULL: none); the peer's comes back in *remote.
int duo_qp_connect(duo_qp *q, int sock, const duo_mr *local, duo_remote *remote);
// connect a queue pair to itself (the NIC's loopback on one station)
int duo_qp_loopback(duo_qp *q);
void duo_qp_destroy(duo_qp *q);

// one RDMA write: len bytes from src + src_off to the peer's dst_addr. signaled: ask for a completion (every 32nd
// post is signaled anyway, and at most 4 signaled posts are left outstanding, so the send queue never fills)
int duo_write(duo_qp *q, const duo_mr *src, uint64_t src_off, uint64_t dst_addr, uint32_t rkey, uint32_t len,
              int signaled);
// one RDMA read (always signaled): len bytes from the peer's src_addr into dst + dst_off
int duo_read(duo_qp *q, const duo_mr *dst, uint64_t dst_off, uint64_t src_addr, uint32_t rkey, uint32_t len);
// reap completions without waiting; returns how many (-1 on an error completion: duo_err says which)
int duo_poll(duo_qp *q);
// signaled posts not yet reaped
int duo_inflight(duo_qp *q);

// the proxy: watches chans[i].bell and posts the writes; spins on `core` (-1: no pinning)
duo_proxy *duo_proxy_start(const duo_chan *chans, int nchans, int core);
// multi-peer fan-out proxy: watches chans[i].bell and posts each write to dests[0..ndests-1]
duo_proxy *duo_proxy_start_fanout(const duo_chan2 *chans, int nchans, int core);
int duo_chan2_size(void);
uint64_t duo_proxy_posts(duo_proxy *p);   // writes posted so far
int duo_proxy_failed(duo_proxy *p);       // 1 after a failed post (the proxy then stops)
// 2.0, tests only: the n-th message from now on to the peer's region offset dst_off leaves without its first skip bytes
// (a torn landing made on purpose; n 0 disarms; arm while the channel is quiet); duo_proxy_tears: how many were made
void duo_proxy_tear(duo_proxy *p, uint64_t dst_off, uint32_t skip, uint64_t n);
uint64_t duo_proxy_tears(duo_proxy *p);
void duo_proxy_stop(duo_proxy *p);

// TCP helpers: listen on addr:port (addr NULL: any) and accept one peer within timeout_s, or connect to host:port
// (retrying for up to timeout_s)
int duo_tcp_accept(const char *addr, int port, int timeout_s);
int duo_tcp_connect(const char *host, int port, int timeout_s);
// exchange n bytes both ways
int duo_tcp_swap(int sock, const void *mine, void *theirs, size_t n);

const char *duo_err(void);   // the last error (per thread)

#ifdef __cplusplus
}
#endif
