// libduolink: see duolink.h.
#include "duolink.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <vector>

static thread_local char g_err[512];

static int fail(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_err, sizeof g_err, fmt, ap);
  va_end(ap);
  return -1;
}

extern "C" const char *duo_err(void) { return g_err; }

struct duo_dev {
  struct ibv_context *ctx = nullptr;
  struct ibv_pd *pd = nullptr;
  int port = 1, gid_index = 0;
  union ibv_gid gid;
  enum ibv_mtu mtu = IBV_MTU_4096;
};

struct duo_qp {
  duo_dev *d = nullptr;
  struct ibv_cq *cq = nullptr;
  struct ibv_qp *qp = nullptr;
  uint32_t psn = 0;
  int unsignaled = 0;     // posts since the last signaled one
  int inflight = 0;       // signaled posts not yet reaped
  int in_order = -2;      // (1.9.1) RDMA write data placement: ibv_query_qp_data_in_order's caps (-1: not offered)
};

// 1.9.1 (the receive's premise, docs/word-ring.md): every exchange polls the last 8 bytes of one RDMA write and then reads
// the bytes before them, which needs the responder to place a write's data in order. ibv_query_qp_data_in_order (rdma-core
// 41 and later) says so per queue pair and opcode: bit 0 the whole message, bit 1 only 128-byte aligned pieces. It is looked
// up at run time, so an older libibverbs still builds and runs (-1: not offered there).
#ifndef IBV_QUERY_QP_DATA_IN_ORDER_RETURN_CAPS
#define K31_QDIO_RETURN_CAPS 1u
#else
#define K31_QDIO_RETURN_CAPS IBV_QUERY_QP_DATA_IN_ORDER_RETURN_CAPS
#endif
static int data_in_order(struct ibv_qp *qp) {
  typedef int (*qdio_t)(struct ibv_qp *, enum ibv_wr_opcode, uint32_t);
  static qdio_t f = (qdio_t)dlsym(RTLD_DEFAULT, "ibv_query_qp_data_in_order");
  return f != nullptr ? f(qp, IBV_WR_RDMA_WRITE, K31_QDIO_RETURN_CAPS) : -1;
}
extern "C" int duo_qp_in_order(duo_qp *q) { return q != nullptr ? q->in_order : -2; }

extern "C" duo_dev *duo_dev_open(const char *name, int port, int gid_index) {
  int n = 0;
  struct ibv_device **list = ibv_get_device_list(&n);
  if (!list) {
    fail("ibv_get_device_list: %s", strerror(errno));
    return nullptr;
  }
  struct ibv_device *dev = nullptr;
  for (int i = 0; i < n; i++)
    if (!strcmp(ibv_get_device_name(list[i]), name)) dev = list[i];
  if (!dev) {
    ibv_free_device_list(list);
    fail("no RDMA device %s (%d devices visible)", name, n);
    return nullptr;
  }
  duo_dev *d = new duo_dev();
  d->port = port;
  d->gid_index = gid_index;
  d->ctx = ibv_open_device(dev);
  ibv_free_device_list(list);
  struct ibv_port_attr pa;
  if (!d->ctx) {
    fail("ibv_open_device %s: %s", name, strerror(errno));
  } else if (ibv_query_port(d->ctx, port, &pa)) {
    fail("ibv_query_port %s:%d", name, port);
  } else if (pa.state != IBV_PORT_ACTIVE) {
    fail("%s port %d is not active", name, port);
  } else if (ibv_query_gid(d->ctx, port, gid_index, &d->gid)) {
    fail("ibv_query_gid %s:%d index %d", name, port, gid_index);
  } else if (!(d->pd = ibv_alloc_pd(d->ctx))) {
    fail("ibv_alloc_pd: %s", strerror(errno));
  } else {
    d->mtu = pa.active_mtu < IBV_MTU_4096 ? pa.active_mtu : IBV_MTU_4096;
    return d;
  }
  duo_dev_close(d);
  return nullptr;
}

extern "C" void duo_dev_close(duo_dev *d) {
  if (!d) return;
  if (d->pd) ibv_dealloc_pd(d->pd);
  if (d->ctx) ibv_close_device(d->ctx);
  delete d;
}

extern "C" const uint8_t *duo_dev_gid(duo_dev *d) { return d->gid.raw; }

static const int ACCESS = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

// K31_LS_DD (Data Direct, ConnectX-8): 1 = register GPU memory through the NIC's Data Direct PCIe function (the one on
// the GPU's own switch, beside it) with mlx5dv_reg_dmabuf_mr(..., MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT), else the
// plain dma-buf registration; 2 = Data Direct or fail; 0 / unset = plain. The function exists from rdma-core 54 (the
// hosts' 58; the image has 50): it is looked up at run time in the process's libmlx5.so.1, so the library builds
// against the image's headers, and a process given the host's rdma-core (k31.sh / ut.sh mount it at /hostrdma and put
// it first on LD_LIBRARY_PATH with K31_LS_DD) finds it. duo_dd_query says whether a device has a Data Direct
// function, duo_dd_counts how this process registered its GPU memory.
typedef struct ibv_mr *(*dv_reg_fn)(struct ibv_pd *pd, uint64_t offset, size_t length, uint64_t iova, int fd,
                                    int access, int mlx5_access);
typedef int (*dv_path_fn)(struct ibv_context *context, char *buf, size_t buf_len);
static dv_reg_fn dv_reg = nullptr;
static dv_path_fn dv_path = nullptr;
// 2.0 (G): DEVX, looked up the same way (rdma-core 21 and later), for the card's own answer to the ordering question
// (duo_qp_card_order). mlx5dv_context_attr: flags, comp_mask, then (rdma-core 58) fds, read only under its comp_mask bit
struct k31_dv_ctx_attr {
  uint32_t flags;
  uint64_t comp_mask;
  void *fds;
};
static const uint32_t K31_DV_CTX_DEVX = 1u << 0;            // MLX5DV_CONTEXT_FLAGS_DEVX (mlx5dv.h)
typedef struct ibv_context *(*dv_open_fn)(struct ibv_device *device, struct k31_dv_ctx_attr *attr);
typedef int (*dv_gcmd_fn)(struct ibv_context *context, const void *in, size_t inlen, void *out, size_t outlen);
typedef int (*dv_qpq_fn)(struct ibv_qp *qp, const void *in, size_t inlen, void *out, size_t outlen);
static dv_open_fn dv_open = nullptr;
static dv_gcmd_fn dv_gcmd = nullptr;
static dv_qpq_fn dv_qpq = nullptr;
static pthread_once_t dv_once = PTHREAD_ONCE_INIT;
static const int DV_DATA_DIRECT = 1 << 0;                 // MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT (mlx5_api.h)
static std::atomic<long long> g_dd_regs{0}, g_plain_regs{0};
static std::atomic<int> g_dd_errno{0};
// One way into this process's GPU memory, never both: NVIDIA documents Data Direct and the plain path as separate
// ordering domains, so a station whose regions mixed them could see one message's data land after its doorbell. The
// first GPU registration under K31_LS_DD=1 decides (1: every region through Data Direct, 0: every region plain); a later
// region that cannot go the decided way fails the registration instead of going the other one.
static std::atomic<int> g_dd_way{-1};
static pthread_mutex_t g_dd_mu = PTHREAD_MUTEX_INITIALIZER;

static void dv_load_once() {
  void *h = dlopen("libmlx5.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!h) return;
  dv_reg = (dv_reg_fn)dlsym(h, "mlx5dv_reg_dmabuf_mr");
  dv_path = (dv_path_fn)dlsym(h, "mlx5dv_get_data_direct_sysfs_path");
  dv_open = (dv_open_fn)dlsym(h, "mlx5dv_open_device");
  dv_gcmd = (dv_gcmd_fn)dlsym(h, "mlx5dv_devx_general_cmd");
  dv_qpq = (dv_qpq_fn)dlsym(h, "mlx5dv_devx_qp_query");
}

static void dv_load() { pthread_once(&dv_once, dv_load_once); }   // (two stations' threads in one test process)

static int dd_mode() {
  const char *e = getenv("K31_LS_DD");
  return e ? atoi(e) : 0;
}

// 1: the device has a Data Direct function (its sysfs path in buf); 0: this libmlx5 cannot say (rdma-core < 54);
// -1: no Data Direct function for this device (errno's text in buf)
extern "C" int duo_dd_query(duo_dev *d, char *buf, int len) {
  dv_load();
  if (!dv_path) {
    snprintf(buf, len, "no mlx5dv_get_data_direct_sysfs_path in this libmlx5");
    return 0;
  }
  if (dv_path(d->ctx, buf, (size_t)len) == 0) return 1;
  snprintf(buf, len, "%s", strerror(errno));
  return -1;
}

// this process's GPU registrations so far: through Data Direct, plain; the last Data Direct failure's errno (0: none)
extern "C" void duo_dd_counts(long long *dd, long long *plain, int *last_errno) {
  *dd = g_dd_regs.load();
  *plain = g_plain_regs.load();
  *last_errno = g_dd_errno.load();
}

// the way this process decided at its first GPU registration: 1 Data Direct, 0 plain, -1 none yet
extern "C" int duo_dd_way() { return g_dd_way.load(); }

static int reg_gpu_one(duo_dev *d, void *dptr, size_t len, duo_mr *out, int way);

// cuMemGetHandleForAddressRange(void *handle, CUdeviceptr, size_t, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1, flags)
typedef int (*get_handle_fn)(void *handle, unsigned long long dptr, size_t size, int type, unsigned long long flags);
typedef int (*err_str_fn)(int res, const char **s);

extern "C" int duo_reg_gpu(duo_dev *d, void *dptr, size_t len, duo_mr *out) {
  if (dd_mode() == 0) return reg_gpu_one(d, dptr, len, out, 0);
  int way = g_dd_way.load();
  if (way >= 0) return reg_gpu_one(d, dptr, len, out, way);
  pthread_mutex_lock(&g_dd_mu);                 // (the first registration decides, also with two stations' threads)
  way = g_dd_way.load();
  int r;
  if (way >= 0) {
    r = reg_gpu_one(d, dptr, len, out, way);
  } else {
    long long before = g_dd_regs.load();
    r = reg_gpu_one(d, dptr, len, out, -1);
    if (r == 0) g_dd_way = g_dd_regs.load() > before ? 1 : 0;
  }
  pthread_mutex_unlock(&g_dd_mu);
  return r;
}

// way: -1 undecided (Data Direct if it works, else plain), 1 Data Direct only, 0 plain only
static int reg_gpu_one(duo_dev *d, void *dptr, size_t len, duo_mr *out, int way) {
  static get_handle_fn get_handle = nullptr;
  static err_str_fn err_str = nullptr;
  if (!get_handle) {
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_NOW);
    if (h) {
      get_handle = (get_handle_fn)dlsym(h, "cuMemGetHandleForAddressRange");
      err_str = (err_str_fn)dlsym(h, "cuGetErrorString");
    }
    if (!get_handle) return fail("libcuda.so.1 with cuMemGetHandleForAddressRange not found");
  }
  int fd = -1;
  const int dd = way == 0 ? 0 : dd_mode();   // (plain decided: as K31_LS_DD=0)
  const int must = way == 1 || dd >= 2;      // (Data Direct decided, or K31_LS_DD=2: no plain fallback)
  // Data Direct needs the buffer's addresses in the GPU's PCIe window (CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE): the
  // default ones are the CPU's view of GPU memory, and the NIC's Data Direct function reaches those only through its
  // switch's narrow link up to the CPU (0.2 GB/s)
  bool pcie = dd != 0;
  int r = get_handle(&fd, (unsigned long long)dptr, len, 1, pcie ? 1ull : 0ull);
  if (pcie && (r != 0 || fd < 0) && must)
    return fail("Data Direct: no PCIe addresses for %p (%zu bytes), and this station's earlier regions went through "
                "Data Direct: the two ways must not be mixed", dptr, len);
  if (pcie && (r != 0 || fd < 0)) {            // (no such addresses: the plain registration below, not a slow Data Direct)
    pcie = false;
    g_dd_errno = EOPNOTSUPP;
    fd = -1;
    r = get_handle(&fd, (unsigned long long)dptr, len, 1, 0);
  }
  if (r != 0 || fd < 0) {
    const char *s = nullptr;
    if (err_str) err_str(r, &s);
    return fail("cuMemGetHandleForAddressRange(%p, %zu): %s (%d; address and length must be 64 KiB aligned)", dptr,
                len, s ? s : "?", r);
  }
  struct ibv_mr *mr = nullptr;
  if (dd) {                                     // K31_LS_DD: through the NIC's Data Direct function first
    dv_load();
    if (!pcie) {
    } else if (dv_reg) {
      mr = dv_reg(d->pd, 0, len, (uint64_t)dptr, fd, ACCESS, DV_DATA_DIRECT);
      if (mr) g_dd_regs++;
      else g_dd_errno = errno;
    } else {
      g_dd_errno = ENOSYS;                      // this process's libmlx5 has no mlx5dv_reg_dmabuf_mr (rdma-core < 54)
    }
    if (!mr && must) {
      close(fd);
      return fail("%s: Data Direct registration of %p (%zu bytes) failed: %s", dd >= 2 ? "K31_LS_DD=2" :
                  "this station's earlier regions went through Data Direct, so this one must too", dptr, len,
                  g_dd_errno == ENOSYS ? "no mlx5dv_reg_dmabuf_mr in this libmlx5" : strerror(g_dd_errno));
    }
  }
  if (!mr) {
    if (dd) {                                   // (the plain registration takes the default addresses)
      close(fd);
      fd = -1;
      r = get_handle(&fd, (unsigned long long)dptr, len, 1, 0);
      if (r != 0 || fd < 0) return fail("cuMemGetHandleForAddressRange(%p, %zu): %d", dptr, len, r);
    }
    mr = ibv_reg_dmabuf_mr(d->pd, 0, len, (uint64_t)dptr, fd, ACCESS);
    if (mr) g_plain_regs++;
  }
  close(fd);
  if (!mr) return fail("ibv_reg_dmabuf_mr(%p, %zu): %s", dptr, len, strerror(errno));
  out->addr = dptr;
  out->len = len;
  out->lkey = mr->lkey;
  out->rkey = mr->rkey;
  out->ibv_mr = mr;
  return 0;
}

extern "C" int duo_reg_host(duo_dev *d, void *hptr, size_t len, duo_mr *out) {
  struct ibv_mr *mr = ibv_reg_mr(d->pd, hptr, len, ACCESS);
  if (!mr) return fail("ibv_reg_mr(%p, %zu): %s", hptr, len, strerror(errno));
  out->addr = hptr;
  out->len = len;
  out->lkey = mr->lkey;
  out->rkey = mr->rkey;
  out->ibv_mr = mr;
  return 0;
}

extern "C" void duo_dereg(duo_mr *m) {
  if (m && m->ibv_mr) ibv_dereg_mr((struct ibv_mr *)m->ibv_mr);
  if (m) m->ibv_mr = nullptr;
}

extern "C" duo_qp *duo_qp_create(duo_dev *d, int max_wr) {
  duo_qp *q = new duo_qp();
  q->d = d;
  q->cq = ibv_create_cq(d->ctx, 2 * max_wr + 16, nullptr, nullptr, 0);
  if (!q->cq) {
    fail("ibv_create_cq: %s", strerror(errno));
    delete q;
    return nullptr;
  }
  struct ibv_qp_init_attr ia;
  memset(&ia, 0, sizeof ia);
  ia.send_cq = q->cq;
  ia.recv_cq = q->cq;
  ia.cap.max_send_wr = max_wr;
  ia.cap.max_recv_wr = 1;
  ia.cap.max_send_sge = 1;
  ia.cap.max_recv_sge = 1;
  ia.qp_type = IBV_QPT_RC;
  ia.sq_sig_all = 0;
  q->qp = ibv_create_qp(d->pd, &ia);
  if (!q->qp) {
    fail("ibv_create_qp: %s", strerror(errno));
    duo_qp_destroy(q);
    return nullptr;
  }
  struct ibv_qp_attr a;
  memset(&a, 0, sizeof a);
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = d->port;
  a.qp_access_flags = ACCESS;
  if (ibv_modify_qp(q->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
    fail("ibv_modify_qp INIT: %s", strerror(errno));
    duo_qp_destroy(q);
    return nullptr;
  }
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  q->psn = (uint32_t)(ts.tv_nsec ^ (ts.tv_sec << 12) ^ q->qp->qp_num) & 0xffffff;
  return q;
}

static int to_rts(duo_qp *q, uint32_t qpn, uint32_t psn, const uint8_t *gid) {
  duo_dev *d = q->d;
  struct ibv_qp_attr a;
  memset(&a, 0, sizeof a);
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = d->mtu;
  a.dest_qp_num = qpn;
  a.rq_psn = psn;
  a.max_dest_rd_atomic = 16;
  a.min_rnr_timer = 12;
  a.ah_attr.is_global = 1;
  memcpy(a.ah_attr.grh.dgid.raw, gid, 16);
  a.ah_attr.grh.sgid_index = d->gid_index;
  a.ah_attr.grh.hop_limit = 64;
  a.ah_attr.port_num = d->port;
  if (ibv_modify_qp(q->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                   IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    return fail("ibv_modify_qp RTR: %s", strerror(errno));
  memset(&a, 0, sizeof a);
  a.qp_state = IBV_QPS_RTS;
  a.timeout = 14;
  a.retry_cnt = 7;
  a.rnr_retry = 7;
  a.sq_psn = q->psn;
  a.max_rd_atomic = 16;
  if (ibv_modify_qp(q->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                   IBV_QP_MAX_QP_RD_ATOMIC))
    return fail("ibv_modify_qp RTS: %s", strerror(errno));
  q->in_order = data_in_order(q->qp);                 // (1.9.1: read by duolink.py's qp(), logged by the caller)
  return 0;
}

extern "C" int duo_qp_connect(duo_qp *q, int sock, const duo_mr *local, duo_remote *remote) {
  duo_remote mine;
  memset(&mine, 0, sizeof mine);
  if (local) {
    mine.addr = (uint64_t)local->addr;
    mine.len = local->len;
    mine.rkey = local->rkey;
  }
  mine.qpn = q->qp->qp_num;
  mine.psn = q->psn;
  memcpy(mine.gid, q->d->gid.raw, 16);
  duo_remote theirs;
  if (duo_tcp_swap(sock, &mine, &theirs, sizeof mine)) return -1;
  if (remote) *remote = theirs;
  return to_rts(q, theirs.qpn, theirs.psn, theirs.gid);
}

extern "C" int duo_qp_loopback(duo_qp *q) { return to_rts(q, q->qp->qp_num, q->psn, q->d->gid.raw); }

extern "C" void duo_qp_destroy(duo_qp *q) {
  if (!q) return;
  if (q->qp) ibv_destroy_qp(q->qp);
  if (q->cq) ibv_destroy_cq(q->cq);
  delete q;
}

// ------------------------------------------------------------------------------------ 2.0 (G): the card's answer
// ibv_query_qp_data_in_order answers 0 on any non-x86 host before rdma-core 60 without asking the card (libibverbs/
// verbs.c: "only supported for x86 architectures"), so the start-up line reads "no guarantee" on Grace whatever the card
// does. mlx5 itself answers from two bits read through DEVX, which this reads directly (information only: nothing in
// the exchanges depends on it): the device's qp_data_in_order capability (QUERY_HCA_CAP, general capabilities,
// current) and the queue pair context's data_in_order bit (QUERY_QP), the two rdma-core's mlx5_query_qp_data_in_order
// reads. QUERY_QP needs a context opened with DEVX: when this queue pair's is not, a probe queue pair of the same
// device, port and GID index is made on a DEVX context, moved to RTS on the card's loopback, read and torn down again.
// The layouts are the PRM's (rdma-core providers/mlx5/mlx5_ifc.h): big-endian words, bit offsets counted from a
// structure's first byte, most significant bit first.
static const uint16_t PRM_OP_QUERY_HCA_CAP = 0x100, PRM_OP_QUERY_QP = 0x50b;
static const size_t PRM_IN = 16;                        // query_hca_cap_in, query_qp_in
static const size_t PRM_CAP_OUT = 16 + 4096;            // query_hca_cap_out: 16 bytes, then the capability union
static const size_t PRM_QP_OUT = 272;                   // query_qp_out without its pas (0x880 bits)
static const uint32_t PRM_CAP_AT = 0x80;                // query_hca_cap_out.capability
static const uint32_t PRM_CAP_QP_DATA_IN_ORDER = 0x62;  // cmd_hca_cap: reserved_at_60[0x2], qp_data_in_order[0x1]
static const uint32_t PRM_QPC_AT = 0xc0;                // query_qp_out.qpc (after opt_param_mask and reserved_at_a0)
static const uint32_t PRM_QPC_DATA_IN_ORDER = 0x5a;     // qpc: ... reserved_at_55[0x3], ts_format[0x2], data_in_order[0x1]

static int prm_bit(const uint8_t *p, uint32_t off) { return (p[off >> 3] >> (7 - (off & 7))) & 1; }

static void prm_query_cap_in(uint8_t *in) {    // the opcode; op_mod (MLX5_CAP_GENERAL << 1) | HCA_CAP_OPMOD_GET_CUR
  memset(in, 0, PRM_IN);
  in[0] = (uint8_t)(PRM_OP_QUERY_HCA_CAP >> 8);
  in[1] = (uint8_t)(PRM_OP_QUERY_HCA_CAP & 0xff);
  in[7] = 1;
}

static void prm_query_qp_in(uint8_t *in, uint32_t qpn) {   // the opcode; qpn in bits 0x48-0x5f
  memset(in, 0, PRM_IN);
  in[0] = (uint8_t)(PRM_OP_QUERY_QP >> 8);
  in[1] = (uint8_t)(PRM_OP_QUERY_QP & 0xff);
  in[9] = (uint8_t)(qpn >> 16);
  in[10] = (uint8_t)(qpn >> 8);
  in[11] = (uint8_t)qpn;
}

// a command's outcome: 0 done; else -1, the call's errno or the firmware's status and syndrome in why
static int prm_done(int rc, const uint8_t *out, const char *what, char *why, size_t len) {
  if (rc != 0) {
    snprintf(why, len, "%s: %s", what, strerror(rc > 0 ? rc : errno));
    return -1;
  }
  if (out[0] != 0) {
    snprintf(why, len, "%s: status 0x%x, syndrome 0x%08x", what, out[0],
             (unsigned)out[4] << 24 | (unsigned)out[5] << 16 | (unsigned)out[6] << 8 | (unsigned)out[7]);
    return -1;
  }
  return 0;
}

// the capability (on ctx) and the queue pair's bit (qp); 1 when QUERY_QP was read
static int card_read(struct ibv_context *ctx, struct ibv_qp *qp, int *qpc, int *cap, char *why, size_t len) {
  static uint8_t out[PRM_CAP_OUT];                      // (4 KiB: off the stack; callers hold card_mu)
  uint8_t in[PRM_IN];
  char w[160] = "";
  prm_query_cap_in(in);
  memset(out, 0, sizeof out);
  if (prm_done(dv_gcmd(ctx, in, sizeof in, out, sizeof out), out, "QUERY_HCA_CAP", w, sizeof w) == 0)
    *cap = prm_bit(out, PRM_CAP_AT + PRM_CAP_QP_DATA_IN_ORDER);
  prm_query_qp_in(in, qp->qp_num);
  memset(out, 0, PRM_QP_OUT);
  if (prm_done(dv_qpq(qp, in, sizeof in, out, PRM_QP_OUT), out, "QUERY_QP", why, len) != 0) {
    if (w[0]) {                                         // (both refused: say both)
      const size_t n = strlen(why);
      snprintf(why + n, len > n ? len - n : 0, "; %s", w);
    }
    return 0;
  }
  *qpc = prm_bit(out, PRM_QPC_AT + PRM_QPC_DATA_IN_ORDER);
  return 1;
}

// a probe queue pair on a DEVX context of q's device (its port, GID index and MTU, the attributes duo_qp_create and
// duo_qp_loopback give every queue pair), moved to RTS on the card's loopback, read, then torn down
static int card_probe(duo_qp *q, int *qpc, int *cap, char *why, size_t len) {
  struct k31_dv_ctx_attr at;
  memset(&at, 0, sizeof at);
  at.flags = K31_DV_CTX_DEVX;
  struct ibv_context *ctx = dv_open(q->d->ctx->device, &at);
  if (ctx == nullptr) {
    snprintf(why, len, "no DEVX context (mlx5dv_open_device: %s)", strerror(errno));
    return 0;
  }
  duo_dev probe;
  probe.ctx = ctx;
  probe.port = q->d->port;
  probe.gid_index = q->d->gid_index;
  probe.gid = q->d->gid;                                // (the port's GID table is the device's, alike on every context)
  probe.mtu = q->d->mtu;
  probe.pd = ibv_alloc_pd(ctx);
  int got = 0;
  if (probe.pd == nullptr) {
    snprintf(why, len, "the probe's ibv_alloc_pd: %s", strerror(errno));
  } else {
    duo_qp *p = duo_qp_create(&probe, 4);
    if (p == nullptr || duo_qp_loopback(p) != 0)
      snprintf(why, len, "the probe queue pair: %s", g_err);
    else
      got = card_read(ctx, p->qp, qpc, cap, why, len);
    duo_qp_destroy(p);
    ibv_dealloc_pd(probe.pd);
  }
  ibv_close_device(ctx);
  return got;
}

static pthread_mutex_t card_mu = PTHREAD_MUTEX_INITIALIZER;

// *qpc the queue pair context's data_in_order bit, *cap the device's qp_data_in_order capability (1 or 0; -1 not read);
// how: where they were read, or why not. 1 when *qpc was read
extern "C" int duo_qp_card_order(duo_qp *q, int *qpc, int *cap, char *how, int len) {
  *qpc = *cap = -1;
  if (how == nullptr || len <= 0) return 0;
  how[0] = 0;
  if (q == nullptr || q->qp == nullptr || q->d == nullptr || q->d->ctx == nullptr) {
    snprintf(how, (size_t)len, "no queue pair");
    return 0;
  }
  dv_load();
  if (dv_gcmd == nullptr || dv_qpq == nullptr) {
    snprintf(how, (size_t)len, "this libmlx5 has no DEVX");
    return 0;
  }
  pthread_mutex_lock(&card_mu);
  char why[200] = "", why2[200] = "";
  int got = card_read(q->d->ctx, q->qp, qpc, cap, why, sizeof why);
  if (got) {
    snprintf(how, (size_t)len, "read on this queue pair through DEVX");
  } else if (dv_open == nullptr) {
    snprintf(how, (size_t)len, "this queue pair's context refused DEVX (%s); this libmlx5 has no mlx5dv_open_device", why);
  } else if ((got = card_probe(q, qpc, cap, why2, sizeof why2)) != 0) {
    snprintf(how, (size_t)len, "read on a probe queue pair of this port through DEVX (this queue pair's context: %s)", why);
  } else {
    snprintf(how, (size_t)len, "not read (this queue pair's context: %s; the probe: %s)", why, why2);
  }
  pthread_mutex_unlock(&card_mu);
  return got;
}

extern "C" int duo_poll(duo_qp *q) {
  struct ibv_wc wc[16];
  int got = 0;
  for (;;) {
    int n = ibv_poll_cq(q->cq, 16, wc);
    if (n < 0) return fail("ibv_poll_cq failed");
    for (int i = 0; i < n; i++)
      if (wc[i].status != IBV_WC_SUCCESS)
        return fail("work completion error: %s (vendor 0x%x, qp %u, wr %llu)", ibv_wc_status_str(wc[i].status),
                    wc[i].vendor_err, wc[i].qp_num, (unsigned long long)wc[i].wr_id);
    got += n;
    q->inflight -= n;
    if (n < 16) return got;
  }
}

extern "C" int duo_inflight(duo_qp *q) { return q->inflight; }

static int post(duo_qp *q, struct ibv_send_wr *wr) {
  struct ibv_send_wr *bad = nullptr;
  int r = ibv_post_send(q->qp, wr, &bad);
  if (r) return fail("ibv_post_send: %s", strerror(r));
  return 0;
}

static int room(duo_qp *q) {   // at most 4 signaled posts outstanding
  while (q->inflight >= 4)
    if (duo_poll(q) < 0) return -1;
  return 0;
}

extern "C" int duo_write(duo_qp *q, const duo_mr *src, uint64_t src_off, uint64_t dst_addr, uint32_t rkey,
                         uint32_t len, int signaled) {
  if (!signaled && q->unsignaled >= 31) signaled = 1;
  if (signaled && room(q)) return -1;
  struct ibv_sge sge;
  sge.addr = (uint64_t)src->addr + src_off;
  sge.length = len;
  sge.lkey = src->lkey;
  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof wr);
  wr.wr_id = 1;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.wr.rdma.remote_addr = dst_addr;
  wr.wr.rdma.rkey = rkey;
  if (post(q, &wr)) return -1;
  if (signaled) {
    q->unsignaled = 0;
    q->inflight++;
  } else {
    q->unsignaled++;
  }
  return 0;
}

extern "C" int duo_read(duo_qp *q, const duo_mr *dst, uint64_t dst_off, uint64_t src_addr, uint32_t rkey,
                        uint32_t len) {
  if (room(q)) return -1;
  struct ibv_sge sge;
  sge.addr = (uint64_t)dst->addr + dst_off;
  sge.length = len;
  sge.lkey = dst->lkey;
  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof wr);
  wr.wr_id = 2;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = src_addr;
  wr.wr.rdma.rkey = rkey;
  if (post(q, &wr)) return -1;
  q->unsignaled = 0;
  q->inflight++;
  return 0;
}

// ------------------------------------------------------------------------------------------------------- proxy
struct duo_proxy {
  std::vector<duo_chan2> chans;
  std::vector<uint64_t> last;   // the doorbells' values when the proxy started (read by the caller's thread)
  int core = -1;
  pthread_t th;
  std::atomic<int> stop{0};
  std::atomic<int> failed{0};
  std::atomic<uint64_t> posts{0};
  std::atomic<uint64_t> parts{0};   // of them, by their part flags
  // 2.0, tests only (duo_proxy_tear): the tear_left-th message from now to destination offset tear_off leaves without
  // its first tear_skip bytes; tears counts those made
  std::atomic<uint64_t> tear_left{0};
  std::atomic<uint64_t> tear_off{~0ull};
  std::atomic<uint32_t> tear_skip{0};
  std::atomic<uint64_t> tears{0};
};

static void *proxy_main(void *arg) {
  duo_proxy *p = (duo_proxy *)arg;
  if (p->core >= 0) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(p->core, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs))
      fprintf(stderr, "duolink proxy: cannot pin to core %d (outside the allowed cores?)\n", p->core);
  }
  const size_t n = p->chans.size();
  std::vector<uint64_t> &last = p->last;
  uint64_t spins = 0;
  // a queue pair that failed (a peer station is gone): from then on the doorbells are acknowledged and nothing is
  // sent, so that no kernel waits for its ring to be read (the receives find out that the station is gone)
  bool dead = false;
  auto fail_proxy = [&]() {
    fprintf(stderr, "duolink proxy: %s: nothing is sent from here on\n", duo_err());
    p->failed.store(1);
    dead = true;
  };
  auto write_all = [&](const duo_chan2 &c, uint32_t src_off, uint64_t dst_off, uint32_t len, bool is_part) -> bool {
    uint32_t skip = 0;                                          // (tests only: duo_proxy_tear; one load when unarmed)
    if (__builtin_expect(p->tear_left.load(std::memory_order_acquire) != 0, 0) &&
        dst_off == p->tear_off.load(std::memory_order_relaxed) && p->tear_left.fetch_sub(1) == 1) {
      const uint32_t s = p->tear_skip.load(std::memory_order_relaxed);
      if (s > 0 && s < len) {
        skip = s;
        p->tears.fetch_add(1);
      }
    }
    for (int j = 0; j < c.ndests; j++) {
      const duo_dest &t = c.dests[j];
      if (duo_write(t.qp, t.src, src_off + skip, t.dst_addr + dst_off + skip, t.rkey, len - skip, 0)) {
        fail_proxy();
        return false;
      }
      p->posts.fetch_add(1, std::memory_order_relaxed);
      if (is_part) p->parts.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  };
  while (!p->stop.load(std::memory_order_relaxed)) {
    for (size_t i = 0; i < n; i++) {
      duo_chan2 &c = p->chans[i];
      if (c.part && !(c.ring & DUO_RING_WORD)) {                // the next ring in parts (K31_FIN_PARTS)
        const uint64_t want = last[i] + 1;
        const duo_desc *dd = (const duo_desc *)(c.bell + 1);
        const uint64_t *flag = (const uint64_t *)(dd + c.ring);
        if (__atomic_load_n(&flag[0], __ATOMIC_ACQUIRE) == want) {   // (part 0's sender wrote the descriptor before it)
          const duo_desc &d = dd[(want - 1) % c.ring];
          const uint32_t parts = (d.len - 32) / c.part;
          uint32_t k = 1;
          while (k < parts && k < 16 && __atomic_load_n(&flag[k], __ATOMIC_ACQUIRE) == want) k++;
          if (k >= parts) {
            if (!dead) write_all(c, d.src_off, d.dst_off, d.len, true);
            last[i] = want;
            __atomic_store_n(&c.bell->ack, want, __ATOMIC_RELEASE);
            continue;
          }
        }
      }
      if (c.ring & DUO_RING_WORD) {                             // word mode: the next ring's own word, nothing else
        const uint32_t K = DUO_RING_K(c.ring);
        uint64_t *slots = (uint64_t *)(c.bell + 1), *flag = slots + 2 * K;
        for (;;) {
          const uint64_t r = last[i] + 1, tag = r & 0xffull;
          uint64_t w = __atomic_load_n(&slots[2 * ((r - 1) % K)], __ATOMIC_ACQUIRE);
          bool hit = (w >> 56) == tag && (w & 0x00ffffff00000000ull) != 0, by_parts = false;
          if (!hit && c.part) {
            // by parts (K31_FIN_PARTS): every part stores the ring's word as its flag once its bytes are released, and
            // the last of them the slot's word after their ticket; the flags are the fast way, the slot the sure one
            // (a sender ahead of this thread may have set the next ring's flags over this one's)
            w = __atomic_load_n(&flag[0], __ATOMIC_ACQUIRE);
            const uint32_t flen = (uint32_t)((w >> 32) & 0xffffffull) << 4;
            if ((w >> 56) == tag && flen > 32) {
              const uint32_t parts = (flen - 32) / c.part;
              uint32_t k = 1;
              while (k < parts && k < 16 && __atomic_load_n(&flag[k], __ATOMIC_ACQUIRE) == w) k++;
              hit = by_parts = k >= parts;
            }
          }
          if (!hit) break;
          const uint32_t len = (uint32_t)((w >> 32) & 0xffffffull) << 4;
          const uint64_t off = w & 0xffffffffull;
          // the message to every destination at its offset (the same in both regions); a failed queue pair: from then
          // on nothing is sent, the rings acknowledged all the same (as the descriptors' path)
          if (!dead) write_all(c, (uint32_t)off, off, len, by_parts);
          // this ring's flags must not look like the ring's 256 later: the first is cleared while it still holds this
          // ring's word (a next ring's flag lost to this store is found by its slot's word)
          if (c.part && (__atomic_load_n(&flag[0], __ATOMIC_ACQUIRE) >> 56) == tag)
            __atomic_store_n(&flag[0], 0ull, __ATOMIC_RELEASE);
          last[i] = r;
          __atomic_store_n(&c.bell->ack, r, __ATOMIC_RELEASE);   // (its line is the proxy's alone in word mode)
        }
        continue;
      }
      uint64_t s = __atomic_load_n(&c.bell->seq, __ATOMIC_ACQUIRE);
      if (s == last[i] || (c.part && s < last[i])) continue;    // (its bell comes after its parts)
      if (dead) {
        last[i] = s;
        __atomic_store_n(&c.bell->ack, s, __ATOMIC_RELEASE);
        continue;
      }
      if (c.ring) {                                             // ring mode: every ring since the last one, in order
        const duo_desc *dd = (const duo_desc *)(c.bell + 1);
        for (uint64_t r = last[i] + 1; r <= s; r++) {
          const duo_desc &d = dd[(r - 1) % c.ring];
          if (!write_all(c, d.src_off, d.dst_off, d.len, false)) break;
        }
        last[i] = s;
        __atomic_store_n(&c.bell->ack, s, __ATOMIC_RELEASE);   // the descriptors up to s are read
        continue;
      }
      last[i] = s;
      uint32_t len = c.bell->len, so = c.bell->src_off;
      uint64_t doff = c.bell->dst_off;
      __atomic_store_n(&c.bell->ack, s, __ATOMIC_RELEASE);     // the descriptor is read: the kernel may ring again
      write_all(c, so, doff, len, false);
    }
    if ((++spins & 1023) == 0 && !dead)
      for (size_t i = 0; i < n && !dead; i++)
        for (int j = 0; j < p->chans[i].ndests && !dead; j++)
          if (duo_poll(p->chans[i].dests[j].qp) < 0) fail_proxy();
  }
  return nullptr;
}

extern "C" int duo_chan2_size(void) { return (int)sizeof(duo_chan2); }

extern "C" duo_proxy *duo_proxy_start_fanout(const duo_chan2 *chans, int nchans, int core) {
  if (nchans < 0 || (nchans > 0 && chans == nullptr)) {
    fail("duo_proxy_start_fanout: invalid nchans=%d", nchans);
    return nullptr;
  }
  for (int i = 0; i < nchans; i++) {
    if (chans[i].ndests < 1 || chans[i].ndests > DUO_MAX_PEERS || chans[i].bell == nullptr) {
      fail("duo_proxy_start_fanout: channel %d has invalid ndests=%d or null bell", i, chans[i].ndests);
      return nullptr;
    }
    for (int j = 0; j < chans[i].ndests; j++) {
      if (chans[i].dests[j].qp == nullptr || chans[i].dests[j].src == nullptr) {
        fail("duo_proxy_start_fanout: channel %d dest %d has null qp or src", i, j);
        return nullptr;
      }
    }
  }
  duo_proxy *p = new duo_proxy();
  p->chans.assign(chans, chans + nchans);
  // a ring after this call returns is always seen, however late the thread starts; ack = seq: nothing unread
  for (int i = 0; i < nchans; i++) {
    const uint64_t s = __atomic_load_n(&chans[i].bell->seq, __ATOMIC_ACQUIRE);
    p->last.push_back(s);
    __atomic_store_n(&chans[i].bell->ack, s, __ATOMIC_RELEASE);
    if (chans[i].ring & DUO_RING_WORD) {                         // word mode: K slots, offsets of 32 bits
      const uint32_t K = DUO_RING_K(chans[i].ring);
      size_t big = 0;
      for (int j = 0; j < chans[i].ndests; j++)
        if (chans[i].dests[j].src->len > big) big = chans[i].dests[j].src->len;
      if (K < 1 || K > 128 || big > (1ull << 32)) {
        fail("duo_proxy_start: channel %d: word mode needs 1..128 slots and source regions of at most 4 GiB (K %u, "
             "region %zu bytes)", i, K, big);
        delete p;
        return nullptr;
      }
    }
  }
  p->core = core;
  if (pthread_create(&p->th, nullptr, proxy_main, p)) {
    fail("pthread_create: %s", strerror(errno));
    delete p;
    return nullptr;
  }
  return p;
}

extern "C" duo_proxy *duo_proxy_start(const duo_chan *chans, int nchans, int core) {
  if (nchans < 0 || (nchans > 0 && chans == nullptr)) {
    fail("duo_proxy_start: invalid nchans=%d", nchans);
    return nullptr;
  }
  std::vector<duo_chan2> c2((size_t)nchans);
  for (int i = 0; i < nchans; i++) {
    memset(&c2[i], 0, sizeof c2[i]);
    c2[i].dests[0].qp = chans[i].qp;
    c2[i].dests[0].src = chans[i].src;
    c2[i].dests[0].dst_addr = chans[i].dst_addr;
    c2[i].dests[0].rkey = chans[i].rkey;
    c2[i].ndests = 1;
    c2[i].bell = chans[i].bell;
    c2[i].ring = chans[i].ring;
    c2[i].part = chans[i].part;
  }
  return duo_proxy_start_fanout(c2.data(), nchans, core);
}

extern "C" uint64_t duo_proxy_posts(duo_proxy *p) { return p->posts.load(); }
extern "C" uint64_t duo_proxy_parts(duo_proxy *p) { return p->parts.load(); }

// 2.0, tests only (the forced-fault units, K31_LS_TEAR): the n-th message this proxy posts from now on to destination
// offset dst_off (in the peer's region, any channel) leaves without its first `skip` bytes, so the peer's landing slot
// keeps its earlier bytes there under a fresh trailer: a torn landing, made on purpose. n 0 disarms; a skip of the whole
// message or more tears nothing. duo_proxy_tears: how many it made
extern "C" void duo_proxy_tear(duo_proxy *p, uint64_t dst_off, uint32_t skip, uint64_t n) {
  if (p == nullptr) return;
  p->tear_left.store(0, std::memory_order_release);
  p->tear_off.store(dst_off, std::memory_order_relaxed);
  p->tear_skip.store(skip, std::memory_order_relaxed);
  p->tear_left.store(n, std::memory_order_release);
}
extern "C" uint64_t duo_proxy_tears(duo_proxy *p) { return p != nullptr ? p->tears.load() : 0; }
extern "C" int duo_proxy_failed(duo_proxy *p) { return p->failed.load(); }

extern "C" void duo_proxy_stop(duo_proxy *p) {
  if (!p) return;
  p->stop.store(1);
  pthread_join(p->th, nullptr);
  delete p;
}

// --------------------------------------------------------------------------------------------------------- tcp
extern "C" int duo_tcp_accept(const char *addr, int port, int timeout_s) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) return fail("socket: %s", strerror(errno));
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in a;
  memset(&a, 0, sizeof a);
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (addr && *addr) {
    if (inet_pton(AF_INET, addr, &a.sin_addr) != 1) {
      close(s);
      return fail("bad address %s", addr);
    }
  } else {
    a.sin_addr.s_addr = htonl(INADDR_ANY);
  }
  if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 1)) {
    int e = errno;
    close(s);
    return fail("bind / listen on %s:%d: %s", addr ? addr : "*", port, strerror(e));
  }
  struct pollfd pf = {s, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r <= 0) {
    close(s);
    return fail("no peer connected to %s:%d within %d s", addr ? addr : "*", port, timeout_s);
  }
  int c = accept(s, nullptr, nullptr);
  int e = errno;
  close(s);
  if (c < 0) return fail("accept: %s", strerror(e));
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

extern "C" int duo_tcp_connect(const char *host, int port, int timeout_s) {
  struct addrinfo hints, *res = nullptr;
  memset(&hints, 0, sizeof hints);
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  char ps[16];
  snprintf(ps, sizeof ps, "%d", port);
  if (getaddrinfo(host, ps, &hints, &res) || !res) return fail("getaddrinfo %s", host);
  time_t t0 = time(nullptr);
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s >= 0 && connect(s, res->ai_addr, res->ai_addrlen) == 0) {
      freeaddrinfo(res);
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    int e = errno;
    if (s >= 0) close(s);
    if (time(nullptr) - t0 > timeout_s) {
      freeaddrinfo(res);
      return fail("connect %s:%d: %s", host, port, strerror(e));
    }
    usleep(100000);
  }
}

static int full_io(int s, void *buf, size_t n, int wr) {
  char *p = (char *)buf;
  while (n) {
    ssize_t k = wr ? write(s, p, n) : read(s, p, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return fail("socket %s: %s", wr ? "write" : "read", k == 0 ? "closed by the peer" : strerror(errno));
    p += k;
    n -= k;
  }
  return 0;
}

extern "C" int duo_tcp_swap(int sock, const void *mine, void *theirs, size_t n) {
  if (full_io(sock, (void *)mine, n, 1)) return -1;
  return full_io(sock, theirs, n, 0);
}
