// RTX band of derpk31pro: the mailbox between the GB300 (sender of a layer's call, reader of its result) and the
// persistent service kernel on the RTX PRO 6000. One pinned host segment (a /dev/shm file) mapped by both processes
// and registered with CUDA in each (cudaHostRegisterMapped): the GB300 reads and writes it through ATS, the RTX over
// PCIe. There is no path between the two GPUs that does not go through host memory.
//
// The protocol has the shape of dsv41's peer tier v3 (peer3, from garnermccloud/dgx-station-recipes, MIT, copyright
// 2026 Garner McCloud): a tag published last with a system-scope release store, a poller CTA that reads the tags
// over PCIe, a result tag the sender waits for, idle parking. No code is taken from it; the PTX memory-order
// instructions below are the same ones it uses.
//
// A call:  GB300 writes request slot s = seq % 4 (work list, T rows of MXFP8 in the band's byte order), then the
//          slot's tag in the doorbell line. The RTX poller sees the tag, copies the slot to device memory, releases the
//          band CTAs; the CTAs that finish the sum write T rows of float32 into result slot s; the last of them writes
//          the slot's done tag (= the call's tag). The GB300 waits for it (bounded) and adds the rows.
//          The poller serves the oldest request whose seq is above the last one served: a sender may skip seqs (calls
//          sent while the kernel was away are passed over) but never reuses one. A result stays in its slot until
//          call seq + 4 is served, so a finish that gave up can still collect it one call later.
// A hint:  GB300 writes up to 16 store slots and the hint tag; the RTX pulls those records into L2 while it idles.
// Entry:   the service's host thread copies an hi2 record into a device landing buffer and posts a repack word; the
//          RTX repacks it into its store slot (right after a call has ended, or when calls are rare) and acknowledges.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define BANDMB_FN __host__ __device__
#else
#define BANDMB_FN
#endif

namespace bandmb {

constexpr uint64_t MAGIC = 0x31444E4142585452ull;      // "RTXBAND1"
constexpr uint64_t VERSION = 1;
constexpr int NSLOT = 5;                               // request / result slots, by seq % NSLOT (at most 5: the doors below)
constexpr int MAX_ROWS = 8;
constexpr int ROW_IN = 3584 + 112;                     // one row of MXFP8: 3,584 E4M3 bytes (band order) + 112 UE8M0
constexpr int ROW_OUT = 3584 * 4;                      // one result row: 3,584 float32
constexpr int CALL_BYTES = 608;                        // band::BandCall
constexpr int HINT_MAX = 16;

// Segment layout (bytes); control words own whole 128 B lines.
constexpr uint64_t OFF_MAGIC = 0;                      // u64 magic, u64 version
// The doorbell line: everything the RTX poller looks at, read in one access.
constexpr uint64_t OFF_DOOR = 128;
constexpr uint64_t DOOR_CTRL = 0;                      // u64, service host -> RTX: 1 = leave the kernel
constexpr uint64_t DOOR_REQ = 8;                       // u64[NSLOT], GB300 -> RTX: tag of the call in request slot s
constexpr uint64_t DOOR_HINT = DOOR_REQ + 8 * NSLOT;   // u64, GB300 -> RTX: tag of the hint list (count in bits 0..7)
constexpr uint64_t DOOR_REPACK = DOOR_HINT + 8;        // u64, service host -> RTX: seq << 40 | landing << 32 | slot
static_assert(DOOR_REPACK + 8 <= 64, "the poller reads eight words");
// A hint in the doorbell line itself: word k = the hint's sequence (16 bits) << 48 | its slots 3 k .. 3 k + 2, + 1 (16
// bits each; 0: none). It has come once all words show the same new sequence: the list is read with the doorbell, and its
// stores need no order.
constexpr uint64_t DOOR_HINT2 = 64;                    // u64[HINT2_WORDS], GB300 -> RTX
constexpr int HINT2_WORDS = 6;
// K31_BAND_ROWS_EARLY (1.10 items M1 + M3): the call whose rows are in their request slot already, stored and fenced
// before its work list is made: the low 48 bits of the tag it will have (its seq's low 32 bits; the RTX takes the rest
// from its own count), with the GB300 forward counter's low 16 bits << 48 (a call that sends nothing leaves its seq to
// the next one: the forward bits keep two such announcements apart). The RTX poller copies the rows into the slot's
// input buffer as soon as it sees this word (lane 31 of its doorbell read), and at the tag only the work list, whose
// pad0 carries the same forward bits | 1 << 16 (else it copies the rows then).
constexpr uint64_t DOOR_ROWS = DOOR_HINT2 + 8 * HINT2_WORDS;   // u64, GB300 -> RTX
static_assert(DOOR_ROWS + 8 <= 128, "the doorbell line");
constexpr uint64_t ROWS_TAG_MASK = (1ull << 48) - 1;   // the tag part of a DOOR_ROWS word
BANDMB_FN constexpr int rows_key(uint64_t fwd) { return int((fwd & 0xFFFF) | 0x10000); }   // BandCall.pad0's form
// The door words' map (settled 12-19 on duo-110-rtx, after the design review of that day). M1 + M3's DOOR_ROWS and
// B2's first Z door (late/B2-design.md 1.2) both claimed byte 112, and word 6 is not free: DOOR_HINT, the hint list's
// tag, is still written by the hint without K31_BAND_HINT_DOOR and by the joint calls' hint of two and more
// conversations (rtxband_fused.cu band_hint_joint -> band_gb300.cuh hint_body). Lane: the poller warp's lane that loads
// the word.
// [r]: reserved, nothing reads or writes it yet. Every word is written by one side and read by the RTX.
//   line 1, OFF_DOOR (128): read every poll turn
//     word  0      DOOR_CTRL         service host   lane 0
//     words 1-5    DOOR_REQ          GB300          lanes 1-5     the calls' tags, one for each request slot
//     word  6      DOOR_HINT         GB300          lane 6        the hint list's tag (the list at OFF_HINT)
//     word  7      DOOR_REPACK       service host   lane 7
//     words 8-13   DOOR_HINT2        GB300          lanes 8-13    a hint in the line itself (K31_BAND_HINT_DOOR)
//     word  14     DOOR_ROWS         GB300          lane 31       K31_BAND_ROWS_EARLY (M1 + M3)
//     word  15     DOOR_Z [r]        GB300          lane 19       B2's Z door (late_coef, behind zreq and a fence)
//     (lanes 14-18 read the pipe's slot words in device memory; lanes 20-30 load nothing)
//   line 2, OFF_DOOR2 (512): read only by the items that use it, its loads issued in the same turn as line 1's
//     word  0      DOOR2_NOCALL [r]  GB300                        B2's "no call" beat (the band send of a layer with no
//                                                                 band expert); it matters only while a Z waits for
//                                                                 that layer's call, so only then is it read
//     words 1-15   DOOR2_PLAN [r]    GB300                        round 30's #5, the RTX planning its own call (5.1):
//                                                                 the tag the call will have, the count with a sum of
//                                                                 the pick words, then 13 pick words; read every turn
//                                                                 while it is on
//   lines 3-4, OFF_PICKS (640, 256 B) [r]  GB300                  #5's next 32 pick words, read when the count asks
//   (bytes 896-4095 stay free)
// Line 1 stays what every poll turn reads: B2's poller must see its Z door while a band call runs (it copies zreq
// during the call), so the door takes the line's last word, where it costs the turn no second line. The no-call beat
// and #5's words take line 2. VERSION stays 1 until a build reads or writes a reserved word (nothing checks it today).
constexpr uint64_t DOOR_Z = DOOR_ROWS + 8;             // u64, GB300 -> RTX [r]: B2's Z door
static_assert(DOOR_Z == 120 && DOOR_Z + 8 == 128, "the doorbell line's last word");
// What the RTX reports to the hosts.
constexpr uint64_t OFF_STATE = 256;
constexpr uint64_t STATE_RUNNING = 0;                  // u64: launcher sets 1, the kernel 0 when it leaves
constexpr uint64_t STATE_ERROR = 8;                    // u64: nonzero = a bounded wait gave up (where << 32 | detail)
constexpr uint64_t STATE_REPACK_ACK = 16;              // u64: seq << 40 | fits << 8 | scale base
constexpr uint64_t STATE_SERVED = 24;                  // u64: seq of the last call served (a relaunch continues there)
constexpr uint64_t STATE_CALLS = 32;                   // u64: calls served since the segment was created
constexpr uint64_t STATE_HINTS = 40;                   // u64: hints taken
constexpr uint64_t STATE_POLL_TURNS = 48;              // u64: doorbell reads while idle, and
constexpr uint64_t STATE_POLL_NS = 56;                 // u64: the idle time they took (their ratio = one poll turn)
constexpr uint64_t STATE_AHEAD_HITS = 64;              // u64: K31_BAND_AHEAD: experts of calls that were read ahead, of
constexpr uint64_t STATE_AHEAD_ALL = 72;               // u64: the experts of the calls that had a list
constexpr uint64_t OFF_HINT = 384;                     // int32 n, int32 slot[HINT_MAX]
// The second doorbell line and #5's pick lines (the door words' map above): after the hint list (the poller copies
// 16 B pieces of it: 80 bytes), before the request slots.
constexpr uint64_t OFF_DOOR2 = 512;
constexpr uint64_t DOOR2_NOCALL = 0;                   // u64, GB300 -> RTX [r]: B2's no-call beat
constexpr uint64_t DOOR2_PLAN = 8;                     // u64[DOOR2_PLAN_WORDS], GB300 -> RTX [r]: round 30's #5
constexpr int DOOR2_PLAN_WORDS = 15;
constexpr uint64_t OFF_PICKS = OFF_DOOR2 + 128;        // u64[PICKS_WORDS], GB300 -> RTX [r]: #5's next pick words
constexpr int PICKS_WORDS = 32;
static_assert(OFF_DOOR2 % 128 == 0 && OFF_DOOR2 >= OFF_HINT + 16 * ((4 + 4 * HINT_MAX + 15) / 16) &&
              DOOR2_PLAN == DOOR2_NOCALL + 8 && DOOR2_PLAN + 8 * DOOR2_PLAN_WORDS == 128, "the second doorbell line");
constexpr uint64_t OFF_REQ = 4096;                     // NSLOT request slots
static_assert(OFF_PICKS % 128 == 0 && OFF_PICKS + 8 * PICKS_WORDS <= OFF_REQ, "the pick lines before the requests");
constexpr uint64_t REQ_BYTES = 32768;
constexpr uint64_t REQ_CALL = 0;                       //   the work list (CALL_BYTES)
constexpr uint64_t REQ_ROWS = 1024;                    //   rows [T][ROW_IN]
constexpr uint64_t OFF_RES = OFF_REQ + NSLOT * REQ_BYTES;
constexpr uint64_t RES_BYTES = 131072;                 // NSLOT result slots
constexpr uint64_t RES_TAG = 0;                        //   u64 done tag (written last)
constexpr uint64_t RES_STATUS = 8;                     //   u64: bit 0 = error inside the call, bit 1 = no rows (empty call)
constexpr uint64_t RES_TIMES = 16;                     //   u64[7], RTX timer ns: tag seen, call released, done (before the
                                                       //   tag's store), first worker at work, last unit's sum stored, and
                                                       //   fenced; [6], written after the tag: the tag's store returned
constexpr uint64_t RES_ROWS = 128;                     //   rows [T][ROW_OUT]
constexpr uint64_t SEG_BYTES = OFF_RES + NSLOT * RES_BYTES;      // 823,296
static_assert(REQ_ROWS + MAX_ROWS * ROW_IN <= REQ_BYTES && RES_ROWS + MAX_ROWS * ROW_OUT <= RES_BYTES, "slot sizes");
static_assert(SEG_BYTES % 4096 == 0, "whole pages");

constexpr uint64_t RES_ERROR = 1, RES_EMPTY = 2;

// A call's tag: seq (from 1, +1 per call) << 16 | layer << 8 | rows. Never zero.
BANDMB_FN constexpr uint64_t make_tag(uint64_t seq, uint32_t layer, uint32_t rows) { return (seq << 16) | (uint64_t(layer & 0xFF) << 8) | (rows & 0xFF); }
BANDMB_FN constexpr uint64_t tag_seq(uint64_t tag) { return tag >> 16; }
BANDMB_FN constexpr uint32_t tag_layer(uint64_t tag) { return uint32_t(tag >> 8) & 0xFF; }
BANDMB_FN constexpr uint32_t tag_rows(uint64_t tag) { return uint32_t(tag) & 0xFF; }

// word k of a hint in the doorbell line (DOOR_HINT2): n slots of `slot`
BANDMB_FN inline uint64_t hint2_word(uint64_t seq, const int* slot, int n, int k) {
  uint64_t w = (seq & 0xFFFF) << 48;
  for (int j = 0; j < 3; j++) {
    const int i = 3 * k + j;
    if (i < n && i < HINT_MAX) w |= uint64_t(uint32_t(slot[i] + 1) & 0xFFFF) << (16 * j);
  }
  return w;
}

// Byte offset, inside a row's 3,584 E4M3 bytes as sent, of input k: the band's fragment order. Bytes k .. k + 3 of
// k % 4 == 0 stay together; a row's 128 inputs of one step are one 128 B run.
BANDMB_FN constexpr int row_in_offset(int k) {
  return (k / 128) * 128 + ((k % 16) / 4) * 32 + ((k % 128) / 32) * 8 + ((k % 32) / 16) * 4 + k % 4;
}

#if defined(__CUDACC__)
// PTX memory-order helpers. sys = visible to the host and the other GPU, gpu = within this device.
__device__ __forceinline__ uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const void* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys_u64(void* p, uint64_t v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys_u64(void* p, uint64_t v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const void* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_gpu_u64(void* p, uint64_t v) {
  asm volatile("st.release.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_gpu_u32(void* p, uint32_t v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
// Loads that are never served from a cache line this SM read earlier (host memory, or another kernel's writes).
__device__ __forceinline__ uint4 ld_volatile_u4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_volatile_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
#endif

}  // namespace bandmb
