// libk31host.so: small host helpers for the engine's Python (ctypes), built by build.sh into engine/band (g++, as
// libcpumerge.so).
//
// k31_fnv64 (K31_FNV_NATIVE=1, owner.fnv64): one array's step of the plan hash, exactly as owner._fnv64_py computes it:
// the n bytes at p as the host's 64-bit words in order (each xored into h, then h times the 64-bit FNV prime modulo
// 2^64), then the n % 8 tail bytes one at a time the same way; h is the running hash (0xCBF29CE484222325 to start).
// memcpy reads each word in the host's byte order, as numpy's uint64 view of the same bytes does.
#include <cstdint>
#include <cstring>

extern "C" {

uint64_t k31_fnv64(uint64_t h, const void* p, uint64_t n) {
  const uint64_t prime = 0x100000001B3ULL;
  const unsigned char* b = static_cast<const unsigned char*>(p);
  const uint64_t n8 = n / 8;
  for (uint64_t i = 0; i < n8; i++) {
    uint64_t w;
    std::memcpy(&w, b + 8 * i, 8);
    h ^= w;
    h *= prime;
  }
  for (uint64_t i = 8 * n8; i < n; i++) {
    h ^= static_cast<uint64_t>(b[i]);
    h *= prime;
  }
  return h;
}

}  // extern "C"
