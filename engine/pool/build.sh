#!/bin/bash
# Build the Grace pool with g++ (run inside the vLLM kimi-k31 image: the top-level build.sh calls it; selftest.sh and
# bench_pool.sh too). Neoverse V2 code: SMMLA (i8mm) and SDOT; no SVE.
#   engine/pool/build.sh [OUT]
# Outputs (git-ignored): engine/band/libcpustage.so (the engine's, loaded by k31_engine/cpupool.py), OUT/cpustage_test
# (self-test and benches) and OUT/cpustage_test_sdot (the same with the SDOT form of the integer block: the same bits).
# OUT defaults to build/pool.
#
# Two more builds, for tests off the Grace cores (they never touch engine/band):
#   engine/pool/build.sh emu [OUT]     the host's own compiler with neon_emu.h (the intrinsics as scalar code): OUT/emu/
#                                      libcpustage.so, cpustage_test, cpustage_test_sdot. For x86-64 hosts: the
#                                      self-test and the Python tests (K31_POOL_LIB=OUT/emu/libcpustage.so)
#   engine/pool/build.sh cross [OUT]   aarch64-linux-gnu-g++, static: OUT/cross/cpustage_test, cpustage_test_sdot, to
#                                      run the real NEON code under qemu-aarch64 -cpu max
set -eu
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/../.." && pwd)
MODE=native
case "${1:-}" in emu|cross) MODE=$1; shift ;; esac
OUT=${1:-$REPO/build/pool}
WARN="-std=c++17 -ffp-contract=off -Wall -Wextra -pthread"
if [ "$MODE" = emu ]; then
  CXX=${CXX:-g++}
  FLAGS="-O2 -march=native -fno-tree-vectorize $WARN"     # (g++ 13.3 stops with an internal error when it vectorizes neon_emu.h)
  mkdir -p "$OUT/emu"
  $CXX $FLAGS -fPIC -shared "$D/cpustage.cpp" -o "$OUT/emu/libcpustage.so"
  $CXX $FLAGS "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/emu/cpustage_test"
  $CXX $FLAGS -DCPUSTAGE_NO_I8MM "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/emu/cpustage_test_sdot"
  exit 0
fi
if [ "$MODE" = cross ]; then
  CXX=${CXX:-aarch64-linux-gnu-g++}
  FLAGS="-O3 -mcpu=neoverse-v2 $WARN -static"
  mkdir -p "$OUT/cross"
  $CXX $FLAGS "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/cross/cpustage_test"
  $CXX $FLAGS -DCPUSTAGE_NO_I8MM "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/cross/cpustage_test_sdot"
  exit 0
fi
CXX=${CXX:-g++}
FLAGS="-O3 -mcpu=neoverse-v2 $WARN"
mkdir -p "$OUT" "$REPO/engine/band"
$CXX $FLAGS -fPIC -shared "$D/cpustage.cpp" -o "$REPO/engine/band/libcpustage.so"
$CXX $FLAGS "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/cpustage_test"
$CXX $FLAGS -DCPUSTAGE_NO_I8MM "$D/cpustage.cpp" "$D/cpustage_test.cpp" -o "$OUT/cpustage_test_sdot"
