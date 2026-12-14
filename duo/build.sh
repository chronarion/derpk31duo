#!/bin/bash
# Build the duo's transport and its tools in the serving image (nvcc, rdma-core headers), into build/duo:
#   libduolink.so (the transport), duo_ping (its latency test, sm_103a), libduok.so (the service kernels: wait,
#   send, stamps, the lockstep's exchange; sm_103a), libupst.so (the staged up-projection), libshi8.so (one station's
#   shared expert in int8), libhq.so (the layer's reads of h in one kernel), libupmany.so (K31_LS_MANY_UP's receive at 9-24
#   rows, its third form: -DUPMANY_RAW), libycx.so (a prompt piece's rows landing in the peer's Y buffer, docs/prompt-rows.md),
#   g2drv (window G2's driver on A, CPU only)
#   duo/build.sh            (CPUS=4-11: the cores the build container may use)
set -eu
TREE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-vllm/vllm-openai:kimi-k31}
mkdir -p "$TREE/build/duo"
docker run --rm --network none --ulimit core=0 ${CPUS:+--cpuset-cpus $CPUS} --user "$(id -u):$(id -g)" \
  -v "$TREE:/src" -w /src --entrypoint bash "$IMG" -c '
set -e
nvcc -O2 -std=c++17 -Xcompiler -fPIC,-Wall -shared -o build/duo/libduolink.so duo/duolink.cc -libverbs -ldl -lpthread
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -Wall -o build/duo/duo_ping duo/duo_ping.cu duo/duolink.cc -libverbs -ldl -lpthread
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -o build/duo/libduok.so duo/duok.cu
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -o build/duo/libupst.so duo/upst.cu
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -o build/duo/libshi8.so duo/shi8.cu
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -o build/duo/libhq.so duo/hq.cu -ldl
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -DUPMANY_RAW -o build/duo/libupmany.so duo/upmany.cu -ldl
nvcc -O2 -std=c++17 -arch=sm_103a -Xcompiler -fPIC,-Wall -shared -o build/duo/libycx.so duo/ycx.cu
g++ -O2 -std=c++17 -Wall -o build/duo/g2drv duo/g2drv.cc duo/duolink.cc -libverbs -ldl -lpthread
bash tools/devhash.sh build/duo/libduok.so build/duo/libupst.so build/duo/libshi8.so build/duo/libhq.so build/duo/libupmany.so build/duo/libycx.so build/duo/duo_ping build/duo/libduolink.so
'
ls -la "$TREE/build/duo"
