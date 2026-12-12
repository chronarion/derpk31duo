#!/bin/bash
# devhash.sh FILE...: each library's (or binary's) device code as one hash, for comparing builds: per FILE one line
#   devhash NAME HASH16 N        the sha256 over its cubins' sections and PTX texts (in name order), N such files
#   devhash NAME none 0          no device code in it (host-only libraries)
# Left out: the cubins' debug sections (.debug_*, .nv.merc.debug_*) and the PTX's .file lines. -lineinfo writes the
# sources' modification times there, and they differ between the stations' checkouts (12-11: k31i8.so's two cubins
# differed in .debug_line alone, all 85 .text sections equal). Runs where cuobjdump and python3 are (the serving
# image: build.sh and duo/build.sh call it at the end of their builds). Two builds of the same sources can also
# differ as whole files while their device code is the same (12-10: k31i8.so f9f94c34f95e / 714d2183d186 from one
# tree). The lockstep's stations must run the same kernels (X0), so the window scripts compare these hashes between
# the stations, not the files'.
set -u
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
cat > "$t/h.py" <<'PY'
import hashlib
import os
import re
import struct
import sys

d = sys.argv[1]
h, n = hashlib.sha256(), 0
for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    b = open(p, "rb").read()
    if f.endswith(".ptx"):
        n += 1
        h.update(f.encode() + b"\0" + re.sub(rb"(?m)^\s*\.file\s.*$", b".file", b))
        continue
    if not f.endswith(".cubin"):
        continue
    n += 1
    if b[:4] != b"\x7fELF":
        h.update(f.encode() + b"\0" + b)
        continue
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    so = sh[shstrndx]
    names = b[so[4]:so[4] + so[5]]
    secs = []
    for s in sh:
        name = names[s[0]:names.index(b"\0", s[0])]
        if b".debug" in name:
            continue
        data = b"" if s[1] == 8 else b[s[4]:s[4] + s[5]]      # (SHT_NOBITS: no bytes in the file)
        secs.append((name, hashlib.sha256(data).digest()))
    h.update(f.encode())
    for name, dg in sorted(secs):
        h.update(name + b"\0" + dg)
print(f"{h.hexdigest()[:16] if n else 'none'} {n}")
PY
for f in "$@"; do
  n=$(basename "$f")
  [ -f "$f" ] || { echo "devhash $n missing 0"; continue; }
  a=$(cd "$(dirname "$f")" && pwd)/$n
  rm -rf "${t:?}"/x
  mkdir -p "$t/x"
  (cd "$t/x" && cuobjdump -xelf all "$a" > /dev/null 2>&1; cuobjdump -xptx all "$a" > /dev/null 2>&1)
  echo "devhash $n $(python3 -I "$t/h.py" "$t/x")"
done
