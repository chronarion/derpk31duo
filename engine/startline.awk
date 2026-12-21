# An engine's start-up in phases, from its own log (round 32, A2): k31.sh logs this one line when the server is ready.
#   docker logs -t NAME 2>&1 | awk -v t0=STARTED_AT -v t1=READY -f startline.awk
# t0: the container's start (docker inspect's .State.StartedAt, RFC 3339 UTC); t1: when /health first answered (seconds
# since the epoch, as date +%s.%N). The phases, in seconds (round 32's table 1.4):
#   start     the container, Python's imports, the API server and the engine core, up to the model's load
#   load      the model's load (vLLM's "Model loading took"); in brackets the checkpoint's weights alone ("Loading
#             weights took": A's 186 s against B's 82 s on 12-19)
#   banks     the bank fill from the record store, up to the staged mode's line
#   setup     the K31 set-up (the late tier's self-check, packs, AttnRes kernels) up to the lockstep's connect
#   connect   the wait for the other station there (the engine's own "connected in")
#   kv        the KV cache and the allocations
#   warm-ups  vLLM's kernel warm-ups; in brackets its JIT kernel warm-up's own figure
#   forwards  the first decode forwards, up to the DSA indexer's build
#   DSA indexer, DSA chain   their kernels' builds (their own "built in")
#   graphs    CUDA graph capture (vLLM's own figure)
#   api       the API server's start, the shelf and the health poll, up to t1
# A phase whose lines are missing (another profile, a single station) is left out and its time goes to the next one;
# "other" (when 3 s or more) is what the phases do not cover. Nothing is printed without t0, t1 or the engine's lines.
function days(y, m, d,    era, yoe, doy, doe) {
  y -= (m <= 2)
  era = int((y >= 0 ? y : y - 399) / 400)
  yoe = y - era * 400
  doy = int((153 * (m > 2 ? m - 3 : m + 9) + 2) / 5) + d - 1
  doe = yoe * 365 + int(yoe / 4) - int(yoe / 100) + doy
  return era * 146097 + doe - 719468
}
function ts(s) {   # "2026-12-20T00:35:02.053777755Z" -> seconds since the epoch (-1: not a time)
  if (s !~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]/) return -1
  return days(substr(s, 1, 4) + 0, substr(s, 6, 2) + 0, substr(s, 9, 2) + 0) * 86400 \
    + substr(s, 12, 2) * 3600 + substr(s, 15, 2) * 60 + substr(s, 18) + 0
}
function after(s, pre,    i, r) {   # the number right after the text pre in s ("" if none)
  i = index(s, pre)
  if (!i) return ""
  r = substr(s, i + length(pre))
  if (match(r, /^[0-9]+(\.[0-9]+)?/)) return substr(r, 1, RLENGTH) + 0
  return ""
}
function seg(name, v, note) {
  cov += v
  out = out (out == "" ? "" : ", ") sprintf("%s %.0f", name, v) (note == "" ? "" : " (" note ")")
}
BEGIN { T0 = ts(t0); T1 = t1 + 0 }
{ t = ts($1) }
t < 0 { next }
!tM && index($0, "Model loading took ") && index($0, "memory and ") { tM = t; M = after($0, "memory and ") }
W == "" && index($0, "Loading weights took ") { W = after($0, "Loading weights took ") }
!tA && index($0, "K31 ACTIVE mode") { tA = t }
!tL && $0 ~ /K31 K31_LS=[AB]: the sharded lockstep/ && index($0, "connected in ") { tL = t; C = after($0, "connected in ") }
!tV && index($0, "GPU KV cache size") { tV = t }
J == "" && index($0, "JIT kernel warmup finished in ") { J = after($0, "JIT kernel warmup finished in ") }
tV && !tI && !tH && $0 ~ /kernel_warmup\.py|cutedsl_warmup\.py|DeepGEMM warmup|Compiling CuTeDSL kernels/ { tW = t }
!tI && $0 ~ /DSA upstream indexer \(K31_DSA_UPSTREAM\): [0-9]+ DSA layers/ && index($0, "built in ") { tI = t; I = after($0, "built in ") }
!tH && $0 ~ /K31_DSA_CHAIN: [0-9]+ DSA layers/ && index($0, "built in ") { tH = t; H = after($0, "built in ") }
!tG && index($0, "Graph capturing finished in ") { tG = t; G = after($0, "Graph capturing finished in ") }
END {
  if (T0 <= 0 || T1 <= 0 || !tM || M == "") exit
  last = tM
  seg("start", tM - M - T0)
  seg("load", M, W == "" ? "" : sprintf("weights %.0f", W))
  if (tA) { seg("banks", tA - last); last = tA }
  if (tL && C != "") { seg("setup", tL - C - last); seg("connect", C); last = tL }
  if (tV) { seg("kv", tV - last); last = tV }
  if (tW && tW > last) { seg("warm-ups", tW - last, J == "" ? "" : sprintf("JIT %.1f", J)); last = tW }
  f = tI ? tI - I : (tH ? tH - H : (tG ? tG - G : 0))
  if (f > last) { seg("forwards", f - last); last = f }
  if (tI) { seg("DSA indexer", I); last = tI }
  if (tH) { seg("DSA chain", H); last = tH }
  if (tG) { seg("graphs", G); last = tG }
  seg("api", T1 - last)
  o = T1 - T0 - cov
  printf "start-up timeline (s): total %.0f; %s%s\n", T1 - T0, out, (o >= 3 || o <= -3) ? sprintf("; other %.0f", o) : ""
}
