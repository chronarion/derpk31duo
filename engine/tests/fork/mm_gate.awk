# mm_gate.awk: the reading of unit duo/ut_mmgate.sh from the outputs of tests/fork/mm_gate.py, one process a run. Input: their
# "MMGATE" lines, every run's file. Runs of one arm are averaged. Output, "MMGATE" first:
#   SUM <kind> <form> T nd: per D, the served build's (base) end after t1, us; every other arm as a difference from it
#   RISE <form> T nd: how far the end moves from D 0 to D 10 / 15 / 20, every arm (cold, served builds)
#   BITS, RUNS, GATE (g1 against base), LEAN (ln against base), BOTH (g1ln), then VERDICT GATE / LEAN: PASS | KILL and
#   VERDICT: PASS <switches> | KILL | FAIL by the rules in duo/ut_mmgate.sh's header. Exit 0 PASS, 2 KILL, 1 FAIL
# -v WANT="base g1 ..." the arms that must have run; -v NRUN=n the runs expected in all
function key(a, k, f, t, n, d) { return a SUBSEP k SUBSEP f SUBSEP t SUBSEP n SUBSEP d }
function m(a, k, f, t, n, d,   q) { q = key(a, k, f, t, n, d); return S[q] / C[q] }
function has(a, k, f, t, n, d) { return (key(a, k, f, t, n, d) in C) }
$1 == "MMGATE" && ($3 == "cold" || $3 == "warm") {
  a = $2; k = $3 " " $4; f = $5; t = substr($6, 3) + 0; n = substr($7, 4); sub(/:$/, "", n); n += 0
  ak[a, k] = 1
  for (i = 8; i <= NF; i++) if ($i ~ /^D[0-9]+$/) {
    d = substr($i, 2) + 0; q = key(a, k, f, t, n, d); S[q] += $(i + 1); C[q]++; ds[d] = 1
    if (!((k, f, t, n) in seen)) { seen[k, f, t, n] = 1; cell[++nc] = k SUBSEP f SUBSEP t SUBSEP n }
  }
  next
}
$1 == "MMGATE" && $2 == "BITS" {
  b = $4 " " $5 " " $6
  if ($7 == "DIFFER") { bad++; badl = badl " " $3 " " b " differs between its own replays;" ; next }
  if (!(b in H)) H[b] = $7
  if (H[b] != $7) { bad++; badl = badl " " $3 " " b ";" } else good++
  next
}
$1 == "MMGATE" && $2 == "done" { runs++; got[$3]++; if ($6 + 0 < 0.9 * $8) thin = thin " " $3 " (" $6 " of " $8 ")"; next }
function against(a, what,   i, j, p, v, w, wc, l0, nl) {   # the worst cell of arm a against base, cold and served; the mean at D 0
  w = -99; l0 = 0; nl = 0
  for (i = 1; i <= nc; i++) { split(cell[i], p, SUBSEP); if (p[1] != K) continue
    for (j = 1; j <= nd; j++) if (has("base", K, p[2], p[3], p[4], D[j]) && has(a, K, p[2], p[3], p[4], D[j])) {
      v = m(a, K, p[2], p[3], p[4], D[j]) - m("base", K, p[2], p[3], p[4], D[j])
      if (v > w) { w = v; wc = sprintf("%s T=%d nd=%d D=%d", p[2], p[3], p[4], D[j]) }
      if (D[j] == 0) { l0 += v; nl++ } } }
  WORST = w; WCELL = wc; AT0 = nl ? l0 / nl : 99
}
END {
  nd = 0; K = "cold served"
  for (d = 0; d <= 100; d++) if (d in ds) D[++nd] = d
  na = split("base g1 ln g1ln ln7 x0 sm150", A, " ")
  for (i = 1; i <= nc; i++) {
    split(cell[i], p, SUBSEP); k = p[1]; f = p[2]; t = p[3]; n = p[4]
    line = sprintf("MMGATE SUM %s %s T=%d nd=%d:", k, f, t, n)
    for (x = 1; x <= na; x++) { a = A[x]; if (!((a, k) in ak)) continue
      line = line " " a
      for (j = 1; j <= nd; j++) { if (!has(a, k, f, t, n, D[j])) continue
        if (a == "base") line = line sprintf(" D%d %.1f", D[j], m(a, k, f, t, n, D[j]))
        else if (has("base", k, f, t, n, D[j])) line = line sprintf(" %+.1f", m(a, k, f, t, n, D[j]) - m("base", k, f, t, n, D[j])) }
      line = line ";" }
    print line
  }
  for (i = 1; i <= nc; i++) {
    split(cell[i], p, SUBSEP); k = p[1]; f = p[2]; t = p[3]; n = p[4]
    if (k != K) continue
    line = sprintf("MMGATE RISE %s T=%d nd=%d (D 0 to 10 / 15 / 20, us):", f, t, n)
    for (x = 1; x <= na; x++) { a = A[x]; if (!((a, k) in ak) || !has(a, k, f, t, n, 0)) continue
      line = line " " a
      for (j = 10; j <= 20; j += 5) if (has(a, k, f, t, n, j)) line = line sprintf("%s%+.1f", j == 10 ? " " : " / ", m(a, k, f, t, n, j) - m(a, k, f, t, n, 0))
      line = line ";" }
    print line
  }
  g = ng = l = nn = b = nb = 0
  for (i = 1; i <= nc; i++) {
    split(cell[i], p, SUBSEP); if (p[1] != K) continue
    f = p[2]; t = p[3]; n = p[4]
    if (f == "engine" && (n == 4 || n == 8) && has("base", K, f, t, n, 15) && has("g1", K, f, t, n, 15)) {
      g += m("base", K, f, t, n, 15) - m("g1", K, f, t, n, 15); ng++ }
    for (j = 0; j <= 5; j += 5) if (has("base", K, f, t, n, j) && has("ln", K, f, t, n, j)) { l += m("base", K, f, t, n, j) - m("ln", K, f, t, n, j); nn++ }
    if (f == "engine" && has("base", K, f, t, n, 15) && has("g1ln", K, f, t, n, 15)) { b += m("base", K, f, t, n, 15) - m("g1ln", K, f, t, n, 15); nb++ }
  }
  miss = ""; nw = split(WANT, WA, " ")
  for (i = 1; i <= nw; i++) if (!(WA[i] in got)) miss = miss " " WA[i]
  printf "MMGATE BITS: %d outputs equal to the first run's, %d not%s\n", good, bad, badl == "" ? "" : ":" substr(badl, 1, 300)
  printf "MMGATE RUNS: %d of %d ended%s%s\n", runs, NRUN, miss == "" ? "" : "; missing:" miss, thin == "" ? "" : "; under 90% of the replays read:" thin
  if (ng) { against("g1"); gw = WORST; gc = WCELL; g0 = AT0
    printf "MMGATE GATE: g1's end at D 15 (form engine, 4 and 8 experts) %.2f us before base's (%d cells); worst cell %+.2f us (%s); at D 0 %+.2f us\n", g / ng, ng, gw, gc, g0 }
  if (nn) { against("ln"); lw = WORST; lc = WCELL
    printf "MMGATE LEAN: ln's end at D 0 and 5 %.2f us before base's (%d cells, every form, row and expert count); worst cell %+.2f us (%s)\n", l / nn, nn, lw, lc }
  if (nb) printf "MMGATE BOTH: g1ln's end at D 15 (form engine, every expert count) %.2f us before base's (%d cells)\n", b / nb, nb
  if (bad || !good || runs < NRUN || miss != "" || thin != "" || !ng || !nn) { print "MMGATE VERDICT FAIL: " (bad ? "bits differ" : !good ? "no bits lines" : "runs or cells missing"); exit 1 }
  pass = ""
  if (g / ng >= 2 && gw <= 0.7 && g0 <= 0.3) { pass = pass " gate"; v = "PASS" } else v = "KILL"
  printf "MMGATE VERDICT GATE: %s (2 us or more sooner at D 15, no cell over 0.7 us later, 0.3 at D 0 on average)\n", v
  if (l / nn >= 0.8 && lw <= 0.7) { pass = pass " lean"; v = "PASS" } else v = "KILL"
  printf "MMGATE VERDICT LEAN: %s (0.8 us or more sooner on average, no cell over 0.7 us later)\n", v
  if (pass == "") { print "MMGATE VERDICT KILL: bits equal; neither switch gains enough"; exit 2 }
  printf "MMGATE VERDICT PASS:%s (bits equal; gate %.2f us at D 15, lean %.2f us, both %.2f us at D 15)\n", pass, g / ng, l / nn, nb ? b / nb : 0
}
