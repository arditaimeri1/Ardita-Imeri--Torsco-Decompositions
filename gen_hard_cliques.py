# gen_hard_cliques.py — krijon pika Pareto per hard.gr duke perdorur strukturen e 3 klikave
# Perdorimi: python gen_hard_cliques.py data/spoc3/torso/hard.gr pareto_hard_cliques.txt
import sys, time
GRAPH = sys.argv[1] if len(sys.argv) > 1 else "data/spoc3/torso/hard.gr"
OUT = sys.argv[2] if len(sys.argv) > 2 else "pareto_hard_cliques.txt"
CAP = 500
K_POINTS = 20

try:
    pc = int.bit_count
except AttributeError:
    def pc(x):
        return bin(x).count("1")


def bits(m):
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


E = [tuple(map(int, l.split())) for l in open(GRAPH) if l.strip()]
n = max(max(e) for e in E) + 1
adj0 = [0] * n
for a, b in E:
    if a != b:
        adj0[a] |= 1 << b
        adj0[b] |= 1 << a
FULL = (1 << n) - 1


def kcore(mask, k):
    m = mask
    changed = True
    while changed:
        changed = False
        for v in list(bits(m)):
            if pc(adj0[v] & m) < k:
                m &= ~(1 << v)
                changed = True
    return m


# 3 klikat: 499-core (500), 399-core (+400), 299-core (+300)
c1 = kcore(FULL, 499)
c2 = kcore(FULL, 399)
c3 = kcore(FULL, 299)
CL = [c1, c2 & ~c1, c3 & ~c2]
print("klikat:", [pc(c) for c in CL], flush=True)


def elim(adj, v):
    nb = adj[v]
    d = pc(nb)
    c = 1 << v
    for u in bits(nb):
        adj[u] = (adj[u] | nb) & ~((1 << u) | c)
    adj[v] = 0
    return d


def build(w, phase2):
    # Prefiksi: nga cdo klike hiq kulmet me shkallen aktuale me te vogel
    # derisa te mbeten w+1. (phase2) Pastaj zvogelo kulmin "bottleneck".
    # Suffiksi: min-degree.
    adj = adj0[:]
    alive = [True] * n
    order = []
    degs = []

    def E(v):
        d = elim(adj, v)
        alive[v] = False
        order.append(v)
        degs.append(d)
        return d

    rem = [set(bits(c)) for c in CL]
    need = [max(0, len(r) - (w + 1)) for r in rem]
    while any(need):
        best = None
        for i in range(3):
            if need[i] > 0:
                v = min(rem[i], key=lambda x: pc(adj[x]))
                d = pc(adj[v])
                if best is None or d < best[0]:
                    best = (d, v, i)
        d, v, i = best
        if d > CAP:
            return None
        E(v)
        rem[i].discard(v)
        need[i] -= 1
    if phase2:
        remK = set().union(*rem)
        while remK:
            x = max(remK, key=lambda y: pc(adj[y]))
            dx = pc(adj[x])
            if dx <= w:
                break
            ax = adj[x]
            best = None
            for c in bits(ax):
                dc = pc(adj[c])
                if dc > CAP:
                    continue
                key = (pc((ax | adj[c]) & ~((1 << c) | (1 << x))) - dx, dc)
                if best is None or key < best[0]:
                    best = (key, c)
            if best is None:
                return None
            E(best[1])
            remK.discard(best[1])
    T = len(order)
    deg = [pc(adj[v]) if alive[v] else n + 9 for v in range(n)]
    for _ in range(n - T):
        v = min(range(n), key=deg.__getitem__)
        nb = adj[v]
        if E(v) > CAP:
            return None
        deg[v] = n + 9
        for u in bits(nb):
            deg[u] = pc(adj[u])
    return order, degs


best = {}   # f -> (t, order)
t0 = time.time()
runs = [(w, False) for w in range(499, 49, -2)] + [(w, True) for w in range(320, 49, -3)]
for w, p2 in runs:
    r = build(w, p2)
    if r is None:
        continue
    order, degs = r
    S = [0] * (n + 1)
    for t in range(n - 1, -1, -1):
        S[t] = max(degs[t], S[t + 1])
    for t in range(n):
        f = S[t]
        if f not in best or t < best[f][0]:
            best[f] = (t, order)
print("ndertimet: %.0fs" % (time.time() - t0), flush=True)

# Pareto front (f rritet, t zvogelohet)
front = []
bt = n + 1
for f in sorted(best):
    if best[f][0] < bt:
        front.append((f, best[f][0], best[f][1]))
        bt = best[f][0]
front.sort(key=lambda p: p[1])     # t rritet, f zvogelohet
m = len(front)


def area_to(i, tn):
    return (tn - front[i][1]) * (n - front[i][0])


# DP: zgjedh K_POINTS pika qe maksimizojne HV
NEG = -1
dp = [[NEG] * (K_POINTS + 1) for _ in range(m)]
nxt = [[-1] * (K_POINTS + 1) for _ in range(m)]
for i in range(m - 1, -1, -1):
    dp[i][1] = area_to(i, n)
    for c in range(2, K_POINTS + 1):
        for j in range(i + 1, m):
            if dp[j][c - 1] >= 0:
                v = area_to(i, front[j][1]) + dp[j][c - 1]
                if v > dp[i][c]:
                    dp[i][c] = v
                    nxt[i][c] = j
bi, bc = max(((i, c) for i in range(m) for c in range(1, K_POINTS + 1)), key=lambda p: dp[p[0]][p[1]])
hv_all = sum(area_to(i, front[i + 1][1] if i + 1 < m else n) for i in range(m))
print("front: %d pika, -HV(te gjitha) = %d, -HV(%d pika) = %d" % (m, -hv_all, K_POINTS, -dp[bi][bc]))
sel = []
i, c = bi, bc
while i >= 0 and c >= 1:
    sel.append(i)
    i, c = nxt[i][c], c - 1
with open(OUT, "w") as g:
    for i in sel:
        f, t, order = front[i]
        print("  f=%3d t=%4d" % (f, t))
        g.write(" ".join(map(str, order)) + " " + str(t) + "\n")
print("u ruajt:", OUT)
