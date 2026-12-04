# medium_points.py — nxjerr pikat me te mira per medium.gr
# 1) merr TE GJITHA pikat (f, t) nga permutacionet e neuroevolution (results/pareto_medium.txt)
# 2) shton pika nga min-degree me tie-break te rastesishem
# 3) zgjedh 20 pikat me HV maksimal (programim dinamik)
# Perdorimi: python medium_points.py [iterime_min_degree]
import random, sys, time
GRAPH = "data/spoc3/torso/medium.gr"
NE_FILE = "results/pareto_medium.txt"
OUT = "pareto_medium_best.txt"
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
CAP = 500
K = 20

pc = int.bit_count


def bits(m):
    while m:
        l = m & -m
        yield l.bit_length() - 1
        m ^= l


E = [tuple(map(int, l.split())) for l in open(GRAPH) if l.strip()]
n = max(max(e) for e in E) + 1
adj0 = [0] * n
for a, b in E:
    if a != b:
        adj0[a] |= 1 << b
        adj0[b] |= 1 << a


def elim(adj, v):
    nb = adj[v]
    d = pc(nb)
    c = 1 << v
    for u in bits(nb):
        adj[u] = (adj[u] | nb) & ~((1 << u) | c)
    adj[v] = 0
    return d


best = {}   # f -> (t, permutacioni)


def add_profile(order):
    adj = adj0[:]
    d = [elim(adj, v) for v in order]
    if max(d) > CAP:
        return
    S = [0] * (n + 1)
    for t in range(n - 1, -1, -1):
        S[t] = max(d[t], S[t + 1])
    for t in range(n):
        if S[t] not in best or t < best[S[t]][0]:
            best[S[t]] = (t, order)


# 1) permutacionet e neuroevolution
for line in open(NE_FILE):
    x = list(map(int, line.split()))
    if len(x) == n + 1:
        add_profile(x[:-1])
print("pas neuroevolution:", len(best), "vlera f", flush=True)

# 2) min-degree me zhurme
rng = random.Random(1)
t0 = time.time()
for it in range(ITERS):
    noise = rng.choice([0, 0.5, 1, 2, 3])
    adj = adj0[:]
    alive = [True] * n
    deg = [pc(x) for x in adj]
    order = []
    for _ in range(n):
        v = min((x for x in range(n) if alive[x]), key=lambda x: deg[x] + rng.random() * noise)
        nb = adj[v]
        elim(adj, v)
        alive[v] = False
        order.append(v)
        for u in bits(nb):
            deg[u] = pc(adj[u])
    add_profile(order)
    if it % 50 == 0:
        print("iterimi", it, "%.0fs" % (time.time() - t0), flush=True)

# 3) front + DP per 20 pika
fr = []
bt = n + 1
for f in sorted(best):
    if best[f][0] < bt:
        fr.append((f, best[f][0], best[f][1]))
        bt = best[f][0]
fr.sort(key=lambda p: p[1])
m = len(fr)


def area(i, tn):
    return (tn - fr[i][1]) * (n - fr[i][0])


dp = [[-1] * (K + 1) for _ in range(m)]
nx = [[-1] * (K + 1) for _ in range(m)]
for i in range(m - 1, -1, -1):
    dp[i][1] = area(i, n)
    for c in range(2, K + 1):
        for j in range(i + 1, m):
            if dp[j][c - 1] >= 0:
                v = area(i, fr[j][1]) + dp[j][c - 1]
                if v > dp[i][c]:
                    dp[i][c] = v
                    nx[i][c] = j
bi, bc = max(((i, c) for i in range(m) for c in range(1, K + 1)), key=lambda p: dp[p[0]][p[1]])
print("front: %d pika, -HV(%d pika) = %d" % (m, K, -dp[bi][bc]))
i, c = bi, bc
with open(OUT, "w") as g:
    while i >= 0 and c >= 1:
        f, t, order = fr[i]
        print("  f=%3d t=%4d" % (f, t))
        g.write(" ".join(map(str, order)) + " " + str(t) + "\n")
        i, c = nx[i][c], c - 1
print("u ruajt:", OUT)
