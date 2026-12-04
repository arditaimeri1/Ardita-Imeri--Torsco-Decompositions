# improve_easy.py — kerkim lokal qe zvogelon prefiksin (t) per cdo pike te easy
# Perdorimi: python improve_easy.py [sekonda_per_pike] [skedari_hyres]
#   skedari_hyres: submission_easy.json (fillimi) ose pareto_easy_improved.txt (per raund te ri)
# Rezultati: pareto_easy_improved.txt
import json, random, sys
import torso_easy as te   # torso_easy.py lexon 'easy.gr' -> shih GRAPH me poshte

LIM = float(sys.argv[1]) if len(sys.argv) > 1 else 150
SRC = sys.argv[2] if len(sys.argv) > 2 else "submission_easy.json"

if SRC.endswith(".json"):
    vecs = json.load(open(SRC))[0]["decisionVector"]
else:
    vecs = [list(map(int, l.split())) for l in open(SRC) if l.strip()]

out = []
for k, x in enumerate(vecs):
    perm, t = x[:-1], x[-1]
    f = te.fitness(perm, t)
    if t > 0:
        newp, nt, moved = te.improve(perm, t, f, random.Random(k), LIM)
        if te.fitness(newp, nt) <= f and nt < t:
            perm, t = newp, nt
    print("pika %2d: f=%2d  t %4d -> %4d" % (k, f, x[-1], t), flush=True)
    out.append((f, t, perm))

# mbaj vetem Pareto front-in
out.sort(key=lambda p: (p[1], p[0]))
front, bf = [], 10 ** 9
for f, t, perm in out:
    if f < bf:
        front.append((f, t, perm))
        bf = f
hv = 0
for i, (f, t, _) in enumerate(front):
    tn = front[i + 1][1] if i + 1 < len(front) else te.n
    hv += (tn - t) * (te.n - f)
print("-HV =", -hv)
with open("pareto_easy_improved.txt", "w") as g:
    for f, t, perm in front:
        g.write(" ".join(map(str, perm)) + " " + str(t) + "\n")
print("u ruajt: pareto_easy_improved.txt")
