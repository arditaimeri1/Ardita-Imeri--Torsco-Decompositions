import json
import os

import esa_evaluator as official

# =========================================================
# KONFIGURIMI
# =========================================================
GRAPH_FILE = "data/spoc3/torso/easy.gr"
INPUT_FILE = "pareto_easy_improved.txt"
OUTPUT_FILE = "submission_easy_improved.json"
PROBLEM = "small-graph"      # small-graph / medium-graph / large-graph (kontrollo per easy)
CHALLENGE = "spoc-3-torso-decompositions"
MAX_SOLUTIONS = 20

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()


def find_file(name):
    for folder in (BASE_DIR, os.getcwd()):
        candidate = os.path.join(folder, name)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Nuk u gjet '{name}' ne {BASE_DIR}")


def hv(points):
    points = sorted(set(points))
    if not points:
        return 0.0
    return float(
        official.combine_scores(official.np.asarray(points, dtype=official.np.int32))
    )


def pareto_filter(items):
    ordered = sorted(items, key=lambda it: (it["obj"][1], it["obj"][0]))
    result, best_f = [], None
    for item in ordered:
        if best_f is None or item["obj"][0] < best_f:
            result.append(item)
            best_f = item["obj"][0]
    return result


def select_best(items, k):
    chosen = list(items)
    while len(chosen) > k:
        full = hv([it["obj"] for it in chosen])
        worst = min(
            range(len(chosen)),
            key=lambda i: hv([it["obj"] for it in chosen[:i] + chosen[i + 1:]]) - full,
        )
        chosen.pop(worst)
    return chosen


def main():
    graph_path = find_file(GRAPH_FILE)
    official.udp = official.graph_torso_udp(
        os.path.abspath(graph_path), max_tw=500, max_workers=1
    )
    n = official.udp.n_nodes

    # 1) lexo te gjitha vektoret e vlefshem
    vectors, seen = [], set()
    with open(find_file(INPUT_FILE), "r", encoding="utf-8") as file:
        for line in file:
            try:
                x = [int(v) for v in line.split()]
            except ValueError:
                continue
            if len(x) != n + 1:
                continue
            if sorted(x[:-1]) != list(range(n)) or not (0 <= x[-1] < n):
                continue
            if tuple(x) in seen:
                continue
            seen.add(tuple(x))
            vectors.append(x)
    print(f"U lexuan {len(vectors)} vektore te vlefshem nga {INPUT_FILE}.")

    # 2) vlereso me evaluatorin zyrtar
    items = []
    for x in vectors:
        result = official.udp.fitness(official.np.asarray(x, dtype=official.np.int32))
        items.append({"obj": (int(result[0]), int(result[1])), "x": x})

    # 3) mbaj vetem Pareto front, pastaj deri ne MAX_SOLUTIONS me te mirat
    front = pareto_filter(items)
    top = select_best(front, MAX_SOLUTIONS)
    top.sort(key=lambda it: (it["obj"][1], it["obj"][0]))

    print(f"Pareto front: {len(front)} pika, per dorezim: {len(top)}.")
    print(f"-HV (zyrtar) i dorezimit: {hv([it['obj'] for it in top]):.0f}")
    for it in top:
        print(f"  f={it['obj'][0]:<5} t={it['obj'][1]}")

    # 4) shkruaj JSON
    submission = [
        {
            "decisionVector": [it["x"] for it in top],
            "problem": PROBLEM,
            "challenge": CHALLENGE,
        }
    ]
    out = os.path.join(BASE_DIR, OUTPUT_FILE)
    with open(out, "w", encoding="utf-8") as file:
        json.dump(submission, file)
    print(f"\nU ruajt: {out}")


if __name__ == "__main__":
    main()
