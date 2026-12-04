import heapq
import json
import math
import os
import random
import time

from torso import lexo_graf, eshte_permutacion
import esa_evaluator as official


# =========================================================
# KONFIGURIMI
# =========================================================
GRAPH_FILE = "data/spoc3/torso/easy.gr"
BASELINE_FILE = "baseline_easy.txt"
OUTPUT_FILE = "pareto_easy.txt"
BEST_OUTPUT_FILE = "best_easy.txt"
SUBMISSION_FILE = "submission_easy.json"
PROBLEM = "small-graph"          # kontrollo emrin ne faqen e konkursit
CHALLENGE = "spoc-3-torso-decompositions"
MAX_SOLUTIONS = 20
EXTRA_SEED_FILES = []

# Koha
TOTAL_SECONDS = 7 * 3600          # sa zgjat gjithe ekzekutimi
NE_CYCLE_SECONDS = 30 * 60        # neuroevolution per cikel
POLISH_CYCLE_SECONDS = 60 * 60    # polish per cikel
RANDOM_SEED = 5

# Neuroevolution
POPULATION_SIZE = 14
CHILDREN_PER_GENERATION = 12
RESTARTS_PER_GENOME = 3
MAX_OFFICIAL_POINTS = 60
MAX_DEGREE_CUTOFF = 100
INPUTS = 4
HIDDEN = 6
MUTATION_RATE = 0.25
MUTATION_SIGMA = 0.35

POLISH_WINDOWS = [3, 10, 30, 100]

QUICK_TEST = False
if QUICK_TEST:
    TOTAL_SECONDS = 600
    NE_CYCLE_SECONDS = 120
    POLISH_CYCLE_SECONDS = 120
    POPULATION_SIZE = 8
    CHILDREN_PER_GENERATION = 4


# =========================================================
# RRUGET E SKEDAREVE
# =========================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()


def find_file(name):
    for folder in (BASE_DIR, os.getcwd()):
        candidate = os.path.join(folder, name)
        if os.path.exists(candidate):
            return candidate
    return None


def out_path(name):
    return os.path.join(BASE_DIR, name)


# =========================================================
# EVALUATORI ZYRTAR: f DHE HYPERVOLUME
# =========================================================
_fitness_cache = {}
CACHE_LIMIT = 20000


def official_point(permutation, t):
    key = (tuple(permutation), t)
    if key not in _fitness_cache:
        if len(_fitness_cache) > CACHE_LIMIT:
            _fitness_cache.clear()
        x = [int(v) for v in permutation] + [int(t)]
        result = official.udp.fitness(official.np.asarray(x, dtype=official.np.int32))
        _fitness_cache[key] = (int(result[0]), int(result[1]))
    return _fitness_cache[key]


def hv_official(points):
    points = sorted(set(tuple(p) for p in points))
    if not points:
        return 0.0
    return float(
        official.combine_scores(official.np.asarray(points, dtype=official.np.int32))
    )


def ind_points(individual):
    return [item["objectives"] for item in individual["point_items"]]


def population_score(individuals):
    points = []
    for individual in individuals:
        points.extend(ind_points(individual))
    return hv_official(points)


def archive_score(archive):
    return hv_official([item["objectives"] for item in archive])


def pareto_filter(items):
    ordered = sorted(items, key=lambda it: (it["objectives"][1], it["objectives"][0]))
    result = []
    best_f = None
    for item in ordered:
        f = item["objectives"][0]
        if best_f is None or f < best_f:
            result.append(item)
            best_f = f
    return result


def choose_representative(archive):
    if not archive:
        raise ValueError("Pareto archive eshte bosh.")
    full = archive_score(archive)
    best = None
    for i, item in enumerate(archive):
        contribution = archive_score(archive[:i] + archive[i + 1:]) - full
        if best is None or contribution > best[0]:
            best = (contribution, item)
    return best[1]


def select_best(archive, k):
    """Mban k pikat me te mira per HV (heq ate me kontributin me te vogel)."""
    chosen = list(archive)
    while len(chosen) > k:
        full = archive_score(chosen)
        worst = min(
            range(len(chosen)),
            key=lambda i: archive_score(chosen[:i] + chosen[i + 1:]) - full,
        )
        chosen.pop(worst)
    return chosen


# =========================================================
# PROPOZIMI I T-VE
# =========================================================
def staircase(degrees, max_tw):
    n = len(degrees)
    suffix = [0] * (n + 1)
    for t in range(n - 1, -1, -1):
        suffix[t] = max(suffix[t + 1], degrees[t])

    points = []
    for t in range(n):
        if suffix[t] > max_tw:
            continue
        if t == 0 or suffix[t] != suffix[t - 1]:
            points.append((suffix[t], t))
    return points


def choose_cutpoints(proposals, n, k):
    if len(proposals) <= k:
        return [t for _, t in proposals]

    ordered = sorted(proposals, key=lambda p: p[1])
    gains = []
    prev_f = n
    for f, t in ordered:
        gains.append(((n - t) * max(0, prev_f - f), t))
        prev_f = f
    gains.sort(reverse=True)
    return [t for _, t in gains[:k]]


def official_items(permutation, degrees, screen_archive=None):
    """
    Pyet evaluatorin zyrtar per t-te e propozuara. Nese jepet screen_archive
    (vetem pasi polish-i ka verifikuar qe f zyrtar = max(degrees[t:])),
    anashkalohen propozimet qe arkivi i ka tashme te dominuara.
    """
    n = len(permutation)
    max_tw = official.udp.max_tw
    proposals = staircase(degrees, max_tw)

    if screen_archive:
        pts = [it["objectives"] for it in screen_archive]
        proposals = [
            (w, t) for w, t in proposals
            if not any(af <= w and at <= t for af, at in pts)
        ]
        if not proposals:
            return []

    items = []
    for t in choose_cutpoints(proposals, n, MAX_OFFICIAL_POINTS):
        f, returned_t = official_point(permutation, t)
        if returned_t == t and f <= max_tw:
            items.append({"objectives": (f, t), "x": list(permutation) + [t]})
    return pareto_filter(items)


# =========================================================
# RRJETI NEURONAL DHE GJENOMI
# =========================================================
def network_genome_size():
    return INPUTS * HIDDEN + HIDDEN + HIDDEN + 1


def heuristic_genome(w_degree, w_fill, w_ratio, w_avg):
    genome = [0.0] * network_genome_size()
    w2_start = INPUTS * HIDDEN + HIDDEN
    for i in range(INPUTS):
        genome[i * HIDDEN + i] = 1.5
    for j, weight in enumerate([w_degree, w_fill, w_ratio, w_avg]):
        genome[w2_start + j] = weight
    return genome


def random_genome(rng):
    base = rng.choice([
        heuristic_genome(2.0, 0.0, 0.0, 0.0),
        heuristic_genome(0.0, 2.0, 0.0, 0.0),
        heuristic_genome(1.0, 1.0, 0.0, 0.0),
        heuristic_genome(0.5, 1.0, 1.0, 0.0),
        heuristic_genome(1.0, 1.0, 0.0, 0.5),
    ])
    return [w + rng.gauss(0, 0.3) for w in base]


def neural_score(features, genome):
    b1_start = INPUTS * HIDDEN
    w2_start = b1_start + HIDDEN
    b2_index = w2_start + HIDDEN
    hidden_values = []

    for j in range(HIDDEN):
        z = genome[b1_start + j]
        for i in range(INPUTS):
            z += features[i] * genome[i * HIDDEN + j]
        hidden_values.append(math.tanh(z))

    result = genome[b2_index]
    for j in range(HIDDEN):
        result += hidden_values[j] * genome[w2_start + j]
    return result


# =========================================================
# KARAKTERISTIKAT E KULMIT
# =========================================================
def vertex_features(graph, vertex, n):
    neighbors = list(graph[vertex])
    degree = len(neighbors)
    fill_count = 0

    for i in range(degree):
        for j in range(i + 1, degree):
            if neighbors[j] not in graph[neighbors[i]]:
                fill_count += 1

    possible_pairs = degree * (degree - 1) // 2
    fill_ratio = fill_count / possible_pairs if possible_pairs else 0.0
    avg_neighbor_degree = (
        sum(len(graph[u]) for u in neighbors) / degree if degree else 0.0
    )

    return [
        math.log1p(degree) / math.log1p(max(1, n)),
        math.log1p(fill_count) / math.log1p(max(1, n * n)),
        fill_ratio,
        math.log1p(avg_neighbor_degree) / math.log1p(max(1, n)),
    ]


# =========================================================
# ELIMINIMI DHE NDERTIMI I PERMUTATION-IT
# =========================================================
def copy_graph(graph):
    return {v: set(neighbors) for v, neighbors in graph.items()}


def eliminate_vertex(graph, vertex):
    neighbors = list(graph[vertex])

    for i in range(len(neighbors)):
        for j in range(i + 1, len(neighbors)):
            a, b = neighbors[i], neighbors[j]
            graph[a].add(b)
            graph[b].add(a)

    for neighbor in neighbors:
        graph[neighbor].discard(vertex)

    del graph[vertex]
    return neighbors


def degrees_of_permutation(original_graph, permutation):
    graph = copy_graph(original_graph)
    degrees = []
    for vertex in permutation:
        degrees.append(len(eliminate_vertex(graph, vertex)))
    return degrees


def neural_ordering(original_graph, genome, tie_break, rng=None, grasp_k=1):
    graph = copy_graph(original_graph)
    n = len(graph)
    features = {v: vertex_features(graph, v, n) for v in graph}
    scores = {v: neural_score(features[v], genome) for v in graph}
    permutation = []
    degrees = []

    def key(v):
        return (scores[v], tie_break[v])

    while graph:
        if grasp_k > 1 and rng is not None and len(graph) > 1:
            vertex = rng.choice(heapq.nsmallest(grasp_k, graph, key=key))
        else:
            vertex = min(graph, key=key)

        if len(graph[vertex]) > MAX_DEGREE_CUTOFF:
            return None, None

        neighbors = eliminate_vertex(graph, vertex)

        degrees.append(len(neighbors))
        permutation.append(vertex)
        del scores[vertex]
        del features[vertex]

        affected = set(neighbors)
        for neighbor in neighbors:
            if neighbor in graph:
                affected.update(graph[neighbor])

        for v in affected:
            if v in graph:
                features[v] = vertex_features(graph, v, n)
                scores[v] = neural_score(features[v], genome)

    return permutation, degrees


# =========================================================
# VLERESIMI I GJENOMIT
# =========================================================
def evaluate_genome(graph, genome, tie_break, rng, restarts):
    start = time.time()
    items = []

    for r in range(restarts):
        if r == 0:
            tb, k = tie_break, 1
        else:
            tb = {v: rng.random() for v in graph}
            k = 2 if r == 1 else 3

        permutation, degrees = neural_ordering(graph, genome, tb, rng, k)
        if permutation is None:
            if r == 0:
                break
            continue

        items.extend(official_items(permutation, degrees))

    return {
        "genome": list(genome),
        "point_items": pareto_filter(items),
        "seconds": time.time() - start,
    }


# =========================================================
# POPULLATA
# =========================================================
def hypervolume_contributions(population):
    full = population_score(population)
    ranked = []
    for i, individual in enumerate(population):
        without = population[:i] + population[i + 1:]
        contribution = population_score(without) - full
        ranked.append((contribution, population_score([individual]), individual))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    return ranked


def choose_parent_pool(population, pool_size):
    ranked = hypervolume_contributions(population)
    return [item for _, _, item in ranked[:min(pool_size, len(ranked))]]


def select_survivors(candidates, population_size, rng):
    remaining = list(candidates)
    selected = []

    while remaining and len(selected) < population_size:
        best_key = None
        tied = []
        for candidate in remaining:
            key = (
                population_score(selected + [candidate]),
                population_score([candidate]),
            )
            if best_key is None or key < best_key:
                best_key = key
                tied = [candidate]
            elif key == best_key:
                tied.append(candidate)

        chosen = rng.choice(tied)
        selected.append(chosen)
        remaining.remove(chosen)

    return selected


def crossover(parent_a, parent_b, rng):
    return [a if rng.random() < 0.5 else b for a, b in zip(parent_a, parent_b)]


def mutate(genome, rng):
    for i in range(len(genome)):
        if rng.random() < MUTATION_RATE:
            genome[i] = max(-5.0, min(5.0, genome[i] + rng.gauss(0, MUTATION_SIGMA)))
    return genome


# =========================================================
# RUAJTJA E PROGRESIT
# =========================================================
def save_solutions(filename, items):
    with open(filename, "w", encoding="utf-8") as file:
        for item in items:
            file.write(" ".join(map(str, item["x"])) + "\n")


def save_submission(items):
    submission = [{
        "decisionVector": [item["x"] for item in items],
        "problem": PROBLEM,
        "challenge": CHALLENGE,
    }]
    with open(out_path(SUBMISSION_FILE), "w", encoding="utf-8") as file:
        json.dump(submission, file)


def checkpoint(archive, state):
    score = archive_score(archive)
    if score < state["best"] - 1e-9:
        state["best"] = score
        save_solutions(out_path(OUTPUT_FILE), archive)
        save_solutions(out_path(BEST_OUTPUT_FILE), [choose_representative(archive)])
        save_submission(select_best(archive, MAX_SOLUTIONS))
        print(
            f"   >> arkivi u permiresua: -HV(zyrtar)={score:.0f}, "
            f"pika={len(archive)} (ruajtur)",
            flush=True,
        )


# =========================================================
# SEEDS
# =========================================================
def parse_ints(text):
    try:
        return [int(v) for v in text.split()]
    except ValueError:
        return None


def load_permutations(filename, n):
    with open(filename, "r", encoding="utf-8") as file:
        text = file.read()

    def valid(values):
        if values is not None and len(values) == n + 1:
            values = values[:-1]
        if values is not None and len(values) == n and eshte_permutacion(values, n):
            return values
        return None

    perms = []
    for line in text.splitlines():
        values = valid(parse_ints(line))
        if values is not None:
            perms.append(values)

    if not perms:
        values = valid(parse_ints(text))
        if values is not None:
            perms.append(values)
    return perms


def load_seed_items(graph):
    n = len(graph)
    seen = set()
    items = []
    names = [BASELINE_FILE, OUTPUT_FILE, BEST_OUTPUT_FILE] + list(EXTRA_SEED_FILES)

    for name in names:
        filename = find_file(name)
        if filename is None:
            print(f"Seed '{name}' nuk u gjet (kerkuar ne {BASE_DIR}).", flush=True)
            continue
        perms = load_permutations(filename, n)
        new = 0
        for perm in perms:
            key = tuple(perm)
            if key in seen:
                continue
            seen.add(key)
            items.extend(official_items(perm, degrees_of_permutation(graph, perm)))
            new += 1
        print(f"Seed '{name}': {len(perms)} permutime, {new} te reja.", flush=True)

    return pareto_filter(items)


# =========================================================
# NEUROEVOLUTION
# =========================================================
def neuroevolution(graph, seed_archive, state, time_budget, seed):
    rng = random.Random(seed)
    tie_rng = random.Random(0)
    tie_break = {v: tie_rng.random() for v in graph}
    deadline = time.time() + time_budget

    archive = list(seed_archive)

    genomes = [
        heuristic_genome(2.0, 0.0, 0.0, 0.0),
        heuristic_genome(0.0, 2.0, 0.0, 0.0),
        heuristic_genome(1.0, 1.0, 0.0, 0.0),
        heuristic_genome(0.5, 1.0, 1.0, 0.0),
        heuristic_genome(1.0, 1.0, 0.0, 0.5),
    ]
    while len(genomes) < POPULATION_SIZE:
        genomes.append(random_genome(rng))

    print("\n[Neuroevolution] Duke vleresuar popullaten fillestare...", flush=True)
    population = []
    for index, genome in enumerate(genomes):
        individual = evaluate_genome(graph, genome, tie_break, rng, RESTARTS_PER_GENOME)
        population.append(individual)
        archive = pareto_filter(archive + individual["point_items"])
        checkpoint(archive, state)

    population = select_survivors(population, POPULATION_SIZE, rng)
    print(
        f"Fillimi: -HV(popullata)={population_score(population):.0f}, "
        f"-HV(arkivi)={archive_score(archive):.0f}, pika={len(archive)}",
        flush=True,
    )

    generation = 0
    while time.time() < deadline:
        generation += 1
        generation_start = time.time()
        parent_pool = choose_parent_pool(population, max(2, POPULATION_SIZE // 2))
        children = []

        for _ in range(CHILDREN_PER_GENERATION):
            if time.time() >= deadline:
                break
            parent_a = rng.choice(parent_pool)["genome"]
            parent_b = rng.choice(parent_pool)["genome"]
            child_genome = mutate(crossover(parent_a, parent_b, rng), rng)
            children.append(
                evaluate_genome(graph, child_genome, tie_break, rng, RESTARTS_PER_GENOME)
            )

        for child in children:
            archive = pareto_filter(archive + child["point_items"])
        population = select_survivors(population + children, POPULATION_SIZE, rng)

        print(
            f"Brezi {generation}: -HV(popullata)={population_score(population):.0f}, "
            f"-HV(arkivi)={archive_score(archive):.0f}, "
            f"Koha={time.time() - generation_start:.1f}s",
            flush=True,
        )
        checkpoint(archive, state)

    return archive


# =========================================================
# POLISH: HILL CLIMBING LOKAL ME HV TE ARKIVIT
# =========================================================
def polish(graph, archive, seconds, state, seed):
    if seconds <= 0 or not archive:
        return archive

    rng = random.Random(seed)
    n = len(graph)
    deadline = time.time() + seconds
    score = archive_score(archive)
    degree_cache = {}

    def get_degrees(key):
        if key not in degree_cache:
            if len(degree_cache) > 500:
                degree_cache.clear()
            degree_cache[key] = degrees_of_permutation(graph, key)
        return degree_cache[key]

    # Kontroll: f zyrtar = max(degrees[t:]) per cdo pike te arkivit?
    mismatches = 0
    for item in archive:
        key = tuple(item["x"][:-1])
        t = item["x"][-1]
        if max(get_degrees(key)[t:]) != item["objectives"][0]:
            mismatches += 1
    use_screen = (mismatches == 0)
    print(
        f"\n[Polish] {len(archive)} pika, {seconds:.0f}s. Kontroll f: "
        f"{mismatches} mospermbajtje, filtrimi={'aktiv' if use_screen else 'joaktiv'}",
        flush=True,
    )

    moves = accepted = 0
    last_print = time.time()

    while time.time() < deadline:
        parent_item = rng.choice(archive)
        parent_key = tuple(parent_item["x"][:-1])
        degrees = get_degrees(parent_key)

        if rng.random() < 0.7:
            top = max(degrees)
            i = rng.choice([p for p, d in enumerate(degrees) if d >= top - 1])
        else:
            i = rng.randrange(n)

        window = rng.choice(POLISH_WINDOWS)
        j = min(n - 1, max(0, i + rng.randint(-window, window)))
        if i == j:
            continue

        child = list(parent_key)
        if rng.random() < 0.5:
            child[i], child[j] = child[j], child[i]
        else:
            child.insert(j, child.pop(i))

        child_degrees = degrees_of_permutation(graph, child)
        child_items = official_items(
            child, child_degrees, archive if use_screen else None
        )
        moves += 1

        if child_items:
            new_archive = pareto_filter(archive + child_items)
            new_score = archive_score(new_archive)
            if new_score < score - 1e-9:
                accepted += 1
                archive = new_archive
                score = new_score
                degree_cache[tuple(child)] = child_degrees
                checkpoint(archive, state)

        if time.time() - last_print > 120:
            last_print = time.time()
            print(
                f"Polish: {moves} levizje, {accepted} te pranuara, "
                f"-HV(arkivi)={score:.0f}",
                flush=True,
            )

    print(f"Polish: {moves} levizje, {accepted} te pranuara.", flush=True)
    return archive


# =========================================================
# LEXIMI I GRAFIT
# =========================================================
def load_graph(filename):
    edges = []
    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.split()
            if len(parts) == 2:
                edges.append((int(parts[0]), int(parts[1])))
    return lexo_graf(edges), len(edges)


# =========================================================
# SHTYPJA E REZULTATEVE
# =========================================================
def print_results(graph, edge_count, archive, representative, start_time, graph_name):
    n = len(graph)
    print("\n" + "=" * 60)
    print("              NEUROEVOLUTION (NATEN)")
    print("                 REZULTATET")
    print("=" * 60)
    print(f"  Grafi                  : {graph_name}")
    print(f"  Numri i kulmeve        : {n}")
    print(f"  Numri i skajeve        : {edge_count}")
    print(f"  Numri i zgjidhjeve     : {len(archive)}")
    print(f"  Hypervolume (-HV)      : {archive_score(archive):.0f}")
    print(f"  Koha totale            : {time.time() - start_time:.1f} sekonda")
    print("\n[PARETO FRONT]")
    print(f"  {'Nr.':<6}{'f (torso size)':<22}{'t (threshold)':<18}")
    print("  " + "-" * 46)
    for i, item in enumerate(
        sorted(archive, key=lambda x: (x["objectives"][1], x["objectives"][0])),
        start=1,
    ):
        f, t = item["objectives"]
        print(f"  {i:<6}{f:<22}{t:<18}")
    print("\n[FAJLLAT E RUAJTUR]")
    print(f"  Pareto solutions : {out_path(OUTPUT_FILE)}")
    print(f"  Best solution    : {out_path(BEST_OUTPUT_FILE)}")
    print(f"  Dorezimi (JSON)  : {out_path(SUBMISSION_FILE)}")
    print("=" * 60)


# =========================================================
# EKZEKUTIMI KRYESOR
# =========================================================
if __name__ == "__main__":
    start_time = time.time()
    deadline = start_time + TOTAL_SECONDS
    graph_file = find_file(GRAPH_FILE)

    if graph_file is None:
        raise FileNotFoundError(f"Nuk u gjet grafi '{GRAPH_FILE}' ne {BASE_DIR}")

    graph, edge_count = load_graph(graph_file)

    official.udp = official.graph_torso_udp(
        os.path.abspath(graph_file),
        max_tw=500,
        max_workers=1,
    )

    n = len(graph)
    if n != official.udp.n_nodes or set(graph) != set(range(official.udp.n_nodes)):
        raise ValueError("Grafi i torso.py nuk perputhet me graf-in e evaluator-it zyrtar.")

    print("=" * 50)
    print(f"  Graph file : {GRAPH_FILE}  |  Vertices: {n}  |  Edges: {edge_count}")
    print(f"  Koha totale: {TOTAL_SECONDS / 3600:.1f} ore, seed={RANDOM_SEED}")
    print("=" * 50)

    archive = load_seed_items(graph)
    state = {"best": archive_score(archive) if archive else 0.0}
    if archive:
        print(f"\n-HV(zyrtar) nga seeds: {state['best']:.0f} ({len(archive)} pika)", flush=True)
        save_submission(select_best(archive, MAX_SOLUTIONS))

    cycle = 0
    while True:
        remaining = deadline - time.time()
        if remaining < 300:
            break
        cycle += 1
        print(f"\n######## CIKLI {cycle} (mbeten {remaining / 60:.0f} min) ########", flush=True)

        if remaining > 600:
            archive = neuroevolution(
                graph, archive, state,
                min(NE_CYCLE_SECONDS, remaining - 300),
                seed=RANDOM_SEED + cycle * 10,
            )
            checkpoint(archive, state)

        remaining = deadline - time.time()
        if remaining < 60:
            break
        archive = polish(
            graph, archive, min(POLISH_CYCLE_SECONDS, remaining), state,
            seed=RANDOM_SEED + cycle * 10 + 1,
        )
        checkpoint(archive, state)

    for index, item in enumerate(archive, start=1):
        x = item["x"]
        if len(x) != n + 1 or not eshte_permutacion(x[:-1], n):
            raise ValueError(f"Zgjidhja {index} nuk ka format valid.")
        if not isinstance(x[-1], int) or not (0 <= x[-1] < n):
            raise ValueError(f"Threshold i zgjidhjes {index} nuk eshte valid.")

    top = select_best(archive, MAX_SOLUTIONS)
    save_submission(top)
    representative = choose_representative(archive)
    print_results(graph, edge_count, archive, representative, start_time, GRAPH_FILE)
    print(f"\nPer dorezim: {len(top)} zgjidhje, -HV={archive_score(top):.0f}")