import heapq
import math
import os
import random
import time

from torso import lexo_graf, eshte_permutacion
import esa_evaluator as official


# =========================================================
# KONFIGURIMI
# =========================================================
GRAPH_FILE = "data/spoc3/torso/medium.gr"
BASELINE_FILE = "results/baseline_medium.txt"
OUTPUT_FILE = "results/pareto_medium.txt"
BEST_OUTPUT_FILE = "results/best_medium.txt"  # nje x perfaqesuese
EXTRA_SEED_FILES = []   # p.sh. ["me_e_mira_neuroevolution_v2_large.txt"]

POPULATION_SIZE = 20
CHILDREN_PER_GENERATION = 8
RESTARTS_PER_GENOME = 1
MAX_OFFICIAL_POINTS = 6
TIME_BUDGET_SECONDS = 28800
POLISH_SECONDS = 1800
POLISH_WINDOW = 30
RANDOM_SEED = 1
QUICK_TEST = False

if QUICK_TEST:
    POPULATION_SIZE = 12
    CHILDREN_PER_GENERATION = 8
    RESTARTS_PER_GENOME = 6
    MAX_OFFICIAL_POINTS = 25
    TIME_BUDGET_SECONDS = 120
    POLISH_SECONDS = 1800

INPUTS = 4
HIDDEN = 6
MUTATION_RATE = 0.12
MUTATION_SIGMA = 0.18


# =========================================================
# RRUGET E SKEDAREVE
# =========================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()


# Te gjitha rezultatet dhe seed-at ruhen/kërkohen brenda folderit results.
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def find_file(name):
    # Nëse jepet path absolut, përdore direkt.
    if os.path.isabs(name) and os.path.exists(name):
        return name

    # Së pari kërko te results (seed-at janë aty), pastaj në root.
    candidates = [
        os.path.join(RESULTS_DIR, os.path.basename(name)),
        os.path.join(BASE_DIR, name),
        os.path.join(os.getcwd(), name),
        os.path.join(os.getcwd(), "results", os.path.basename(name)),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def out_path(name):
    # Gjithmonë ruaji output-et në results, pa krijuar results/results.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, os.path.basename(name))


# =========================================================
# EVALUATORI ZYRTAR: f DHE HYPERVOLUME
# =========================================================
_fitness_cache = {}


def official_point(permutation, t):
    """(f, t) nga evaluatori zyrtar. Rezultatet ruhen ne cache."""
    key = (tuple(permutation), t)
    if key not in _fitness_cache:
        x = [int(v) for v in permutation] + [int(t)]
        result = official.udp.fitness(official.np.asarray(x, dtype=official.np.int32))
        _fitness_cache[key] = (int(result[0]), int(result[1]))
    return _fitness_cache[key]


def hv_official(points):
    """-HV nga official.combine_scores; sa me negativ, aq me mire."""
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
    """Mban pikat jo-te-dominuara (f, t) te kthyera nga evaluatori zyrtar."""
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
    """Zgjedh deri ne k vlera t me kontributin me te madh te pritshem."""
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


def official_items(permutation, degrees):
    """Pyet evaluatorin zyrtar per t-te e propozuara; kthen pikat zyrtare."""
    n = len(permutation)
    max_tw = official.udp.max_tw
    proposals = staircase(degrees, max_tw)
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


def random_genome(rng):
    return [rng.gauss(0, 0.5) for _ in range(network_genome_size())]


def heuristic_genome(w_degree, w_fill, w_ratio, w_avg):
    genome = [0.0] * network_genome_size()
    w2_start = INPUTS * HIDDEN + HIDDEN
    for i in range(INPUTS):
        genome[i * HIDDEN + i] = 1.5
    for j, weight in enumerate([w_degree, w_fill, w_ratio, w_avg]):
        genome[w2_start + j] = weight
    return genome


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
    """Shkallet e eliminimit per nje permutation te dhene (vetem per propozim t-sh)."""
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

        neighbors = eliminate_vertex(graph, vertex)

        # Nuk vendosim cutoff artificial për width-in.
        # Kufiri zyrtar kontrollohet nga evaluatori (max_tw=500).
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


def checkpoint(archive, state):
    score = archive_score(archive)
    if score < state["best"] - 1e-9:
        state["best"] = score
        save_solutions(out_path(OUTPUT_FILE), archive)
        save_solutions(out_path(BEST_OUTPUT_FILE), [choose_representative(archive)])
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
def neuroevolution(graph, seed_archive, state, time_budget, seed=RANDOM_SEED):
    rng = random.Random(seed)
    tie_rng = random.Random(0)
    tie_break = {v: tie_rng.random() for v in graph}
    deadline = time.time() + time_budget

    archive = list(seed_archive)

    genomes = [
        heuristic_genome(2.0, 0.0, 0.0, 0.0),   # min-degree
        heuristic_genome(0.0, 2.0, 0.0, 0.0),   # min-fill
        heuristic_genome(1.0, 1.0, 0.0, 0.0),
        heuristic_genome(0.5, 1.0, 1.0, 0.0),
        heuristic_genome(1.0, 1.0, 0.0, 0.5),
    ]
    while len(genomes) < POPULATION_SIZE:
        genomes.append(random_genome(rng))

    print("\nDuke vleresuar popullaten fillestare...", flush=True)
    population = []
    for index, genome in enumerate(genomes):
        
        individual = evaluate_genome(graph, genome, tie_break, rng, RESTARTS_PER_GENOME)
        population.append(individual)
        archive = pareto_filter(archive + individual["point_items"])

        if individual["point_items"]:
            own = (
                f"pika={len(individual['point_items'])}, "
                f"-HV(individi)={population_score([individual]):.0f}"
            )
        else:
            own = "nuk prodhoi pika zyrtare"
        print(
            f"Individi {index + 1}: {own}, -HV(arkivi)={archive_score(archive):.0f}, "
            f"Koha={individual['seconds']:.1f}s",
            flush=True,
        )
        checkpoint(archive, state)

    population = select_survivors(population, POPULATION_SIZE, rng)
    print(
        f"\nFillimi: -HV(popullata)={population_score(population):.0f}, "
        f"-HV(arkivi)={archive_score(archive):.0f}, pika Pareto={len(archive)}",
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
            f"-HV(arkivi)={archive_score(archive):.0f}, Pika Pareto={len(archive)}, "
            f"Koha={time.time() - generation_start:.1f}s",
            flush=True,
        )
        checkpoint(archive, state)

    return archive


# =========================================================
# POLISH: HILL CLIMBING LOKAL
# =========================================================
def polish(graph, archive, seconds, state, seed=RANDOM_SEED + 1):
    if seconds <= 0 or not archive:
        return archive

    rng = random.Random(seed)
    n = len(graph)
    deadline = time.time() + seconds

    pool = {}
    for item in archive:
        key = tuple(item["x"][:-1])
        if key in pool:
            continue
        degrees = degrees_of_permutation(graph, key)
        items = official_items(list(key), degrees)
        pool[key] = {
            "degrees": degrees,
            "hv": hv_official([it["objectives"] for it in items]),
        }

    print(f"\nPolish: {len(pool)} permutime fillestare, {seconds}s.", flush=True)
    moves = accepted = 0

    while time.time() < deadline:
        parent_key = rng.choice(list(pool))
        parent = pool[parent_key]
        degrees = parent["degrees"]

        if rng.random() < 0.5:
            top = max(degrees)
            i = rng.choice([p for p, d in enumerate(degrees) if d >= top - 1])
        else:
            i = rng.randrange(n)
        j = min(n - 1, max(0, i + rng.randint(-POLISH_WINDOW, POLISH_WINDOW)))
        if i == j:
            continue

        child = list(parent_key)
        child[i], child[j] = child[j], child[i]
        child_key = tuple(child)
        if child_key in pool:
            continue

        child_degrees = degrees_of_permutation(graph, child)
        child_items = official_items(child, child_degrees)
        child_hv = hv_official([it["objectives"] for it in child_items])
        moves += 1

        if child_hv <= parent["hv"]:
            accepted += 1
            del pool[parent_key]
            pool[child_key] = {"degrees": child_degrees, "hv": child_hv}
            archive = pareto_filter(archive + child_items)
            checkpoint(archive, state)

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
def print_results(graph, edge_count, archive, representative,
                  start_time, graph_name):

    n = len(graph)

    print("\n" + "=" * 60)
    print("              NEUROEVOLUTION V2")
    print("                 REZULTATET")
    print("=" * 60)

    print("\n[INFORMACIONET E GRAFIT]")
    print(f"  Grafi                  : {graph_name}")
    print(f"  Numri i kulmeve        : {n}")
    print(f"  Numri i skajeve        : {edge_count}")

    print("\n[REZULTATI PERFUNDIMTAR]")
    print(f"  Numri i zgjidhjeve     : {len(archive)}")
    print(f"  Hypervolume (-HV)      : {archive_score(archive):.0f}")
    print(f"  Koha totale            : {time.time() - start_time:.1f} sekonda")

    print("\n[ZGJIDHJA PERFAQESUESE]")
    print(f"  f (torso size)         : {representative['objectives'][0]}")
    print(f"  t (threshold)          : {representative['x'][-1]}")
    print(f"  Gjatësia e vektorit    : {len(representative['x'])}")

    print("\n[PARETO FRONT]")
    print(f"  {'Nr.':<6}{'f (torso size)':<22}{'t (threshold)':<18}")
    print("  " + "-" * 46)

    ordered_archive = sorted(
        archive,
        key=lambda x: (
            x["objectives"][1],
            x["objectives"][0]
        )
    )

    for i, item in enumerate(ordered_archive, start=1):
        f, t = item["objectives"]
        print(f"  {i:<6}{f:<22}{t:<18}")

    print("\n[FAJLLAT E RUAJTUR]")
    print(f"  Pareto solutions : {out_path(OUTPUT_FILE)}")
    print(f"  Best solution    : {out_path(BEST_OUTPUT_FILE)}")

    print("\n" + "=" * 60)
    print("              EKZEKUTIMI PERFUNDOI")
    print("=" * 60)


# =========================================================
# EKZEKUTIMI KRYESOR
# =========================================================
if __name__ == "__main__":
    start_time = time.time()
    graph_file = find_file(GRAPH_FILE)

    if graph_file is None:
        raise FileNotFoundError(
            f"Nuk u gjet grafi '{GRAPH_FILE}' ne {BASE_DIR}"
        )

    graph, edge_count = load_graph(graph_file)

    official.udp = official.graph_torso_udp(
        os.path.abspath(graph_file),
        max_tw=500,
        max_workers=1,
    )

    n = len(graph)

    if n != official.udp.n_nodes or set(graph) != set(range(official.udp.n_nodes)):
        raise ValueError(
            "Grafi i torso.py nuk perputhet me graf-in e evaluator-it zyrtar."
        )

    print("\n" + "=" * 50)
    print("             GRAPH INFORMATION")
    print("=" * 50)
    print(f"  Graph file       : {GRAPH_FILE}")
    print(f"  Vertices         : {n}")
    print(f"  Edges            : {edge_count}")
    print(f"  Working folder   : {BASE_DIR}")
    print(f"  Evaluator        : Official evaluator")
    print(f"  Parametrat       : POP={POPULATION_SIZE}, RESTARTS={RESTARTS_PER_GENOME}, "
      f"BUDGET={TIME_BUDGET_SECONDS}, POLISH={POLISH_SECONDS}, QUICK={QUICK_TEST}")
    print("=" * 50)

    kernel = copy_graph(graph)
    changed = True

    while changed:
        changed = False
        for v in list(kernel):
            if v in kernel and len(kernel[v]) <= 2:
                eliminate_vertex(kernel, v)
                changed = True

    print(
        f"\n  Kernel           : {len(kernel)} vertices, "
        f"{sum(len(a) for a in kernel.values()) // 2} edges"
    )

    if QUICK_TEST:
        print(
            "\n*** QUICK_TEST=True: prove e shkurter. "
            "Vendose False per ekzekutim te plote. ***"
        )

    print("\n" + "=" * 50)
    print("                  SEEDS")
    print("=" * 50)

    seed_archive = load_seed_items(graph)

    state = {
        "best": archive_score(seed_archive) if seed_archive else 0.0
    }

    if seed_archive:
        print(
            f"\n-HV(zyrtar) nga seeds: {state['best']:.0f} "
            f"({len(seed_archive)} pika Pareto)",
            flush=True,
        )

    archive = neuroevolution(
        graph,
        seed_archive,
        state,
        TIME_BUDGET_SECONDS
    )

    archive = polish(
        graph,
        archive,
        POLISH_SECONDS,
        state
    )

    checkpoint(archive, state)

    # Kontroll formati para perfundimit (pa thirrje te reja zyrtare)
    for index, item in enumerate(archive, start=1):
        x = item["x"]

        if len(x) != n + 1 or not eshte_permutacion(x[:-1], n):
            raise ValueError(
                f"Zgjidhja {index} nuk ka format valid."
            )

        if not isinstance(x[-1], int) or not (0 <= x[-1] < n):
            raise ValueError(
                f"Threshold i zgjidhjes {index} nuk eshte valid."
            )

    representative = choose_representative(archive)

    # Shtypja e rezultateve perfundimtare
    print_results(
        graph,
        edge_count,
        archive,
        representative,
        start_time,
        GRAPH_FILE
    )