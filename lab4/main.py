"""ЛР № 4. Сравнение перестановочного и меметического ГА на евклидовом TSP."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LABELS = {"ga": "Базовый ГА", "memetic": "Меметический ГА"}


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def make_points(spec):
    rng = np.random.default_rng(spec["seed"])
    n = spec["size"]
    geometry = spec["geometry"]
    if geometry == "uniform":
        return rng.uniform(0, 1000, (n, 2))
    if geometry == "clusters":
        centers = np.array([[200, 240], [790, 250], [280, 770], [780, 750]])
        labels = rng.permutation(n) % len(centers)
        return centers[labels] + rng.normal(0, 70, (n, 2))
    if geometry == "ring":
        angle = (np.arange(n) + rng.uniform(-0.22, 0.22, n)) * 2 * np.pi / n
        radii = rng.uniform(360, 475, n)
        points = 500 + radii[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        return points[rng.permutation(n)]
    raise ValueError(f"Неизвестная геометрия: {geometry}")


def generate_data(config_path, cfg):
    folder = config_path.with_name("data")
    folder.mkdir(parents=True, exist_ok=True)
    for spec in cfg["instances"]:
        points = make_points(spec)
        write_csv(folder / (spec["name"] + ".csv"), ["id", "x", "y"],
                  ((i, f"{x:.8f}", f"{y:.8f}") for i, (x, y) in enumerate(points, 1)))


def length(distances, routes):
    return distances[routes, np.roll(routes, -1, axis=-1)].sum(axis=-1)


class EdgeMeter:
    def __init__(self, distances):
        self.distances = distances
        self.full_routes = 0
        self.move_checks = 0

    @property
    def work(self):
        return self.full_routes * len(self.distances) + 4 * self.move_checks

    def lengths(self, routes):
        self.full_routes += len(routes)
        return length(self.distances, routes)

    def move_delta(self, a, b, c, d):
        self.move_checks += a.size
        m = self.distances
        return (m[a, c] + m[b, d]) - (m[a, b] + m[c, d])


def ox(first, second, left, right):
    """OX: отрезок первого родителя и циклическое заполнение из второго."""
    n = len(first)
    child = np.empty_like(first)
    child[left:right] = first[left:right]
    used = np.zeros(n, dtype=bool)
    used[child[left:right]] = True
    cyclic = np.roll(second, -right)
    remaining = cyclic[~used[cyclic]]
    child[right:] = remaining[:n - right]
    child[:left] = remaining[n - right:]
    return child


def reproduce(population, fitness, count, rng, cfg):
    n = population.shape[1]
    candidates = rng.integers(len(population), size=(count, 2, cfg["tournament"]))
    winner = fitness[candidates].argmin(axis=2)
    parents = np.take_along_axis(candidates, winner[:, :, None], axis=2)[:, :, 0]
    children = np.empty((count, n), dtype=int)
    crosses = rng.random(count) < cfg["crossover_probability"]
    mutates = rng.random(count) < cfg["mutation_probability"]
    for i, (a, b) in enumerate(parents):
        if crosses[i]:
            left, last = sorted(rng.choice(n, 2, replace=False))
            children[i] = ox(population[a], population[b], left, last + 1)
        else:
            children[i] = population[a]
        if mutates[i]:
            left, last = sorted(rng.choice(n, 2, replace=False))
            children[i, left:last + 1] = children[i, left:last + 1][::-1]
    return children


def valid_2opt_pairs(n):
    i, j = np.triu_indices(n, k=2)
    allowed = (i != 0) | (j != n - 1)
    return np.column_stack((i[allowed], j[allowed]))


def local_search(routes, values, meter, pairs, rng, passes):
    count, n = routes.shape
    rows = np.arange(count)[:, None]
    probes = n // passes
    for _ in range(passes):
        choices = pairs[rng.integers(len(pairs), size=(count, probes))]
        i, j = choices[:, :, 0], choices[:, :, 1]
        delta = meter.move_delta(routes[rows, i], routes[rows, i + 1],
                                 routes[rows, j], routes[rows, (j + 1) % n])
        column = delta.argmin(axis=1)
        best_delta = delta[rows[:, 0], column]
        for row in np.flatnonzero(best_delta < -1e-10):
            left, right = choices[row, column[row]]
            routes[row, left + 1:right + 1] = routes[row, left + 1:right + 1][::-1]
            values[row] += best_delta[row]


def search(distances, cfg, seed, method):
    n = len(distances)
    passes = cfg["local_passes"]
    if passes < 1 or n % passes:
        raise ValueError("Число городов должно делиться на число проходов 2-opt")
    evolutionary, local = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    size = cfg["population"]
    elite = cfg["elite"]
    count = size - elite
    stride = 5 if method == "ga" else 1
    generations = cfg["memetic_generations"] * stride
    population = np.vstack([evolutionary.permutation(n) for _ in range(size)])
    meter = EdgeMeter(distances)
    fitness = meter.lengths(population)
    pairs = valid_2opt_pairs(n)
    best = [(meter.work, float(fitness.min()))]
    for g in range(1, generations + 1):
        elite_idx = np.argsort(fitness, kind="stable")[:elite]
        children = reproduce(population, fitness, count, evolutionary, cfg)
        values = meter.lengths(children)
        if method == "memetic":
            local_search(children, values, meter, pairs, local, passes)
        population = np.vstack((population[elite_idx], children))
        fitness = np.concatenate((fitness[elite_idx], values))
        if g % stride == 0:
            best.append((meter.work, float(fitness.min())))
    winner = fitness.argmin()
    route = population[winner]
    result = float(length(distances, route))
    if not np.isclose(result, fitness[winner], atol=1e-8, rtol=0) or len(np.unique(route)) != n:
        raise RuntimeError("Нарушен инвариант длины или перестановки")
    best[-1] = (best[-1][0], result)
    return route, best, meter


def mst_size(distances):
    """Алгоритм Прима для полного графа с симметричными расстояниями."""
    visited = np.zeros(len(distances), dtype=bool)
    nearest = np.full(len(distances), np.inf)
    nearest[0] = 0
    total = 0.0
    for _ in nearest:
        i = np.argmin(np.where(visited, np.inf, nearest))
        visited[i] = True
        total += nearest[i]
        nearest = np.minimum(nearest, distances[i])
    return total


def lower_bound(distances):
    """Максимум нижних оценок 1-дерева по всем возможным выделенным вершинам."""
    bounds = []
    for root in range(len(distances)):
        remaining = np.arange(len(distances)) != root
        root_edge = np.sort(distances[root, remaining])[:2].sum()
        bounds.append(mst_size(distances[np.ix_(remaining, remaining)]) + root_edge)
    return max(bounds)


def write_plots(output, results, variants):
    colors = {"ga": "#a8542c", "memetic": "#185e82"}
    n = len(results)
    fig, grid = plt.subplots(1, n, figsize=(4 * n, 3.65), squeeze=False, layout="constrained")
    for ax, (name, item) in zip(grid[0], results.items()):
        for method, histories in item["history"].items():
            series = np.array(histories)
            x = series[0, :, 0] / 1000
            y = series[:, :, 1]
            ax.plot(x, np.median(y, axis=0), label=LABELS[method], color=colors[method])
            p25, p75 = np.quantile(y, [0.25, 0.75], axis=0)
            ax.fill_between(x, p25, p75, color=colors[method], alpha=0.16)
        ax.set(title=name, xlabel="Обращения к матрице, тыс.", ylabel="Лучшая длина")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "convergence.png", dpi=175)
    plt.close(fig)

    fig, grid = plt.subplots(len(variants), n, figsize=(3.55 * n, 3.3 * len(variants)),
                             squeeze=False, layout="constrained")
    for col, (name, item) in enumerate(results.items()):
        points = item["points"]
        for row, (method, (value, seed, route)) in enumerate(item["demo"].items()):
            ax = grid[row, col]
            closed = points[np.r_[route, route[0]]]
            ax.plot(closed[:, 0], closed[:, 1], color=colors[method], linewidth=1)
            ax.scatter(points[:, 0], points[:, 1], color="#222222", s=9, zorder=3)
            ax.set_title(f"{name} · {LABELS[method]}\nL = {value:.1f} · seed {seed}", fontsize=10)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.savefig(output / "routes.png", dpi=175)
    plt.close(fig)


def run(config_path, output, selected, seed, variant):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    specs = [spec for spec in cfg["instances"] if selected is None or spec["name"] == selected]
    if not specs:
        raise ValueError(f"Не найден набор {selected}")
    variants = list(LABELS) if variant is None else [variant]
    seeds = cfg["seeds"] if seed is None else [seed]
    output.mkdir(parents=True, exist_ok=True)
    trials, trajectories, route_rows, summary, paired, references, results = [], [], [], [], [], [], {}
    for spec in specs:
        name = spec["name"]
        data = np.loadtxt(config_path.with_name("data") / (name + ".csv"), delimiter=",", skiprows=1)
        if len(data) != spec["size"] or not np.array_equal(data[:, 0], np.arange(1, len(data) + 1)):
            raise ValueError(f"В {name} ожидается последовательная нумерация городов")
        points = data[:, 1:]
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        bound = lower_bound(distances)
        references.append([name, len(points), spec["seed"], bound])
        curves, tour_data, by_method = {}, {}, {}
        for method in variants:
            curves[method] = []
            by_method[method] = []
            best = None
            for run_seed in seeds:
                route, history, meter = search(distances, cfg, run_seed, method)
                final = history[-1][1]
                expected = (cfg["population"] + 5 * cfg["memetic_generations"]
                            * (cfg["population"] - cfg["elite"])) * len(points)
                if final + 1e-8 < bound or meter.work != expected:
                    raise RuntimeError("Нарушена нижняя граница или бюджет")
                by_method[method].append(final)
                curves[method].append(history)
                trials.append([name, method, run_seed, meter.work, meter.full_routes,
                               meter.move_checks, final, 100 * (final / bound - 1)])
                trajectories.extend([name, method, run_seed, work, value] for work, value in history)
                route_rows.append([name, method, run_seed, final, " ".join(str(i + 1) for i in route)])
                if best is None or final < best[0]:
                    best = (final, run_seed, route)
            tour_data[method] = best
            values = np.array(by_method[method])
            summary.append([name, method, len(values), values.min(), values.mean(), np.median(values),
                            values.std(), values.max(), 100 * (values.min() / bound - 1)])
        if len(variants) == 2:
            ga = np.array(by_method["ga"])
            ma = np.array(by_method["memetic"])
            delta = ga - ma
            wins = int((delta > 1e-8).sum())
            ties = int((np.abs(delta) <= 1e-8).sum())
            paired.append([name, wins, ties, len(delta) - wins - ties, np.median(100 * delta / ga)])
        results[name] = {"points": points, "history": curves, "demo": tour_data}

    write_csv(output / "runs.csv", ["instance", "method", "seed", "edge_queries", "full_routes",
              "two_opt_checks", "length", "bound_gap_pct"], trials)
    write_csv(output / "history.csv", ["instance", "method", "seed", "edge_queries", "best_length"], trajectories)
    write_csv(output / "routes.csv", ["instance", "method", "seed", "length", "tour"], route_rows)
    write_csv(output / "summary.csv", ["instance", "method", "runs", "best", "mean", "median",
              "std_ddof0", "worst", "best_bound_gap_pct"], summary)
    write_csv(output / "paired.csv", ["instance", "ma_wins", "ties", "ga_wins", "median_ma_improvement_pct"], paired)
    write_csv(output / "bounds.csv", ["instance", "size", "data_seed", "one_tree_bound"], references)
    write_plots(output, results, variants)
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--instance")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variant", choices=LABELS)
    parser.add_argument("--generate-data", action="store_true")
    args = parser.parse_args()
    if args.generate_data:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        generate_data(args.config, cfg)
    else:
        run(args.config, args.output, args.instance, args.seed, args.variant)
