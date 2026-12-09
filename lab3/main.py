"""ЛР № 3, вариант 1, трек A. Многокритериальный портфель проектов."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NAMES = (
    "Электронный документооборот", "Резервное копирование", "Модернизация сети",
    "Портал заявок", "Автоматизация закупок", "Мониторинг инфраструктуры",
    "Обновление рабочих станций", "Аналитическая панель", "Поиск по базе знаний",
    "Новый складской модуль", "Оптимизация отчётности", "Интеграция каталогов",
    "Управление лицензиями", "Онлайн-обучение", "Обновление мобильного сервиса",
    "Автоматизация проверки данных",
)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def generate_data(path, seed):
    rng = np.random.default_rng(seed)
    cost = rng.integers(9, 41, len(NAMES))
    risk = rng.integers(1, 11, len(NAMES))
    effect = cost + rng.integers(8, 44, len(NAMES)) + 2 * risk
    write_csv(path, ["id", "project", "effect", "cost", "risk"],
              ((i, name, e, c, r) for i, (name, e, c, r) in enumerate(
                  zip(NAMES, effect, cost, risk), 1)))


def evaluate(population, scores):
    return population @ scores


def repair(population, rng, lower, upper):
    for portfolio in population:
        count = int(portfolio.sum())
        if count > upper:
            portfolio[rng.choice(np.flatnonzero(portfolio), count - upper, replace=False)] = False
        elif count < lower:
            portfolio[rng.choice(np.flatnonzero(~portfolio), lower - count, replace=False)] = True


def initial_population(size, count, rng, cfg):
    population = np.zeros((size, count), dtype=bool)
    for portfolio in population:
        length = rng.integers(cfg["min_projects"], cfg["max_projects"] + 1)
        portfolio[rng.choice(count, length, replace=False)] = True
    return population


def reproduce(population, parents, rng, cfg):
    first = population[parents[:, 0]]
    second = population[parents[:, 1]]
    crosses = rng.random((len(first), 1)) < cfg["crossover_probability"]
    children = np.where(crosses & (rng.random(first.shape) < 0.5), second, first)
    children ^= rng.random(children.shape) < cfg["mutation_probability"]
    repair(children, rng, cfg["min_projects"], cfg["max_projects"])
    return children


def ranks_and_crowding(objectives):
    """Недоминируемая сортировка и расстояние до скопления по фронтам."""
    left, right = objectives[:, None, :], objectives[None, :, :]
    dominates = np.all(left <= right, axis=2) & np.any(left < right, axis=2)
    remaining = dominates.sum(axis=0)
    front = np.flatnonzero(remaining == 0)
    ranks = np.empty(len(objectives), dtype=int)
    crowding = np.zeros(len(objectives))
    level = 0
    while front.size:
        ranks[front] = level
        if front.size <= 2:
            crowding[front] = np.inf
        else:
            for axis in range(objectives.shape[1]):
                ordered = front[np.argsort(objectives[front, axis], kind="stable")]
                values = objectives[ordered, axis]
                span = values[-1] - values[0]
                if span:
                    crowding[ordered[[0, -1]]] = np.inf
                    crowding[ordered[1:-1]] += (values[2:] - values[:-2]) / span
        remaining[front] = -1
        remaining -= dominates[front].sum(axis=0)
        front = np.flatnonzero(remaining == 0)
        level += 1
    return ranks, crowding


def archive(population, objectives):
    """Уникальные недоминируемые тройки и по одному портфелю на тройку."""
    points, original = np.unique(objectives, axis=0, return_index=True)
    order = np.lexsort((points[:, 0], points[:, 2], points[:, 1]))
    sorted_points = points[order]
    keep = []
    frontier = np.empty((0, 2), dtype=int)
    # Стоимость при проходе не убывает. Достаточно сравнивать риск и −эффект.
    for index, (negative_effect, _, risk) in zip(order, sorted_points):
        if np.any((frontier[:, 0] <= risk) & (frontier[:, 1] <= negative_effect)):
            continue
        keep.append(index)
        remaining = (frontier[:, 0] < risk) | (frontier[:, 1] < negative_effect)
        frontier = np.vstack((frontier[remaining], [risk, negative_effect]))
    indices = np.array(keep, dtype=int)
    return population[original[indices]], points[indices]


def nsga_search(scores, cfg, seed):
    rng = np.random.default_rng(seed)
    size = cfg["nsga_population"]
    population = initial_population(size, len(scores), rng, cfg)
    objectives = evaluate(population, scores)
    seen_population, seen_objectives = [population], [objectives]
    ranks, crowding = ranks_and_crowding(objectives)
    for _ in range(cfg["nsga_generations"]):
        candidates = rng.integers(size, size=(size, 2, 2))
        first, second = candidates[:, :, 0], candidates[:, :, 1]
        first_wins = (ranks[first] < ranks[second]) | (
            (ranks[first] == ranks[second]) & (crowding[first] >= crowding[second])
        )
        children = reproduce(population, np.where(first_wins, first, second), rng, cfg)
        values = evaluate(children, scores)
        seen_population.append(children)
        seen_objectives.append(values)
        pool = np.vstack((population, children))
        pool_values = np.vstack((objectives, values))
        pool_ranks, pool_crowding = ranks_and_crowding(pool_values)
        selected = np.lexsort((-pool_crowding, pool_ranks))[:size]
        population, objectives = pool[selected], pool_values[selected]
        ranks, crowding = pool_ranks[selected], pool_crowding[selected]
    return archive(np.vstack(seen_population), np.vstack(seen_objectives))


def weighted_search(scores, cfg, seed, offset, scale):
    size = cfg["weighted_population"]
    winners, winner_values, seen_population, seen_objectives = [], [], [], []
    generators = np.random.SeedSequence(seed).spawn(len(cfg["weights"]))
    for weight, generator in zip(cfg["weights"], generators):
        rng = np.random.default_rng(generator)
        population = initial_population(size, len(scores), rng, cfg)
        objectives = evaluate(population, scores)
        seen_population.append(population)
        seen_objectives.append(objectives)
        for _ in range(cfg["weighted_generations"]):
            scalar = ((objectives - offset) / scale) @ weight
            candidates = rng.integers(size, size=(size, 2, 2))
            winner = scalar[candidates].argmin(axis=-1)
            parents = np.take_along_axis(candidates, winner[:, :, None], axis=2)[:, :, 0]
            children = reproduce(population, parents, rng, cfg)
            values = evaluate(children, scores)
            seen_population.append(children)
            seen_objectives.append(values)
            pool = np.vstack((population, children))
            pool_values = np.vstack((objectives, values))
            fitness = ((pool_values - offset) / scale) @ weight
            selected = np.lexsort((*pool_values.T[::-1], fitness))[:size]
            population, objectives = pool[selected], pool_values[selected]
        winners.append(population[0])
        winner_values.append(objectives[0])
    return (archive(np.array(winners), np.array(winner_values)),
            archive(np.vstack(seen_population), np.vstack(seen_objectives)))


def exact_front(scores, cfg):
    masks = []
    for count in range(cfg["min_projects"], cfg["max_projects"] + 1):
        for indices in combinations(range(len(scores)), count):
            row = np.zeros(len(scores), dtype=bool)
            row[list(indices)] = True
            masks.append(row)
    population = np.array(masks)
    return len(population), archive(population, evaluate(population, scores))


def metrics(points, reference, reference_set, scale):
    hits = sum(tuple(point) in reference_set for point in points)
    delta = (reference[:, None, :] - points[None, :, :]) / scale
    igd = np.linalg.norm(delta, axis=2).min(axis=1).mean()
    return len(points), hits, hits / len(reference), float(igd)


def representatives(population, points, scale):
    normalized = (points - points.min(axis=0)) / scale
    choices = {
        "low_cost": np.lexsort((points[:, 2], points[:, 0], points[:, 1]))[0],
        "low_risk": np.lexsort((points[:, 1], points[:, 0], points[:, 2]))[0],
        "high_effect": np.lexsort((points[:, 2], points[:, 1], points[:, 0]))[0],
    }
    distance = np.linalg.norm(normalized, axis=1)
    middle = next(i for i in np.argsort(distance) if i not in choices.values())
    choices["balanced"] = middle
    return [(label, population[index], points[index]) for label, index in choices.items()]


def ids(portfolio):
    return " ".join(str(i + 1) for i in np.flatnonzero(portfolio))


def save_front(path, population, points):
    write_csv(path, ["effect", "cost", "risk", "project_ids"],
              ((-e, c, r, ids(m)) for m, (e, c, r) in zip(population, points)))


def draw_fronts(path, fronts, examples, seed):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    names = ["Эффект ↑", "Стоимость ↓", "Риск ↓"]
    plots = [(1, 0), (2, 0), (1, 2)]
    exact, nsga, weighted = [p * np.array([-1, 1, 1]) for p in fronts]
    for ax, (x, y) in zip(axes, plots):
        ax.scatter(exact[:, x], exact[:, y], facecolors="none", edgecolors="#999999",
                   label="Точный фронт", s=28, linewidths=0.9)
        ax.scatter(nsga[:, x], nsga[:, y], color="#21648a", label="NSGA-II", s=13)
        ax.scatter(weighted[:, x], weighted[:, y], color="#bf591a", marker="x", s=31,
                   linewidths=1.2, label="Взвешенная сумма")
        for label, _, point in examples:
            view = point * np.array([-1, 1, 1])
            if label == "balanced":
                ax.scatter(view[x], view[y], color="#168364", marker="D", s=33, label="Компромисс")
        ax.set(xlabel=names[x], ylabel=names[y])
        ax.grid(alpha=0.2)
    axes[1].legend(loc="best", fontsize=7)
    fig.suptitle(f"Три проекции фронта Парето · seed {seed}")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(config_path, output, seed_override):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    source = config_path.with_name("projects.csv")
    with source.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    scores = np.array([[-int(r["effect"]), int(r["cost"]), int(r["risk"])] for r in rows])
    positive = np.abs(scores)
    lower, upper = cfg["min_projects"], cfg["max_projects"]
    sorted_scores = np.sort(positive, axis=0)
    minima, maxima = sorted_scores[:lower].sum(axis=0), sorted_scores[-upper:].sum(axis=0)
    scale = maxima - minima
    scalar_offset = np.array([-maxima[0], minima[1], minima[2]])
    budget = cfg["nsga_population"] * (cfg["nsga_generations"] + 1)
    weighted_budget = len(cfg["weights"]) * cfg["weighted_population"] * (cfg["weighted_generations"] + 1)
    if budget != weighted_budget:
        raise ValueError("Для сравнения нужны равные бюджеты")
    count, (exact_population, reference) = exact_front(scores, cfg)
    reference_set = set(map(tuple, reference))
    output.mkdir(parents=True, exist_ok=True)
    save_front(output / "exact_front.csv", exact_population, reference)
    seeds = cfg["seeds"] if seed_override is None else [seed_override]
    trials, all_fronts = [], {}
    methods = ["nsga2", "weighted_winners", "weighted_archive"]
    for seed in seeds:
        nsga = nsga_search(scores, cfg, seed)
        weighted, weighted_archive = weighted_search(scores, cfg, seed, scalar_offset, scale)
        all_fronts[seed] = [nsga, weighted, weighted_archive]
        for method, (_, points) in zip(methods, all_fronts[seed]):
            trials.append((method, seed, budget, *metrics(points, reference, reference_set, scale)))
    write_csv(output / "runs.csv", ["method", "seed", "evaluations", "front_points", "exact_hits",
              "exact_recall", "igd"], trials)
    summary = []
    for method in methods:
        subset = np.array([r[3:] for r in trials if r[0] == method])
        igd = subset[:, -1]
        summary.append((method, len(igd), *subset[:, :3].mean(axis=0), igd.min(), igd.mean(),
                        np.median(igd), igd.std(), igd.max()))
    write_csv(output / "summary.csv", ["method", "runs", "mean_front_points", "mean_exact_hits",
              "mean_exact_recall", "best_igd", "mean_igd", "median_igd", "std_igd", "worst_igd"], summary)
    typical_seed = sorted((r[-1], r[1]) for r in trials if r[0] == "nsga2")[(len(seeds) - 1) // 2][1]
    for method, (population, points) in zip(methods, all_fronts[typical_seed]):
        save_front(output / f"{method}_front.csv", population, points)
    # Сохраняем точки всех 20 запусков, чтобы метрики можно было пересчитать.
    write_csv(output / "all_fronts.csv", ["method", "seed", "effect", "cost", "risk", "project_ids"],
              ((method, seed, -point[0], point[1], point[2], ids(mask))
               for seed in seeds for method, (population, points) in zip(methods, all_fronts[seed])
               for mask, point in zip(population, points)))
    examples = representatives(*all_fronts[typical_seed][0], scale)
    write_csv(output / "portfolios.csv", ["label", "effect", "cost", "risk", "project_ids"],
              ((label, -e, c, r, ids(mask)) for label, mask, (e, c, r) in examples))
    draw_fronts(output / "fronts.png", [reference, *[f[1] for f in all_fronts[typical_seed][:2]]],
                examples, typical_seed)
    metadata = {"feasible_portfolios": count, "exact_front_points": len(reference),
                "typical_seed": typical_seed, "normalization_scale": scale.tolist(),
                "budget": budget}
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--generate-data", action="store_true")
    args = parser.parse_args()
    if args.generate_data:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        generate_data(args.config.with_name("projects.csv"), cfg["data_seed"])
    else:
        run(args.config, args.output, args.seed)
