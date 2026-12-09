"""ЛР № 2. Генетический алгоритм для рюкзака с ограничениями массы и объёма."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def generate_items(seed, count):
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.integers(3, 25, count), rng.integers(4, 30, count),
                            rng.integers(15, 101, count)))


def exact_knapsack(items, limits):
    """ДП: ячейка (w, v) хранит максимум при лимитах w и v."""
    w_limit, v_limit = limits
    values = np.zeros((w_limit + 1, v_limit + 1), dtype=np.int64)
    take = []
    for weight, volume, value in items:
        improvements = np.zeros(values.shape, dtype=bool)
        if weight <= w_limit and volume <= v_limit:
            candidate = values[:-weight, :-volume] + value
            target = values[weight:, volume:]
            better = candidate > target
            improvements[weight:, volume:] = better
            target[better] = candidate[better]
        take.append(improvements)
    selection = np.zeros(len(items), dtype=bool)
    w, v = limits
    for i in range(len(items) - 1, -1, -1):
        if take[i][w, v]:
            selection[i] = True
            w -= items[i, 0]
            v -= items[i, 1]
    return selection


def repair(chromosomes, costs, limits, removal_order):
    used = chromosomes @ costs
    for i in removal_order:
        violates = np.any(used > limits, axis=1)
        if not violates.any():
            break
        drop = violates & chromosomes[:, i]
        chromosomes[drop, i] = False
        used[drop] -= costs[i]


def evaluate(chromosomes, items, limits):
    totals = chromosomes @ items
    excess = np.maximum(totals[:, :2] - limits, 0)
    return totals, excess


def tournament(fitness, count, rng, size):
    candidates = rng.integers(len(fitness), size=(count, size))
    winner = fitness[candidates].argmax(axis=1)
    return candidates[np.arange(count), winner]


def genetic_search(items, limits, cfg, seed, constraint, crossover):
    rng = np.random.default_rng(seed)
    size, n = cfg["population"], len(items)
    costs = items[:, :2]
    density = items[:, 2] / (costs / limits).sum(axis=1)
    removal_order = np.argsort(density, kind="stable")
    generation_size = size - 1
    chromosomes = rng.random((size, n)) < cfg["initial_pick"]
    chromosomes[0] = False
    best = chromosomes[0].copy()
    best_value = 0
    history = []
    feasible_history = []

    if constraint == "repair":
        repair(chromosomes, costs, limits, removal_order)
    totals, excess = evaluate(chromosomes, items, limits)

    for generation in range(cfg["generations"] + 1):
        feasible = ~np.any(excess, axis=1)
        feasible_values = np.where(feasible, totals[:, 2], -1)
        candidate = feasible_values.argmax()
        if feasible_values[candidate] > best_value:
            best_value = int(feasible_values[candidate])
            best = chromosomes[candidate].copy()
        history.append(best_value)
        feasible_history.append(float(feasible.mean()))
        if generation == cfg["generations"]:
            break

        fitness = totals[:, 2] - cfg["penalty_per_unit"] * excess.sum(axis=1)
        elite = fitness.argmax()
        first = chromosomes[tournament(fitness, generation_size, rng, cfg["tournament"])]
        second = chromosomes[tournament(fitness, generation_size, rng, cfg["tournament"])]
        crosses = rng.random((generation_size, 1)) < cfg["crossover_probability"]
        bit_draws = rng.random((generation_size, n))
        cuts = rng.integers(1, n, size=(generation_size, 1))
        from_second = bit_draws < 0.5 if crossover == "uniform" else np.arange(n) >= cuts
        children = np.where(crosses & from_second, second, first)
        children ^= rng.random(children.shape) < cfg["mutation_probability"]
        if constraint == "repair":
            repair(children, costs, limits, removal_order)
        new_totals, new_excess = evaluate(children, items, limits)
        chromosomes = np.vstack((chromosomes[elite], children))
        totals = np.vstack((totals[elite], new_totals))
        excess = np.vstack((excess[elite], new_excess))

    return best, np.array(history), np.array(feasible_history)


def random_feasible_search(items, limits, cfg, seed):
    rng = np.random.default_rng(seed)
    n = len(items)
    evaluations = checkpoints(cfg)
    budget = evaluations[-1]
    orders = np.argsort(rng.random((budget, n)), axis=1)
    chromosomes = np.zeros((budget, n), dtype=bool)
    used = np.zeros((budget, 2), dtype=np.int64)
    for column in orders.T:
        addition = items[column, :2]
        fits = np.all(used + addition <= limits, axis=1)
        chromosomes[np.flatnonzero(fits), column[fits]] = True
        used[fits] += addition[fits]
    totals, _ = evaluate(chromosomes, items, limits)
    values = totals[:, 2]
    history = np.maximum.accumulate(values)[evaluations - 1]
    return chromosomes[values.argmax()], history, np.ones(len(history))


def checkpoints(cfg):
    return cfg["population"] + (cfg["population"] - 1) * np.arange(cfg["generations"] + 1)


def draw_chart(path, x, curves, optimum):
    labels = ["Штраф, одноточечный", "Штраф, равномерный", "Ремонт, одноточечный",
              "Ремонт, равномерный", "Случайная упаковка"]
    colors = ["#2b5790", "#7755a1", "#18755d", "#bf5a18", "#5c6267"]
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    for histories, label, color in zip(curves, labels, colors):
        ax.plot(x, histories.mean(axis=0), label=label, color=color, linewidth=1.8)
    ax.axhline(optimum, color="#212121", linestyle=":", label="Точный максимум")
    ax.set(xlabel="Число оценённых решений", ylabel="Средняя лучшая ценность",
           xlim=(x[0], x[-1]))
    ax.set_xlim(left=0)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def run(config_path, output, seed_override):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    seeds = cfg["seeds"] if seed_override is None else [seed_override]
    source = config_path.with_name("items.csv")
    items = np.loadtxt(source, delimiter=",", skiprows=1, usecols=(1, 2, 3), dtype=np.int64)
    limits = np.array([cfg["mass_limit"], cfg["volume_limit"]])
    exact = exact_knapsack(items, limits)
    optimum = int(exact @ items[:, 2])
    x = checkpoints(cfg)
    methods = [(constraint, crossover) for constraint in ("penalty", "repair")
               for crossover in ("one_point", "uniform")] + [("random", "none")]
    all_curves, run_rows, summary, histories_csv = [], [], [], []
    best_value, best_selection, best_method, best_seed = -1, None, None, None
    for constraint, crossover in methods:
        method = f"{constraint}_{crossover}" if constraint != "random" else "random"
        curves, fractions = [], []
        for seed in seeds:
            if constraint == "random":
                selected, history, feasible = random_feasible_search(items, limits, cfg, seed)
            else:
                selected, history, feasible = genetic_search(items, limits, cfg, seed, constraint, crossover)
            weight, volume, value = selected @ items
            if weight > limits[0] or volume > limits[1] or value != history[-1] or value > optimum:
                raise RuntimeError("Некорректный итог поиска")
            if value > best_value:
                best_value, best_selection, best_method, best_seed = value, selected, method, seed
            picked = " ".join(str(i + 1) for i in np.flatnonzero(selected))
            run_rows.append([method, seed, x[-1], value, weight, volume, optimum - value, feasible[-1], picked])
            histories_csv.extend((method, seed, g, e, f, fraction)
                                 for g, (e, f, fraction) in enumerate(zip(x, history, feasible)))
            curves.append(history)
            fractions.append(feasible[-1])
        array = np.vstack(curves)
        final = array[:, -1]
        all_curves.append(array)
        summary.append([method, len(seeds), final.max(), final.mean(), np.median(final), final.std(),
                        final.min(), (final == optimum).sum(), np.mean(fractions)])
    write_csv(output / "runs.csv", ["method", "seed", "evaluations", "value", "mass", "volume",
              "gap", "final_feasible_fraction", "ids"], run_rows)
    write_csv(output / "history.csv", ["method", "seed", "generation", "evaluations",
              "best_feasible_value", "feasible_fraction"], histories_csv)
    write_csv(output / "summary.csv", ["method", "runs", "best", "mean", "median", "std_ddof0", "worst",
              "optimum_hits", "mean_final_feasible_fraction"], summary)
    write_csv(output / "best_solution.csv", ["id", "mass_kg", "volume_l", "value"],
              ((i + 1, *items[i]) for i in np.flatnonzero(best_selection)))
    result = {"exact_value": optimum, "exact_ids": (np.flatnonzero(exact) + 1).tolist(),
              "best_method": best_method, "best_seed": best_seed,
              "best_totals": (best_selection @ items).tolist()}
    (output / "solution.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    draw_chart(output / "convergence.png", x, all_curves, optimum)
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--generate-data", action="store_true",
                        help="Воспроизвести входной items.csv рядом с конфигурацией")
    args = parser.parse_args()
    if args.generate_data:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        items = generate_items(cfg["data_seed"], cfg["item_count"])
        write_csv(args.config.with_name("items.csv"), ["id", "mass_kg", "volume_l", "value"],
                  ((i + 1, *item) for i, item in enumerate(items)))
    else:
        run(args.config, args.output, args.seed)
