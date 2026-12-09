"""ЛР № 1. Минимизация функции сферы."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Config:
    dimension: int = 6
    low: float = -100.0
    high: float = 100.0
    population: int = 80
    generations: int = 300
    tournament: int = 3
    crossover: float = 0.90
    mutation: float = 1 / 6
    sigma: float = 5.0
    sigma_min: float = 1e-6
    sigma_max: float = 20.0
    success_target: float = 0.20
    adaptation_rate: float = 0.80

    @property
    def budget(self):
        return self.population + (self.population - 1) * self.generations


def sphere(points):
    return np.sum(points ** 2, axis=-1)


def select(values, rng, count, tournament):
    candidates = rng.integers(len(values), size=(count, tournament))
    winner_column = values[candidates].argmin(axis=1)
    return candidates[np.arange(count), winner_column]


def genetic_search(cfg, seed, adaptive):
    rng = np.random.default_rng(seed)
    population = rng.uniform(cfg.low, cfg.high, (cfg.population, cfg.dimension))
    values = sphere(population)
    history = np.empty(cfg.generations + 1)
    history[0] = values.min()
    sigma = cfg.sigma
    count = cfg.population - 1

    for generation in range(1, cfg.generations + 1):
        elite = values.argmin()
        first = select(values, rng, count, cfg.tournament)
        second = select(values, rng, count, cfg.tournament)
        crossover = rng.random((count, 1)) < cfg.crossover
        from_second = rng.random((count, cfg.dimension)) < 0.5
        children = np.where(crossover & from_second, population[second], population[first])
        mutate = rng.random(children.shape) < cfg.mutation
        children += mutate * rng.normal(0, sigma, children.shape)
        np.clip(children, cfg.low, cfg.high, out=children)
        scores = sphere(children)

        if adaptive:
            parent_reference = np.where(crossover[:, 0], np.minimum(values[first], values[second]),
                                        values[first])
            success_rate = np.mean(scores < parent_reference)
            sigma *= np.exp(cfg.adaptation_rate * (success_rate - cfg.success_target))
            sigma = float(np.clip(sigma, cfg.sigma_min, cfg.sigma_max))

        population = np.vstack((population[elite], children))
        values = np.concatenate((values[elite:elite + 1], scores))
        history[generation] = values.min()

    best = population[values.argmin()]
    return best, history, sigma


def random_search(cfg, seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(cfg.low, cfg.high, (cfg.budget, cfg.dimension))
    values = sphere(points)
    checkpoints = cfg.population + (cfg.population - 1) * np.arange(cfg.generations + 1)
    history = np.minimum.accumulate(values)[checkpoints - 1]
    return points[values.argmin()], history, None


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def save_plot(path, trajectories):
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    labels = {"ga_fixed": "ГА, постоянный масштаб", "ga_adaptive": "ГА, адаптивный масштаб",
              "random": "Случайная выборка"}
    for (method, histories), color in zip(trajectories.items(), ["#294e83", "#198471", "#b2642a"]):
        x = np.arange(histories.shape[1])
        ax.plot(x, histories.mean(axis=0), label=labels[method], color=color, linewidth=2)
        ax.fill_between(x, histories.min(axis=0), histories.max(axis=0), color=color, alpha=0.14)
    ax.set(xlabel="Поколение / контрольная точка бюджета", ylabel="Лучшее найденное значение f(x)",
           yscale="log", xlim=(0, trajectories["random"].shape[1] - 1))
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="lower left")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(config_path, output, override_seed):
    data = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = Config(**data["parameters"])
    seeds = [override_seed] if override_seed is not None else data["seeds"]
    output.mkdir(parents=True, exist_ok=True)

    methods = {
        "ga_fixed": lambda seed: genetic_search(cfg, seed, adaptive=False),
        "ga_adaptive": lambda seed: genetic_search(cfg, seed, adaptive=True),
        "random": lambda seed: random_search(cfg, seed),
    }
    run_rows, history_rows, summary_rows = [], [], []
    trajectories = {}
    for name, search in methods.items():
        histories = []
        for seed in seeds:
            best, history, final_sigma = search(seed)
            histories.append(history)
            run_rows.append([name, seed, cfg.budget, history[-1], final_sigma, *best])
            for generation, value in enumerate(history):
                evaluated = cfg.population + generation * (cfg.population - 1)
                history_rows.append([name, seed, generation, evaluated, value])
        trajectories[name] = np.vstack(histories)
        finals = trajectories[name][:, -1]
        summary_rows.append([name, len(seeds), finals.min(), finals.mean(), np.median(finals),
                             finals.std(ddof=0), finals.max()])

    coordinates = [f"x{i}" for i in range(1, cfg.dimension + 1)]
    save_csv(output / "runs.csv", ["method", "seed", "evaluations", "best_f", "final_sigma", *coordinates], run_rows)
    save_csv(output / "history.csv", ["method", "seed", "generation", "evaluations", "best_f"], history_rows)
    save_csv(output / "summary.csv", ["method", "runs", "min", "mean", "median", "std_ddof0", "max"], summary_rows)
    save_plot(output / "convergence.png", trajectories)
    print((output / "summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, help="Выполнить по одному запуску с указанным seed")
    args = parser.parse_args()
    run(args.config, args.output, args.seed)
