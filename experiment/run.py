"""Reproduce the controlled-regression trajectories used in the paper."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from algorithms.base import derive_learner_seed
from algorithms.ewc import DiagonalEWC, FullGGNEWC
from algorithms.finetune import CurrentTaskFineTune
from algorithms.incremental_ridge import IncrementalRidge
from algorithms.projection import GPMProjection
from algorithms.replay_stratified import ProbabilisticStratifiedReplay, TaskStratifiedReplay
from environment import ALPHAS, AMBIENT_DIM, stream


SETTINGS = json.loads(Path(__file__).with_name("configurations.json").read_text())
HORIZON = SETTINGS["horizon"]
EVAL_SEEDS = SETTINGS["seeds"]
CONFIGURATIONS = SETTINGS["configurations"]
LEARNERS = {
    "FineTune": CurrentTaskFineTune,
    "GPM": GPMProjection,
    "TaskStratifiedReplay": TaskStratifiedReplay,
    "ProbabilisticStratifiedReplay": ProbabilisticStratifiedReplay,
    "DiagonalEWC": DiagonalEWC,
    "FullGGNEWC": FullGGNEWC,
    "IncrementalRidge": IncrementalRidge,
}
FIELDS = ("alpha", "seed", "task", "family", "configuration_id", "average_compute", "excess")


def batch_least_squares_cost(task_size, dim, task, rank):
    """Scalar operations for archiving and solving from the entire prefix."""
    prefix_size = task * task_size
    factorization = rank * (rank + 1) * (rank + 2) // 6
    triangular_solves = rank * (rank + 1)
    return (task_size * (dim + 1)
            + prefix_size * (dim + rank)
            + prefix_size * (rank * (rank + 1) // 2 + rank)
            + factorization + triangular_solves + dim + 2 * rank)


def prefix_references(tasks):
    """Compute the unregularized least-squares reference at every prefix."""
    gram = np.zeros((AMBIENT_DIM, AMBIENT_DIM))
    rhs = np.zeros(AMBIENT_DIM)
    active = np.zeros(AMBIENT_DIM, dtype=bool)
    sample_count = 0
    references = []
    for t, (inputs, targets) in enumerate(tasks, start=1):
        sample_count += len(targets)
        gram += inputs.T @ inputs
        rhs += inputs.T @ targets
        active |= np.any(inputs, axis=0)
        columns = np.flatnonzero(active)
        active_gram = gram[np.ix_(columns, columns)]
        optimum = np.linalg.solve(active_gram, rhs[columns])
        cost = batch_least_squares_cost(len(targets), AMBIENT_DIM, t, len(columns))
        references.append((columns, active_gram, optimum, sample_count, cost))
    return references


def evaluate(tasks, references, configuration, seed):
    algorithm = configuration["algorithm"]
    is_bls = algorithm == "BLS"
    learner = None
    if not is_bls:
        parameters = configuration["parameters"].copy()
        if "seed_tag" in configuration:
            parameters["internal_seed"] = derive_learner_seed(
                seed, configuration["seed_tag"], *configuration["seed_knobs"]
            )
        learner = LEARNERS[algorithm](**parameters)

    cumulative_compute = 0
    for t, ((inputs, targets), reference) in enumerate(zip(tasks, references), start=1):
        columns, gram, optimum, sample_count, bls_cost = reference
        if is_bls:
            cumulative_compute += bls_cost
            excess = 0.0
        else:
            learner.update(inputs, targets)
            _, cumulative_compute = learner.cost_state()
            difference = learner.theta[columns] - optimum
            excess = float(difference @ gram @ difference) / sample_count
        yield t, cumulative_compute / t, excess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/evaluation.csv"))
    parser.add_argument("--configuration", action="append", choices=CONFIGURATIONS)
    parser.add_argument("--alpha", type=float, action="append", choices=ALPHAS)
    parser.add_argument("--seed", type=int, action="append", choices=EVAL_SEEDS)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    args = parser.parse_args()
    if not 1 <= args.horizon <= HORIZON:
        parser.error(f"--horizon must be between 1 and {HORIZON}")

    configurations = args.configuration or CONFIGURATIONS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        for alpha in args.alpha or SETTINGS["alphas"]:
            for seed in args.seed or EVAL_SEEDS:
                tasks = [task for task, _ in stream(seed, alpha, SETTINGS["regime"], args.horizon)]
                references = prefix_references(tasks)
                for name in configurations:
                    config = CONFIGURATIONS[name]
                    print(f"alpha={alpha:g} seed={seed} {name}", flush=True)
                    for t, compute, excess in evaluate(tasks, references, config, seed):
                        writer.writerow((alpha, seed, t, config["family"], name, compute, excess))
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
