#Audit the synthetic objective, compressor, and synchronous SGD baseline

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np


def objective(x, diagonal):
    return float(0.5 * np.dot(diagonal, x**2))


def sgd_step(x, diagonal, noise, step_size):
    worker_gradients = diagonal * x + noise
    return x - step_size * worker_gradients.mean(axis=0)


def rand_k(x, indices):
    compressed = np.zeros_like(x)
    compressed[indices] = x[indices] * (x.size / len(indices))
    return compressed


def iteration_time(uploaded, downloaded, tau, kappa, gradient_time):
    return gradient_time + uploaded * tau + downloaded * kappa


def audit():
    x = np.array([2., -3.])
    diagonal = np.array([1., .01])
    noise = np.array([[.3, .1], [-.1, -.1]])
    np.testing.assert_allclose(objective(x, diagonal), 2.045)
    np.testing.assert_allclose(sgd_step(x, diagonal, noise, 1), [-.1, -2.97])
    print("PASS: two-worker update and quadratic loss agree with hand calculation.")

    vector = np.array([1., -2., 3., 4.])
    masks = [list(indices) for indices in combinations(range(4), 2)]
    np.testing.assert_array_equal(rand_k(vector, [0, 2]), [2., 0., 6., 0.])
    np.testing.assert_allclose(np.mean([rand_k(vector, m) for m in masks], axis=0), vector)
    np.testing.assert_allclose(rand_k(vector, list(range(4))), vector)
    print("PASS: Rand-K is unbiased across all six size-two masks. K=d is identity.")

    np.testing.assert_allclose(iteration_time(300, 300, 1/300, 1/300, 0), 2.)
    np.testing.assert_allclose(iteration_time(100, 100, 1/300, 1/300, 0), 2/3)
    print("PASS: full vectors cost 2 simulated seconds per round. Two 100-value messages cost 2/3.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(dimension=300, workers=50, small_eigenvalue=.01, sigma=.001,
                  step_size=1., h=0., tau=1/300, kappa=1/300, simulated_budget=450.,
                  seed=20261208, trials=3, initialization="all ones (dry-run choice)",
                  python=platform.python_version(), numpy=np.__version__)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config))
    audit()

    d = config["dimension"]
    diagonal = np.r_[np.ones(d // 2), np.full(d // 2, config["small_eigenvalue"])]
    seconds = iteration_time(d, d, config["tau"], config["kappa"], config["h"])
    rounds = int(config["simulated_budget"] / seconds)
    rng = np.random.default_rng(config["seed"])
    endpoints = []
    with (args.output / "baseline.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial", "round", "simulated_seconds", "objective_gap"))
        for trial in range(config["trials"]):
            x = np.ones(d)
            exact = x.copy()
            writer.writerow((trial, 0, 0, objective(x, diagonal)))
            for step in range(1, rounds + 1):
                exact = sgd_step(exact, diagonal, np.zeros((1, d)), config["step_size"])
                np.testing.assert_allclose(exact, (1 - diagonal)**step, atol=1e-14, rtol=1e-13)
                noise = rng.normal(0, config["sigma"], (config["workers"], d))
                x = sgd_step(x, diagonal, noise, config["step_size"])
                writer.writerow((trial, step, step * seconds, objective(x, diagonal)))
            endpoints.append(objective(x, diagonal))
            print(f"Trial {trial}: loss gap {endpoints[-1]:.8f} at {rounds * seconds:g} simulated seconds.")
    print(f"PASS: noiseless trajectory matched its closed form for all {rounds} rounds.")
    print(f"Dry-run mean loss gap: {np.mean(endpoints):.8f}.")


if __name__ == "__main__":
    main()
