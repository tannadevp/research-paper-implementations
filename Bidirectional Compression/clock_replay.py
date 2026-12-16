#Relabel saved updates with alternate clocks, without re-running the optimizer

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def ticks_per_round(method, workers, config, clock):
    d = config["dimension"]
    if method == "Synchronous SGD":
        return 2 * d
    if method == "Inkheart SGD":
        k = config["inkheart"][str(workers)][1]
        p = config["ink_probability"]
        p = k / d if p is None else p
        compressed, full = 2 * k, p * d
        return compressed + full - (p * k if clock == "expected" else 0)
    k = config["m4"][str(workers)][1]
    p = k / d
    return 2 * (k + p * d - (p * k if clock == "expected" else 0))


def replay(source, output):
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    divisor = config["dimension"]
    traces = defaultdict(list)
    with (source / "trajectories.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["workers"]), row["method"], int(row["seed"]))
            traces[key].append((int(row["round"]), int(row["time_ticks"]),
                                float(row["objective_gap"])))
    grouped = defaultdict(list)
    clocks = ("realized", "expected", "charged-refresh")
    for (n, method, _), trace in traces.items():
        rounds, ticks, gaps = np.array(trace).T
        startup = divisor if method == "M4" and not config["free_m4_initial_upload"] else 0
        for clock in clocks:
            times = (ticks.copy() if clock == "realized" else
                     startup + rounds * ticks_per_round(method, n, config, clock))
            times[0] = 0.
            grouped[n, method, clock].append((times, gaps))

    #Every mean uses the same time grid, within the recorded support of every seed and clock.
    budgets = {n: min(int(min(times[-1] for (workers, _, _), trials in grouped.items()
                              if workers == n for times, _ in trials) // divisor),
                      config["budgets"][str(n)]) for n in config["workers"]}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "crossings.csv").open("w", newline="", encoding="utf-8") as summary:
        report = csv.writer(summary)
        report.writerow(("workers", "method", "clock", "common_budget",
                         "first_mean_crossing", "endpoint_gap"))
        for clock in clocks:
            run = output / clock
            run.mkdir(exist_ok=True)
            with (run / "mean_curves.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("workers", "method", "simulated_seconds", "mean", "se"))
                for (n, method, mode), trials in grouped.items():
                    if mode != clock:
                        continue
                    seconds = np.arange(budgets[n] + 1)
                    aligned = np.array([gap[np.searchsorted(ticks, seconds * divisor + 1e-8,
                                                            side="right") - 1]
                                        for ticks, gap in trials])
                    mean = aligned.mean(axis=0)
                    se = (aligned.std(axis=0, ddof=1) / np.sqrt(len(trials))
                          if len(trials) > 1 else np.zeros_like(mean))
                    writer.writerows(zip([n] * len(seconds), [method] * len(seconds),
                                         seconds, mean, se))
                    events = np.unique(np.concatenate([ticks for ticks, _ in trials]))
                    events = events[events <= budgets[n] * divisor]
                    event_mean = np.mean([gap[np.searchsorted(ticks, events + 1e-8,
                                                              side="right") - 1]
                                          for ticks, gap in trials], axis=0)
                    hit = np.flatnonzero(event_mean <= 1e-4)
                    crossing = round(float(events[hit[0]] / divisor), 3) if hit.size else None
                    report.writerow((n, method, clock, budgets[n], crossing, mean[-1]))
                    print(f"{n:3} {method:15} {clock:15} crossing={crossing} "
                          f"endpoint={mean[-1]:.6g} at {budgets[n]} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.source, args.output)
