#Independently check the raw run clocks and the baseline's expected loss

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics


def audit(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    traces = defaultdict(list)
    with (path / "trajectories.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            n, seed = int(row["workers"]), int(row["seed"])
            traces[n, row["method"], seed].append((
                int(row["round"]), int(row["time_ticks"]), float(row["objective_gap"]),
                int(row["upload_values"]), int(row["download_values"])))

    d = config["dimension"]
    expected = {(n, method, config["seed"] + i) for n in config["workers"]
                for method in ("Synchronous SGD", "Inkheart SGD", "M4")
                for i in range(config["trials"])}
    if traces.keys() != expected:
        raise ValueError(f"Missing or unexpected trial keys in {path}")
    baseline = defaultdict(list)
    steps = 0
    for (n, method, _), trace in traces.items():
        assert trace[0][0:2] == (0, 0)
        tick = d if method == "M4" and not config["free_m4_initial_upload"] else 0
        for expected_step, (step, logged, gap, up, down) in enumerate(trace[1:], 1):
            if method == "Synchronous SGD":
                assert up == down == d
            elif method == "Inkheart SGD":
                k = config["inkheart"][str(n)][1]
                assert up == k and down in (k, d)
            else:
                k = config["m4"][str(n)][1]
                assert up in (k, d) and down in (k, d)
            tick += up + down
            assert expected_step == step and logged == tick <= config["budgets"][str(n)] * d
            assert gap >= 0
            steps += 1
        if method == "Synchronous SGD":
            baseline[n].append(trace[-1][2])
            assert trace[-1][0] == config["budgets"][str(n)] // 2
    for n, gaps in sorted(baseline.items()):
        steps_per_trial = config["budgets"][str(n)] // 2
        low_start = config.get("low_start")
        expected_gap = 0.
        for lam, start in ((1., config["start"]),
                           (.01, config["start"] if low_start is None else low_start)):
            q = (1 - config["baseline_step"] * lam) ** 2
            variance = config["baseline_step"] ** 2 * config["component_noise_sd"] ** 2 / n
            expected_gap += d / 4 * lam * (
                q**steps_per_trial * start**2 + variance * (1 - q**steps_per_trial) / (1 - q))
        observed = statistics.mean(gaps)
        assert abs(observed - expected_gap) / expected_gap < .02
        print(f"{path.name}, n={n}: baseline observed {observed:.9g}, expected {expected_gap:.9g}")
    print(f"PASS: independently checked {steps:,} recorded update costs in {path.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        audit(run)
