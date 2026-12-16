import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    files = {}
    runs = {}
    for folder in sorted((ROOT / "runs").iterdir()):
        if folder.is_dir():
            runs[folder.name] = [p.relative_to(ROOT).as_posix()
                                 for p in sorted(folder.rglob("*")) if p.is_file()]
    paths = [p for group in runs.values() for p in group]
    paths += ["figure5_reference.csv", "requirements.txt", "README.md",
              "dry-run.log", "results-audit.log"]
    paths += [p.name for p in sorted(ROOT.glob("*.py"))]
    endpoints = {}
    for path in paths:
        if path.endswith("/trajectories.csv"):
            trials = {}
            with (ROOT / path).open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    key = (row["workers"], row["method"], row["seed"])
                    hit = trials.get(key, [None] * 7)[-1]
                    time = int(row["time_ticks"]) / 300
                    gap = float(row["objective_gap"])
                    if hit is None and gap <= 1e-4:
                        hit = time
                    trials[key] = [*key, row["round"], time, gap, hit]
            endpoints[path] = list(trials.values())
        elif path.endswith((".csv", ".json", ".log", ".py", ".md", ".txt")):
            files[path] = (ROOT / path).read_text(encoding="utf-8-sig")
    record = {"files": files, "runs": runs, "endpoints": endpoints}
    (ROOT / "report-data.js").write_text(
        "window.experimentReport = " + json.dumps(record, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
