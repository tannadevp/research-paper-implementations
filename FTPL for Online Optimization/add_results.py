"""Write the 200-trial results and verdict into README.md and index.html.
"""
import csv
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START, END = "<!-- results:start -->", "<!-- results:end -->"


def pm(e):
    return f"{e['mean']:.2f} ± {e['se']:.2f}"


def table(head, rows):
    return head, rows


def build():
    s = json.loads((ROOT / "runs" / "scale-jump-audit" / "summary.json").read_text(encoding="utf-8"))
    ps = sorted((k for k in s if k != "width_invariance"), key=float)
    main = table(("p₊", "FTL", "FTPL", "AdaFTPL", "FTPL − AdaFTPL (paired)"),
                 [(f"{float(p):g}", *(pm(s[p]["regret"][m]) for m in ("FTL", "FTPL", "AdaFTPL")),
                   pm(s[p]["fixed_minus_ada"])) for p in ps])
    boot = table(("p₊", "Paper gap", "Our middle 95% of 10-trial gaps", "Share of 10-trial gaps ≥ paper"),
                 [(f"{float(p):g}", f"{b['paper_fixed_minus_ada']:.2f}",
                   "{:.2f} to {:.2f}".format(*b["gap_middle_95_percent"]),
                   f"{100 * b['probability_of_gap_at_least_as_large']:.2f}%")
                  for p in ps if (b := s[p].get("ten_trial_bootstrap"))])
    with (ROOT / "curvature_diagnosis.csv").open(encoding="utf-8", newline="") as f:
        diag = table(("p₊", "Variant", "Mean ± SE", "Median"),
                     [(f"{float(r['p_plus']):g}", r["variant"],
                       f"{float(r['mean']):.2f} ± {float(r['se']):.2f}", f"{float(r['median']):.2f}")
                      for r in csv.DictReader(f)])
    return [
        ("Fresh validation: 200 trials, T = 3,000, r = 11.5 (calibrated)", main),
        ("Could the paper’s 10-run average be chance?", boot),
        ("Does the curvature definition explain the gap? (l2 is outside the paper’s Eq. 2)", diag),
    ]


VERDICT = (
    "Verdict: partial reproduction; full Figure 1 comparison inconclusive. The floor r is not reported in the paper; r = 11.5 was "
    "calibrated to the p₊ = 1 target, so the match there is not independent confirmation. "
    "Read the p₊ = 0.75 result from the tables above."
)


def replace_block(text, block, anchor=None):
    wrapped = f"{START}\n{block}\n{END}\n"
    if START in text:
        return re.sub(f"{START}.*?{END}\n?", lambda _: wrapped, text, flags=re.S)
    if anchor:
        match = re.search(anchor, text)
        if match:
            return text[:match.start()] + wrapped + text[match.start():]
    return text.rstrip() + "\n\n" + wrapped


def main():
    sections = build()
    md, page = [], ["<section>"]
    for title, (head, rows) in sections:
        md += [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows] + [""]
        page.append(f"<h2>{html.escape(title)}</h2><div style=\"overflow-x:auto\"><table><thead><tr>"
                    + "".join(f"<th scope=\"col\">{html.escape(h)}</th>" for h in head)
                    + "</tr></thead><tbody>"
                    + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                              for r in rows)
                    + "</tbody></table></div>")
    md.append(VERDICT)
    page += [f"<p>{html.escape(VERDICT)}</p>", "</section>"]

    for name, block, anchor in (
        ("README.md", "\n".join(md), r"## Submission checklist"),
        ("index.html", "\n".join(page), r"<section[^>]*>\s*<h2>Conclusion</h2>"),
    ):
        path = ROOT / name
        path.write_text(replace_block(path.read_text(encoding="utf-8"), block, anchor), encoding="utf-8")
        print("updated", name)


if __name__ == "__main__":
    main()
