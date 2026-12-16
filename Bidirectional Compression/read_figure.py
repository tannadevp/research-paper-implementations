#Recover the plotted Figure 5 top-row line vertices from arXiv

import argparse
import csv

import pymupdf


COLORS = {
    (0., 0., 1.): "Synchronous SGD",
    (1., 0., 0.): "Inkheart SGD",
    (1., .647, 0.): "M4",
}
#PDF coordinates of the zero-time axis in each panel. Adjacent x ticks
#are 12.36777 PDF points apart and the y decade marks are 9.21598 apart.
PANELS = ((50, 120.17825, 50), (100, 254.81726, 50), (300, 389.45526, 25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument("output")
    args = parser.parse_args()
    rows = {}
    with pymupdf.open(args.pdf) as doc:
        for drawing in doc[51].get_drawings():
            color = drawing["color"]
            if color is None or (method := COLORS.get(tuple(round(c, 3) for c in color))) is None:
                continue
            bounds = drawing["rect"]
            if not 235 < bounds.y0 < 245 or bounds.width < 90:
                continue
            for workers, x0, tick in PANELS:
                if abs(bounds.x0 - x0) > .1:
                    continue
                segments = drawing["items"]
                if any(segment[0] != "l" for segment in segments):
                    raise ValueError("Expected a polyline in the top-row plot.")
                points = [segments[0][1], *(segment[2] for segment in segments)]
                values = [((p.x - x0) * tick / 12.36777,
                           10 ** (1 + (243.16910 - p.y) / 9.21598)) for p in points]
                rows[workers, method] = [(max(0, t), gap) for t, gap in values]
    if len(rows) != 9:
        raise ValueError(f"Expected nine source curves, got {len(rows)}.")
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("workers", "method", "simulated_seconds", "objective_gap"))
        for (workers, method), curve in sorted(rows.items()):
            writer.writerows((workers, method, t, gap) for t, gap in curve)


if __name__ == "__main__":
    main()
