"""Rebuild the six training grids from scalar risk minima and verify interval coverage."""
import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"

# Integer hundredths from the candidate grid table in scalar_design.txt.
# Each entry gives the step, the left extension and the three right extensions.
DESIGN = {
    "pg_quarter": (2, 4, (20, 31, 46)),
    "pg_base":    (4, 14, (45, 63, 92)),
    "gg_quarter": (2, 3, (19, 27, 40)),
    "gg_base":    (4, 10, (43, 58, 80)),
    "gp_quarter": (2, 4, (23, 32, 47)),
    "gp_base":    (5, 22, (56, 71, 93)),
}


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def reconstruct(curves=None):
    points = rows("risk_points.csv")
    intervals = {r["group"]: r for r in rows("reference_intervals.csv")}
    grids = {}
    for group, (step, left, right) in DESIGN.items():
        if curves is None:
            scan = [r for r in points if r["group"] == group and r["source"] == "scan"]
            center = min(scan, key=lambda r: float(r["mean"]))["tau"]
        else:
            center = json.loads((curves / group / "curve.json").read_text(encoding="utf8"))["center"]
        anchor = int((Decimal(str(center)) * 100).to_integral_value(rounding=ROUND_HALF_UP))
        block = [anchor + k * step for k in range(-1, 4)]
        grid = [v / 100 for v in [left, *block, *right]]
        if len(set(grid)) != 9 or grid != sorted(grid):
            raise ValueError(f"{group}: the rounded scan minimum is incompatible with the recorded extensions")
        bounds = intervals[group]
        count = sum(float(bounds["L"]) <= x <= float(bounds["U"]) for x in grid)
        if count != int(bounds["count_inside"]):
            raise ValueError(f"{group}: unexpected interval coverage")
        grids[group] = grid
    for path in [DATA / "grid.json", *(ROOT / "src/mixed" / key / "grid.json" for key in ("gg", "pggp"))]:
        if json.loads(path.read_text(encoding="utf8")) != grids:
            raise ValueError(f"Grid mismatch in {path.name}")
    return grids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, help="Folder with six GROUP/curve.json files from risk.py")
    parser.add_argument("--output", type=Path, help="New JSON file to create after verification")
    args = parser.parse_args()
    result = json.dumps(reconstruct(args.curves), separators=(",", ":")) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            out.write(result)
    else:
        print(result, end="")
