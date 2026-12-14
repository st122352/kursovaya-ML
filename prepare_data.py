"""Extract tensile tests from Holmström, Mendeley Data v1 (CC BY-NC 3.0)."""
from pathlib import Path
import csv
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
COLUMNS = ["Emod", "poisson_inplane", "poisson_outofplane"]


def prepare(archive):
    tests = {}
    pattern = r"/fig10[acd]/PA(15|30)_(\d+)_(\d+)_(Emod|poisson_inplane|poisson_outofplane)\.txt$"
    with zipfile.ZipFile(archive) as source:
        for path in source.namelist():
            match = re.search(pattern, "/" + path)
            if match:
                key = tuple(map(int, match.groups()[:3]))
                field = match[4]
                row = tests.setdefault(key, {})
                if field in row:
                    raise ValueError(f"Duplicate measurement: {key}, {field}")
                row[field] = float(source.read(path).strip())
    if len(tests) != 48 or any(set(row) != set(COLUMNS) for row in tests.values()):
        raise ValueError("Expected 48 specimens with three measurements each in dataset v1.")
    out = ROOT / "data" / "pa6.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["glass_wt_pct", "angle_deg", "replicate", "E_MPa", "nu_in", "nu_out"])
        for key, row in sorted(tests.items()):
            writer.writerow([*key, *(f"{row[k]:.6f}" for k in COLUMNS)])


if __name__ == "__main__":
    prepare(sys.argv[1])
