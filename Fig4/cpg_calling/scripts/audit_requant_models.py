"""Audit model-parameter changes separately from measured genomic coverage."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open() as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cells = line.split()
            yield cells[0], float(cells[1]), float(cells[2])


def main():
    folder = ROOT / "raw_data/requant/models"
    native = folder / "r10.4.1_400bps.cpg.9mer.f5c_v1.7.model"
    adjusted = folder / "r10.4.1_400bps.cpg.9mer.requant_replaced.model"
    stats = {kind: dict(rows=0, changed_mean_rows=0, mean_absolute_current_change=0., max_absolute_current_change=0., changed_std_rows=0, max_absolute_std_change=0.) for kind in ["canonical", "modified"]}
    for (k1, m1, s1), (k2, m2, s2) in zip(rows(native), rows(adjusted), strict=True):
        if k1 != k2:
            raise ValueError("Model order differs")
        row = stats["modified" if "M" in k1 else "canonical"]
        diff = abs(m1 - m2)
        row["rows"] += 1
        row["changed_mean_rows"] += diff > 0
        row["mean_absolute_current_change"] += diff
        row["max_absolute_current_change"] = max(row["max_absolute_current_change"], diff)
        row["changed_std_rows"] += s1 != s2
        row["max_absolute_std_change"] = max(row["max_absolute_std_change"], abs(s1 - s2))
    for row in stats.values():
        row["mean_absolute_current_change"] /= row["rows"]
    out = folder / "parameter_change_audit.json"
    out.write_text(json.dumps(dict(model_rows=stats, genomic_sites_recovered=None, explanation="ReQuant predicts k-mer current parameters. Genomic coverage can only be evaluated by calling raw signals. Canonical rounding is inherited from upstream str(value)[:7] output; original source is unmodified.", native_rows=1953125, training_flag_mask_available=False), indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
