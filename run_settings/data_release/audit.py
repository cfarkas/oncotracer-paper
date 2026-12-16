"""Find Python name errors without importing analysis programs or running workflows."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "run_settings/paper_figures"))
from review_paper_code import sources, OUTPUT
from pyflakes import api

class Reporter:
    def __init__(self):
        self.items = []

    def flake(self, warning):
        label = type(warning).__name__
        code = ""
        if label in {"UndefinedName", "UndefinedLocal", "RedefinedWhileUnused", "ImportStarUsage"}:
            code = str(warning.message_args[0])
        self.items.append((warning.filename, warning.lineno, label, code))

    def unexpectedError(self, filename, msg):
        self.items.append((filename, 0, "unexpected error", ""))

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.items.append((filename, lineno, "syntax error", ""))


def main():
    rep = Reporter()
    checked = 0
    for file in sorted(sources()):
        if file.suffix == ".py":
            checked += 1
            api.check(file.read_bytes(), str(file.relative_to(ROOT)), rep)
    with (OUTPUT / "python_findings.tsv").open("w") as dst:
        writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
        writer.writerow(["script", "line", "finding", "symbol"])
        writer.writerows(rep.items)
    print(checked, "Python programs scanned", len(rep.items), "findings")


if __name__ == "__main__":
    main()
