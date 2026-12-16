"""Shared file locations and coordinate conventions for independent replication."""

from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parents[1]
F5 = PAPER / "Fig5"
SOURCE = F5 / "source_data"
BUILD = Path(os.environ.get("EXTERNAL_BUILD_DIR", HERE))
WORK = BUILD / "work"
OUT = BUILD / "results"
RAW = F5 / "raw_data/public_methylomes"
for path in [WORK, OUT]:
    path.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(F5 / "scripts"))


def save(frame, name):
    frame.to_csv(OUT / f"{name}.tsv", sep="\t", index=False, float_format="%.10g")
    return frame


def grid():
    return np.load(WORK / "coordinate_grid.npy", mmap_mode="r")


def data(sample):
    return np.memmap(WORK / (sample + ".counts"), mode="r", dtype="<u2").reshape(-1, 3)
