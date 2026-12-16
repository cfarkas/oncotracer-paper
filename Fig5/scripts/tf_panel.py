"""Literature-guided transcription factors and native CpG positions in Figure 5.

Pick one vertebrate profile per factor by reference CpG support. Patient
measurements and between-group differences never enter this choice.
"""

from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
from tf_common import CACHE, META, load, save
from tf_intervals import genome, META_PWM, WIDTH
from tf_features import samples, profile, EXAMPLES

READING = [
    ("Leukemia", "PAX5 IKZF1 EBF1 ETV6 TCF3 ERG", "10.1101/cshperspect.a034835"),
    ("Leukemia", "RUNX1 GATA2 CEBPA", "10.1038/s41588-018-0270-1"),
    ("Leukemia", "SPI1", "10.1177/1176935119859863"),
    ("CNS", "OLIG2 SOX2 SOX10 SOX9 NFIA HES1", "10.1038/s41583-018-0014-3"),
    ("CNS", "ASCL1 POU3F2 NFIB ZEB1", "10.1002/glia.23873"),
]


def selection():
    ref = load("tf_reference").query("hits>0")
    records = []
    for field, names, doi in READING:
        for gene in names.split():
            sub = ref.loc[ref.tf.str.upper() == gene].sort_values(
                ["center_possible", "matrix"], ascending=[False, True]
            )
            assert len(sub)
            best = sub.iloc[0]
            records.append(
                dict(
                    panel=field,
                    factor=gene,
                    matrix=best.matrix,
                    profile_name=best.tf,
                    matches=best.hits,
                    possible=best.center_possible,
                    alternatives=len(sub),
                    reference="https://doi.org/" + doi,
                )
            )
    return pd.DataFrame(records)


PANEL = selection()
# Include the earlier orientation controls in the repeat run to verify agreement.
KEYS = list(PANEL.matrix) + EXAMPLES


def chromosome(c):
    seq, hits = genome(c)
    cg = np.flatnonzero((seq[:-1] == 67) & (seq[1:] == 71)).astype("i4")
    del seq
    chosen = META_PWM.index[META_PWM.matrix.isin(KEYS)]
    hits = hits[np.isin(hits["motif"], chosen)]
    x, _ = samples(c, cg, matched=False)
    out = profile(cg, hits, x, KEYS)
    print(c, len(cg), len(hits), flush=True)
    return out


def main():
    with ProcessPoolExecutor(int(os.getenv("TF_WORKERS", 10))) as pool:
        total = sum(pool.map(chromosome, range(1, 23)))
    i, j, k = np.indices((len(KEYS), len(META), 150))
    frame = pd.DataFrame(
        dict(
            matrix=np.array(KEYS)[i.ravel()],
            sample=META["sample"].values[j.ravel()],
            offset_bp=20 * k.ravel() - 1490,
        )
    )
    for a, key in enumerate(["possible", "n", "m", "h", "covered"]):
        frame[key] = total[:, :, a, :].ravel()
    anchors = frame[frame.matrix.isin(EXAMPLES)].reset_index(drop=True)
    pd.testing.assert_frame_equal(anchors, load("tf_profiles"))
    out = frame[frame.matrix.isin(PANEL.matrix)]
    save(out, "tf_panel_profiles")
    save(PANEL, "tf_panel")
    print("Verified all four reference profiles and generated", len(out), "matrix-library bins.")


if __name__ == "__main__":
    main()
