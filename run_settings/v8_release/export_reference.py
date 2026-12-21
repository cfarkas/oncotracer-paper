"""Export learned parameters and aggregated reference features only."""

from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
import pysam

V = Path(__file__).resolve().parent
PAPER = V.parents[1]
F = PAPER / "Fig4"
sys.path.insert(0, str(F / "scripts"))
import blood_cpg_influence as blood
from blood_cpg_influence import core, fit
from predict_blood import bench


def main():
    path = V / "bundle" / "oncotracer-cohort-v1.npz"
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".tmp.npz")
    x = {"schema": np.array("oncotracer.cohort.v1")}
    bins = pd.read_table(blood.REGIONS)
    keys = (bins.chrom.str[3:].astype(int) * 300000 + bins.start // 1000).to_numpy("i4")
    ix = np.load(fit.OBS / "final/panel.npz")["ix"]
    m, ref, recipe, _ = blood.prepare_model(ix, [])
    assert recipe["lam"] == 0 and recipe["outlier"] == 0.02 and ref.supported.all()
    print("Model", ref.A.shape, ref.finite.sum(), flush=True)
    x.update(
        blood_key=keys[ix],
        classes=np.asarray(m.classes),
        bayes=ref.A,
        parent=np.asarray([core.FINE_PARENT[t] for t in m.classes]),
    )
    for k, t in m.state_dict().items():
        if (
            k.startswith(("encoder.", "gates.", "parent_head.", "child_head."))
            or k == "child_parent"
        ):
            x[k] = t.detach().cpu().numpy()
    nn = bench.incumbent_panels(None, -1, m.classes, set())
    assert len(nn) == 3
    for i, h in enumerate(nn):
        print("NNLS", i, len(h["ix"]), h["A"].shape, h["supported"].sum(), flush=True)
        x[f"nn_key{i}"] = keys[h["ix"]]
        x[f"nn_ref{i}"] = h["A"]
        x[f"nn_use{i}"] = h["supported"]
    base = PAPER / "Fig8/work/composition"
    a = np.load(base / "atlas.npz", allow_pickle=False)
    tiles = sparse.load_npz(base / "tiles.npz").tocsr()
    assert np.array_equal(a["classes"], x["classes"]) and np.all(tiles.data == 1)
    x.update(
        tf_key=a["sitekey"].astype("i4"),
        normal=a["ref"],
        factor=a["factors"],
        tile_indices=tiles.indices,
        tile_indptr=tiles.indptr,
    )
    # Two independent brain atlases. Preserve official order and the reference labels.
    labels = (
        pd.read_table(F / "single_cell/source_data/zhou_reference_usage.tsv")
        .query("fitted_domain=='CNS'")
        .set_index("subtype")
        .label
    )
    for name, src, start in [
        ("tian", F / "inputs/brain_tian.tsv", 5),
        ("zhou", F / "single_cell/inputs/atlases/sc_zhou_cns38.tsv", 4),
    ]:
        a = pd.read_table(src)
        cols = list(a)[start:]
        x[name + "_pos"] = (
            a.chrom.str[3:].astype("i8") * 1000000000 + a.start
        ).to_numpy()
        x[name + "_ref"] = a[cols].to_numpy("f8")
        x[name + "_ids"] = np.array(cols)
        x[name + "_labels"] = np.array(
            [labels[k] if name == "zhou" else k for k in cols]
        )
        print(name, len(a), len(cols), np.isfinite(x[name + "_ref"]).all(), flush=True)
    fasta = json.loads((F / "cpg_calling/inputs/hg38_lr_hq.json").read_text())[
        "inputs"
    ]["reference"]["path"]
    # CpG coordinates only. No patient genome or copy of the reference sequence.
    positions = []
    with pysam.FastaFile(fasta) as fa:
        x["lengths"] = np.array(
            [fa.get_reference_length("chr" + str(c)) for c in range(1, 23)], dtype="i4"
        )
        for i in range(1, 23):
            s = np.frombuffer(fa.fetch("chr" + str(i)).upper().encode(), dtype="u1")
            cyt = np.flatnonzero((s[:-1] == 67) & (s[1:] == 71))
            positions.append(i * 1000000000 + cyt)
    x["cpg_delta"] = np.diff(np.r_[0, np.concatenate(positions)]).astype("u4")
    assert all(np.asarray(a).dtype.kind != "O" for a in x.values())
    embed = pd.read_table(PAPER / "Supp3/inputs/menet_regions.tsv")
    x["embedding_key"] = (
        embed.chrom.str[3:].astype(int) * 300000 + embed.start // 1000
    ).to_numpy("i4")
    assert len(np.unique(x["embedding_key"])) == 70339
    np.savez_compressed(part, **x)
    part.replace(path)
    (V / "arrays.json").write_text(
        json.dumps({k: [str(a.dtype), a.shape] for k, a in x.items()}, indent=2)
    )
    print(
        path.name,
        path.stat().st_size,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    main()
