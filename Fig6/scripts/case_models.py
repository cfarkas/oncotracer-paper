"""Leave a genomic interval unobserved in each frozen Figure 1C classifier."""

from pathlib import Path
import os, sys, hashlib, json, subprocess, tempfile, zipfile
import h5py
import numpy as np
import pandas as pd
from scipy.special import expit, softmax, logit
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Fig6/source_data"
MODELS = ROOT / "oncotracer_outputs/nov2026_reference_cache/methylation"
CALLS = ROOT / "Fig4/cpg_calling/classifiers/dorado_sup52_cpg_v2"
CODES = {"MARLIN": "LocalStudy6f449086d666035d", "Sturgeon": "LocalStudya2d6a6a8276176f8"}
GENES = pd.read_table(ROOT / "Fig6/references/refseq_spans.tsv")
HOX = GENES[GENES.gene.str.fullmatch(r"HOX[ABCD][0-9]+")].copy()
HOX["cluster"] = HOX.gene.str[:4]
assert HOX.gene.nunique() == len(HOX) == 39
BLOCKS = HOX.groupby(["cluster", "chrom"]).agg(start=("start", "min"), end=("end", "max")).reset_index()
BLOCKS.start -= 10000
BLOCKS.end += 10000
PUBLISHED = pd.read_table(ROOT / "Fig1/source_data/figure_methylome_rows.tsv")


def save(df, name):
    df.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.12g")


def check_file(path, digest):
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == digest


def read_marlin():
    folder = CALLS / CODES["MARLIN"]
    model = MODELS / "marlin/marlin_v1.model.hdf5"
    check_file(model, "6210a674a0e7690b7b6c03184f5732a65037cf00ff4383e1892f26e90fdcb217")
    with h5py.File(model) as file:
        layers = []
        for label in ["dense_2", "dense_1", "dense"]:
            d = file["model_weights"][label][label]
            layers.append((d["kernel:0"][:], d["bias:0"][:]))
    ref = model.with_name("marlin_v1.features.RData")
    features = subprocess.check_output(
        ["Rscript", "-e", f'load("{ref}");writeLines(betas_sub_names)'], text=True
    ).splitlines()
    (name,) = (folder / "marlin_bed").glob("*.bed")
    sites = (
        pd.read_table(name, header=None, names=["chrom", "pos", "end", "beta", "id"])
        .set_index("id")
        .loc[features]
    )
    sites.chrom = sites.chrom.str.removeprefix("chr")
    sites["value"] = np.where(sites.beta.isna(), 0, np.where(sites.beta >= 0.5, 1, -1))
    actual = pd.read_table(folder / "predictions/predictions_full_matrix.tsv").iloc[0, 2:].astype(float)
    return sites, [layers], np.ones(1), actual.index.tolist(), {}, actual


def onnx_parameters(model):
    # The ONNX parser is optional in the main analysis environment. Keep the
    # external model and all temporary uncompressed weights on this host.
    with tempfile.TemporaryDirectory() as tmp:
        parser = os.getenv("ONNX_PYTHON", "LocalDisk66e19dbc80814b23/anaconda3/envs/sam2_env/bin/python")
        code = """import onnx, numpy as np, zipfile, sys
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as file:
    model=onnx.load_from_string(file.read('model.onnx'))
assert [n.op_type for n in model.graph.node[:20]]==['Gemm','Sigmoid','Gemm','Sigmoid','Gemm']*4
for item in model.graph.initializer:
    np.save(Path(sys.argv[2])/(item.name+'.npy'),onnx.numpy_helper.to_array(item))"""
        subprocess.run([parser, "-c", code, str(model), tmp], check=True)
        nets = []
        for i in range(4):
            net = []
            for layer in ["encoder.0.0", "encoder.1.0", "decoder.0"]:
                base = Path(tmp) / f"models.{i}.{layer}"
                net.append((np.load(str(base) + ".weight.npy").T, np.load(str(base) + ".bias.npy")))
            nets.append(net)
        return nets


def read_sturgeon():
    folder = CALLS / CODES["Sturgeon"]
    model = MODELS / "sturgeon/general.zip"
    check_file(model, "706e043f3b9f248e51e9e57b0a01085efb93ae01d8a52fcff53418c7b39bbe26")
    with zipfile.ZipFile(model) as f:
        features = pd.read_csv(f.open("probes.csv")).ID_REF
        keys = json.load(f.open("decoding.json"))
        names = [keys[str(i)] for i in range(len(keys))]
        temp = np.load(f.open("calibration.npy")).flatten()
        merge = json.load(f.open("merge.json"))
    # Coordinates come from the hg38 input, not the legacy model manifest.
    bed = pd.read_table(folder / "bed/merged_probes_methyl_calls.bed").set_index("probe_id")
    sites = bed.reindex(features).rename(columns={"chromStart": "pos"})
    sites["value"] = sites.methylation_call.replace(0, -1).fillna(0)
    actual = pd.read_csv(folder / "predictions/merged_probes_methyl_calls_general.csv").iloc[0, 1:]
    return sites, onnx_parameters(model), temp, names, merge, actual


class Model:
    def __init__(self, model):
        self.model = model
        self.sample = CODES[model]
        calls, nets, self.temp, names, merge, self.expected = (
            read_marlin if model == "MARLIN" else read_sturgeon
        )()
        index = np.flatnonzero(calls.value.to_numpy() != 0)
        sites = calls.iloc[index].copy()
        self.names = [next((k for k, v in merge.items() if x in v), x) for x in names]
        self.classes = sorted(set(self.names))
        self.project = np.array([[float(x == label) for label in self.classes] for x in self.names])
        self.target = self.classes.index(self.expected.idxmax())
        # Additive first-layer inputs permit exact omission of any subset of
        # observed probes, including all sites in a chromosome. Later layers
        # are recomputed for each mask. No parameter is fitted to either case.
        self.chrom = pd.to_numeric(sites.chrom, errors="coerce").fillna(99).astype(int)
        sites["chrom"] = self.chrom
        sites["ix"] = index
        sites = sites.sort_values(["chrom", "pos"])
        self.layers = [net[1:] for net in nets]
        self.base = []
        weights = []
        for net in nets:
            w, b = net[0]
            assert len(w) == len(calls)
            a = w[sites.ix.values] * sites.value.to_numpy("f4")[:, None]
            self.base.append(a.sum(axis=0, dtype="f8") + b)
            weights.append(a)
        self.base = np.array(self.base)
        self.weights = np.stack(weights, axis=1)
        self.sites = sites.reset_index(drop=True)[["chrom", "pos", "value"]].astype(int)
        scores, member = self.predict(self.base[None])
        self.score = scores[0, self.target]
        self.member = member[0]
        match = PUBLISHED[
            (PUBLISHED.library_id == "ONT:" + self.sample) & (PUBLISHED.model == self.model)
        ].iloc[0]
        self.err = np.max(abs(scores[0] - self.expected[self.classes].values))
        print(
            self.sample,
            model,
            len(sites),
            self.classes[self.target],
            self.score,
            match.top_score,
            self.err,
            flush=True,
        )
        assert len(sites) == match.covered_probes and self.classes[self.target] == match.top_class
        np.testing.assert_allclose(scores[0], self.expected[self.classes].values, atol=3e-5, rtol=0)
        assert abs(self.score - match.top_score) < 3e-5 and scores[0].argmax() == self.target

    def predict(self, z):
        predictions = []
        for j, layers in enumerate(self.layers):
            (w, b), (v, c) = layers
            logits = expit(expit(z[:, j]) @ w + b) @ v + c
            predictions.append(softmax(logits / self.temp[j], axis=1) @ self.project)
        pred = np.stack(predictions, axis=1)
        # Sturgeon 0.5.1 returns the member with the largest calibrated class
        # probability, after combining the named classes in merge.json.
        index = pred.max(axis=2).argmax(axis=1)
        return pred[np.arange(len(index)), index], index

    def mask(self, ix):
        sums = np.stack(
            [self.weights[i].sum(axis=0, dtype="f8") if len(i) else np.zeros_like(self.base) for i in ix]
        )
        scores, member = self.predict(self.base[None] - sums)
        masked = scores[:, self.target]
        return pd.DataFrame(
            dict(
                sample=self.sample,
                model=self.model,
                label=self.classes[self.target],
                probes=[len(x) for x in ix],
                full=self.score,
                masked=masked,
                delta=100 * (self.score - masked),
                log_odds_drop=logit(self.score) - logit(masked),
                top=np.array(self.classes)[scores.argmax(axis=1)],
                full_member=self.member + 1,
                member=member + 1,
            )
        )

    def groups(self, groups, labels):
        keys, ix = zip(*[(k, v.index.values) for k, v in groups])
        batches = [self.mask(ix[k : k + 1000]) for k in range(0, len(ix), 1000)]
        return pd.concat([pd.DataFrame(keys, columns=labels), pd.concat(batches, ignore_index=True)], axis=1)


def overlaps(df, b):
    return df.chrom.eq(b.chrom) & df.pos.ge(b.start) & df.pos.lt(b.end)


def hox_test(case):
    # Assess atypical influence for blocks of consecutive measured probes.
    # The genomic background uses disjoint blocks of the same probe count,
    # starting at the first measured autosomal probe on each chromosome.
    s = case.sites
    regions = [s.index[overlaps(s, b)].to_numpy() for b in BLOCKS.itertuples()]
    excluded = np.zeros(len(s), bool)
    excluded[np.concatenate(regions)] = True
    bg = []
    overall = case.mask(regions + [np.concatenate(regions)])
    overall["cluster"] = list(BLOCKS.cluster) + ["All four"]
    overall["full_probes"] = len(s)
    overall["full_error"] = case.err
    for j, ix in enumerate(regions):
        n = len(ix)
        if not n:
            continue
        choices = []
        for c, g in s.loc[s.chrom.between(1, 22)].groupby("chrom"):
            order = g.index.to_numpy()
            chunks = order[: len(order) // n * n].reshape(-1, n)
            chunks = chunks[~excluded[chunks].any(axis=1)]
            choices.extend(chunks)
        starts = np.array([z[0] for z in choices])
        ends = np.array([z[-1] for z in choices])
        test = pd.concat(
            [case.mask(choices[k : k + 500]) for k in range(0, len(choices), 500)], ignore_index=True
        )
        test["chrom"] = s.chrom.values[starts]
        test["first"] = s.pos.values[starts]
        test["last"] = s.pos.values[ends]
        test["cluster"] = BLOCKS.cluster.iloc[j]
        obs = abs(overall.log_odds_drop.iloc[j])
        overall.loc[j, "blocks"] = len(test)
        overall.loc[j, "tail_p"] = (1 + (test.log_odds_drop.abs() >= obs - 1e-12).sum()) / (len(test) + 1)
        overall.loc[j, "median_abs"] = test.log_odds_drop.abs().median()
        bg.append(test)
    return overall, pd.concat(bg, ignore_index=True)


def annotate(r):
    d = GENES[(GENES.chrom == r.chrom) & (GENES.end > r.start) & (GENES.start < r.end)]
    if len(d):
        return "|".join(d.gene.unique())
    return ""


def scan(case):
    s = case.sites.query("chrom<=22").copy()
    scans = []
    width = 100000
    for offset in [0, width // 2]:
        s["start"] = (s.pos + offset) // width * width - offset
        t = case.groups(s.groupby(["chrom", "start"]), ["chrom", "start"])
        t["start"] = t.start.clip(lower=0)
        t["end"] = t.start + width
        if offset:
            t.loc[t.start == 0, "end"] = offset
        t["offset"] = offset
        t = t.sort_values(["log_odds_drop", "chrom", "start"], ascending=[False, True, True]).reset_index(
            drop=True
        )
        t["rank"] = t.index + 1
        t["genes"] = ""
        for i in list(range(30)) + list(t.tail(10).index):
            t.loc[i, "genes"] = annotate(t.loc[i])
        scans.append(t)
    whole = case.groups(s.groupby(["chrom"]), ["chrom"])
    primary = scans[0]
    # Joint masks are recomputed. Summing the effects would ignore nonlinearities.
    selected = primary.head(100)
    selections = []
    covered = np.zeros(len(case.sites), bool)
    for r in selected.itertuples():
        covered |= overlaps(case.sites, r).values
        selections.append(np.flatnonzero(covered))
    joint = case.mask(selections)
    joint["k"] = np.arange(1, len(joint) + 1)
    # Verify that grouping probes does not alter the ordinary forward pass.
    for mask, prob in [(selections[0], joint.masked.iloc[0]), (selections[9], joint.masked.iloc[9])]:
        keep = np.ones(len(case.sites), bool)
        keep[mask] = False
        bias = case.base - case.weights.sum(0, dtype="f8")
        z = case.weights[keep].sum(0, dtype="f8") + bias
        np.testing.assert_allclose(case.predict(z[None])[0][0, case.target], prob, atol=1e-8)
    return pd.concat(scans, ignore_index=True), whole, joint


def sensitivity():
    bg = pd.read_table(OUT / "background.tsv").merge(BLOCKS[["cluster", "start", "end"]], on="cluster")
    target = pd.read_table(OUT / "cluster_masks.tsv").query("cluster!='All four'")
    z = bg.merge(
        target[["model", "cluster", "log_odds_drop"]], on=["model", "cluster"], suffixes=["", "_target"]
    )
    z["exceed"] = z.log_odds_drop.abs() >= z.log_odds_drop_target.abs() - 1e-12
    z["ratio"] = (z["last"] - z["first"] + 1) / (z.end - z.start)
    results = []
    for condition, data in [("Probe count", z), ("Count and span", z[z.ratio.between(0.5, 2)])]:
        d = (
            data.groupby(["sample", "cluster"])
            .agg(blocks=("exceed", "size"), as_extreme=("exceed", "sum"))
            .reset_index()
        )
        assert len(d) == 8
        d["tail_p"] = (1 + d.as_extreme) / (1 + d.blocks)
        d["tail_q"] = false_discovery_control(d.tail_p)
        d["match"] = condition
        results.append(d)
    save(pd.concat(results, ignore_index=True), "mask_sensitivity")


def main():
    outputs = {k: [] for k in ["cluster_masks", "background", "windows", "chromosomes", "joint_masks"]}
    for key in CODES:
        case = Model(key)
        series = hox_test(case) + scan(case)
        print(
            series[0][["cluster", "probes", "delta", "log_odds_drop", "blocks", "tail_p"]]
            .round(5)
            .to_string(index=False)
        )
        print(
            series[2]
            .head(8)[["chrom", "start", "genes", "probes", "delta", "masked", "top"]]
            .round(6)
            .to_string(index=False)
        )
        for store, frame in zip(outputs.values(), series):
            store.append(frame)
    for name, seq in outputs.items():
        data = pd.concat(seq, ignore_index=True)
        if name == "cluster_masks":
            ok = data.tail_p.notna()
            assert ok.sum() == 8
            data.loc[ok, "tail_q"] = false_discovery_control(data.loc[ok, "tail_p"])
        save(data, name)
    save(BLOCKS, "hox_blocks")
    sensitivity()


if __name__ == "__main__":
    main()
