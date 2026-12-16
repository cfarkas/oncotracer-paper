"""Validate the preserved native whole-library MEnet/Nanomix evidence independently of figure layout."""
import collections
import importlib.util
import re
import subprocess
import sys
import numpy as np
import pysam
from support import *

def validate():
    checks = []

    def check(name, value):
        checks.append(dict(check=name, passed=bool(value)))
        if not value:
            raise AssertionError(name)

    def checked_stamp(item):
        check("Checksum " + item["path"], sha(item["path"]) == item["sha256"])

    inventory = read_tsv(ROOT / "inputs/library_inventory.tsv")
    samples = [s["sample"] for s in inventory]
    check(
        "All 19 original ONT libraries, without duplicates",
        len(samples) == len(set(samples)) == 19
        and set(samples)
        == {s["sample"] for s in read_tsv(FIG4 / "source_data/library_inventory.tsv")},
    )
    check(
        "Twelve blood and seven CNS libraries",
        collections.Counter(s["domain"] for s in inventory) == {"blood": 12, "CNS": 7},
    )
    for baseline in sorted((ROOT / "raw_data/nanomix_baseline").glob("*.tsv")):
        check(
            "Unchanged Nanomix baseline " + baseline.name,
            sha(baseline) == sha(FIG4 / "source_data" / baseline.name),
        )
    env = load_json(ROOT / "provenance/environment.json")
    checked_stamp(env["script"])
    for item in env["publisher_files"] + env["source_files"]:
        checked_stamp(item)
    check(
        "Pinned source commit",
        env["source_commit"] == "7303e9ac316719da2a34dcde19fcb76c05320df2",
    )
    manifest = load_json(ROOT / "inputs/menet_model_manifest.json")
    labels = manifest["cell_labels"]
    features = read_tsv(ROOT / "inputs/menet_regions.tsv")
    order = (ROOT / "inputs/menet_feature_order.txt").read_text().splitlines()
    cats = {r["MinorGroup"]: r["Tissue"] for r in manifest["categories"]}
    check(
        "Actual 70,339 native feature order",
        len(features) == len(set(order)) == 70339
        and [r["feature_id"] for r in features] == order,
    )
    candidates = {
        f"{c}:{s}-{e}"
        for c, s, e, *rest in (
            line.split()
            for line in (
                ROOT / "raw_data/MEnet/ref_1000bp_2000regions_0.4diff.sort.bed"
            )
            .read_text()
            .splitlines()
        )
    }
    check(
        "Features are subset of 87,726 public candidate windows",
        len(candidates) == 87726 and set(order).issubset(candidates),
    )
    check(
        "Six published folds, 39 minor and 29 major labels",
        manifest["folds"] == 6 and len(labels) == 39 and len(set(cats.values())) == 29,
    )
    check(
        "Only autosomal model features",
        {r["chrom"] for r in features} == {"chr" + str(i) for i in range(1, 23)},
    )
    check(
        "No invented finer CNS labels",
        labels.count("Nerve") == 1
        and not any(c in labels for c in ["OPC", "Astro", "Oligo", "Exc", "Inh"]),
    )
    parity = load_json(ROOT / "provenance/inference_parity.json")
    check(
        "Published CPU and device inference parity",
        parity["native_CPU_vs_batched_device_max_abs_difference"] < 1e-5,
    )
    for key in ["published_source", "weights", "inference"]:
        checked_stamp(parity[key])
    stats = np.load(ROOT / "inputs/menet_imputation.npz")
    check(
        "Stored native imputation statistics finite",
        np.isfinite(stats["statistics"]).all()
        and np.all((stats["statistics"] >= 0) & (stats["statistics"] <= 1))
        and stats["features"].tolist() == order
        and stats["cell_labels"].tolist() == labels,
    )
    null = np.load(ROOT / "source_data/menet_null_predictions.npz")
    check(
        "Missing-only control is a complete native ensemble output",
        null["mean"].shape == (1, 39)
        and null["folds"].shape == (6, 1, 39)
        and np.allclose(null["mean"][0], null["folds"][:, 0].mean(axis=0), atol=1e-7),
    )
    check(
        "Missing-only output is not interpreted as measured evidence",
        np.isclose(null["mean"].sum(), 1, atol=1e-6) and (null["mean"] > 0).all(),
    )
    minors = {
        (r["sample"], r["minor_cell_type"]): r
        for r in read_tsv(ROOT / "source_data/menet_minor_fractions.tsv")
    }
    majors = {
        (r["sample"], r["major_cell_type"]): r
        for r in read_tsv(ROOT / "source_data/menet_major_fractions.tsv")
    }
    summary = {
        r["sample"]: r for r in read_tsv(ROOT / "source_data/method_assessment.tsv")
    }
    check(
        "All minor projections and assessment rows retained",
        len(minors) == 19 * 39 and set(summary) == set(samples),
    )
    fa = pysam.FastaFile(str(REFERENCE))
    chrom_ids = {c: i for i, c in enumerate(fa.references)}
    fa.close()
    fc = np.array([chrom_ids[r["chrom"]] for r in features])
    fs = np.array([int(r["start"]) for r in features])
    fe = fs + 1000
    sys.path.insert(0, str(FIG4 / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "nanomix_model_check", FIG4 / "scripts/model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pan = read_tsv(FIG4 / "inputs/pan39.tsv")
    cells = load_json(FIG4 / "inputs/atlas_manifest.json")["pan39"]["cell_types"]
    A = np.array([[float(r[c]) for c in cells] for r in pan])
    pc = np.array([chrom_ids[r["chrom"]] for r in pan])
    ps = np.array([int(r["start"]) for r in pan])
    pe = np.array([int(r["end"]) for r in pan])
    for sample in inventory:
        sid = sample["sample"]
        folder = ROOT / "cache" / sid
        er = load_json(folder / "extraction.json")
        fr = load_json(folder / "features.json")
        pr = load_json(folder / "predictions.json")
        check(
            sid + " unchanged original modBAM",
            stamp(sample["bam"], False) == er["inputs"]["bam"],
        )
        for receipt in [er, fr, pr]:
            checked_stamp(receipt["output"])
            check(
                sid + " receipt fingerprint",
                receipt["fingerprint"] == digest(receipt["inputs"]),
            )
            for name in ["script", "support", "inference"]:
                if name in receipt["inputs"]:
                    checked_stamp(receipt["inputs"][name])
        checked_stamp(fr["scenarios"])
        checked_stamp(pr["full"])
        check(
            sid + " published weight identity",
            pr["inputs"]["model_sha256"] == parity["weights"]["sha256"],
        )
        z = np.load(folder / "molecule_CpG_counts.npz")
        cp = z["cpg_coordinate"]
        r = z["read_idx"]
        ci = z["cpg_idx"]
        check(
            sid + " unique sorted molecule/CpG observations",
            len(r) == len(ci)
            and np.all((np.diff(r) > 0) | ((np.diff(r) == 0) & (np.diff(ci) > 0))),
        )
        check(sid + " distinct genomic CpGs", len(np.unique(cp)) == len(cp))
        index = z["cpg_feature"]
        good = index >= 0
        chrom = cp >> 32
        pos = cp & np.uint64(0xFFFFFFFF)
        check(
            sid + " native CpG-window assignment",
            np.all(chrom[good] == fc[index[good]])
            and np.all(pos[good] >= fs[index[good]])
            and np.all(pos[good] < fe[index[good]]),
        )
        pi = z["cpg_pan39"]
        pg = pi >= 0
        check(
            sid + " pan39 full-dyad assignment",
            np.all(chrom[pg] == pc[pi[pg]])
            and np.all(pos[pg] >= ps[pi[pg]])
            and np.all(pos[pg] + 2 <= pe[pi[pg]]),
        )
        counts = [cpg_counts(z, t) for t in [70, 80, 90]]
        check(
            sid + " valid nested confidence counts",
            all(np.all(m >= 0) and np.all(m <= n) for m, n in counts)
            and np.all(counts[0][1] >= counts[1][1])
            and np.all(counts[1][1] >= counts[2][1]),
        )
        X = np.load(folder / "feature_scenarios.npz")["X"]
        x, meta = feature_vector(z, 70339)
        w, _ = feature_vector(z, 70339, weighted=True)
        check(
            sid + " original CpG-mean feature vector and missingness",
            X.shape == (285, 70339) and np.allclose(x, X[0], equal_nan=True, atol=3e-8),
        )
        check(
            sid + " count-weighted aggregation kept separate",
            np.allclose(w, X[3], equal_nan=True, atol=3e-8),
        )
        scenarios = read_tsv(folder / "feature_scenarios.tsv")
        boot = [i for i, s in enumerate(scenarios) if s["scenario"] == "bootstrap"]
        check(
            sid + " 200 whole-read bootstraps and 80 subsamples",
            len(boot) == 200
            and sum(s["scenario"] == "downsample" for s in scenarios) == 80,
        )
        coverage = er["summary"]
        check(
            sid + " coverage and informative-read totals",
            coverage["covered_regions"]
            == meta["covered_regions"]
            == int(summary[sid]["observed_features"])
            and coverage["confident_CpG_calls"] == meta["confident_CpG_calls"]
            and coverage["informative_reads"] == len(informative_reads(z)),
        )
        pred = np.load(folder / "menet_predictions.npz")
        p = pred["mean"]
        fold = pred["folds"]
        check(
            sid + " finite simplex outputs in every scenario and fold",
            p.shape == (285, 39)
            and fold.shape == (6, 285, 39)
            and np.isfinite(p).all()
            and np.isfinite(fold).all()
            and np.all(p >= 0)
            and np.all(fold >= 0)
            and np.allclose(p.sum(axis=1), 1, atol=2e-6)
            and np.allclose(fold.sum(axis=2), 1, atol=2e-6),
        )
        check(
            sid + " six-fold native mean", np.allclose(p, fold.mean(axis=0), atol=1e-7)
        )
        lo, hi = np.quantile(p[boot], [0.025, 0.975], axis=0)
        check(
            sid + " exported intervals and full fractions",
            all(
                np.isclose(float(minors[sid, c]["fraction"]), p[0, j])
                and np.isclose(float(minors[sid, c]["lower95"]), lo[j])
                and np.isclose(float(minors[sid, c]["upper95"]), hi[j])
                for j, c in enumerate(labels)
            ),
        )
        check(
            sid + " fold spread distinct from bootstrap CI",
            np.isclose(
                float(summary[sid]["maximum_fold_range"]),
                np.ptp(fold[:, 0], axis=0).max(),
            )
            and np.isclose(float(summary[sid]["maximum_CI_width"]), (hi - lo).max()),
        )
        for group in set(cats.values()):
            ids = np.array([cats[c] == group for c in labels])
            mr = majors[sid, group]
            sums = fold[:, 0][:, ids].sum(axis=1)
            check(
                sid + " grouped fold range " + group,
                np.isclose(float(mr["fraction"]), p[0, ids].sum())
                and np.isclose(float(mr["fold_min"]), sums.min())
                and np.isclose(float(mr["fold_max"]), sums.max()),
            )
        m, n = counts[1]
        mm = np.bincount(pi[pg], weights=m[pg], minlength=len(pan))
        nn = np.bincount(pi[pg], weights=n[pg], minlength=len(pan))
        if sample["domain"] == "blood":
            old = np.load(FIG4 / "cache" / sid / "pan39.npz")
            om, on = mod.aggregate(old, len(pan))
            check(
                sid + " exact original Nanomix methylation-count parity",
                np.array_equal(mm, om) and np.array_equal(nn, on),
            )
        fit = load_json(folder / "nanomix_pan39.json")["fit"]
        mod.native_parity(A, mm, nn, fit["fractions"])
        check(sid + " native Nanomix likelihood parity", True)
        gate = POLICY["main_figure_gate"]
        sr = summary[sid]
        fail = []
        for field, key, minimum in [
            ("informative_reads", "min_informative_reads", True),
            ("observed_features", "min_covered_regions", True),
            ("confident_CpG_calls", "min_confident_CpG_calls", True),
            ("observed_feature_fraction", "min_observed_feature_fraction", True),
            ("maximum_CI_width", "max_marginal_CI_width", False),
            ("maximum_fold_range", "max_fold_range", False),
            ("half_read_median_TV", "max_half_read_median_TV", False),
            ("maximum_aggregation_shift", "max_aggregation_shift", False),
        ]:
            v = float(sr[field])
            limit = gate[key]
            if v < limit if minimum else v > limit:
                fail.append(key)
        check(
            sid + " predeclared criteria applied without relaxation",
            sr["detail_gate_failures"] == ";".join(fail)
            and (sr["technical_detail_gate_passed"] == "True") == (not fail),
        )
    check(
        "No sample promoted to unsupported fine composition",
        all(r["menet_detail_display_eligible"] == "False" for r in summary.values()),
    )
    check(
        "Reported coverage and fold findings match source",
        sum(float(r["observed_feature_fraction"]) < 0.5 for r in summary.values()) == 17
        and all(float(r["maximum_fold_range"]) > 0.2 for r in summary.values())
        and round(100 * float(summary["LocalLocal2a9e7f04d339fba9"]["maximum_fold_range"]), 1) == 61.8
        and round(100 * float(summary["LocalStudy6f449086d666035d"]["maximum_fold_range"]), 1) == 30.3,
    )
    choices = read_tsv(ROOT / "source_data/recommended_resolution.tsv")
    check(
        "Sparse library stays excluded from main composition",
        next(r for r in choices if r["sample"] == "LocalStudy82fd026e552a04d5")["primary_cohort_model"]
        == "Not displayed",
    )
    check(
        "CNS retains appropriate seven-type reference",
        all(
            r["primary_cohort_model"] == "Nanomix brain7"
            for r in choices
            if r["domain"] == "CNS" and r["sample"] != "LocalStudy82fd026e552a04d5"
        ),
    )
    count_parity = read_tsv(ROOT / "source_data/original_count_parity.tsv")
    check(
        "Twelve exact count parity records",
        len(count_parity) == 12
        and all(
            float(r["maximum_methylated_count_difference"])
            == float(r["maximum_total_count_difference"])
            == 0
            for r in count_parity
        ),
    )
    rp = read_tsv(ROOT / "source_data/nanomix_downsampling_parity.tsv")
    check(
        "Original Nanomix read subsets reproduced",
        len(rp) == 12
        and all(float(r["maximum_full_taxonomy_TV_difference"]) < 1e-7 for r in rp),
    )
    common = read_tsv(ROOT / "source_data/shared_lineage_downsampling.tsv")
    check(
        "Both methods have 12 complete shared-group stability curves",
        len(common) == 12 * 2 * 5
        and all(
            int(r["valid_replicates"])
            == (1 if float(r["retained_fraction"]) == 1 else 20)
            for r in common
        ),
    )
    for stage in [
        "extraction",
        "features",
        "predictions",
        "assessment",
        "shared_stability",
    ]:
        receipt = load_json(ROOT / "provenance" / f"{stage}.json")
        checked_stamp(receipt["script"])
        for item in (
            receipt.get("outputs", []) + receipt.get("inputs", [])
            if isinstance(receipt.get("inputs", []), list)
            else receipt.get("outputs", [])
        ):
            checked_stamp(item)
    log = (ROOT / "logs/scientific_tests.log").read_text()
    check("Six native feature/molecule tests passed", "\nOK\n" in log and "Ran 6 tests" in log)
    sources = []
    for stage in ["environment", "extraction", "features", "predictions", "assessment", "shared_stability"]:
        path = ROOT / "provenance" / (stage + ".json")
        sources.append(stamp(path))
        receipt = load_json(path)
        for key in ["inputs", "outputs", "publisher_files", "source_files"]:
            items = receipt.get(key, [])
            if isinstance(items, list):
                sources.extend(x for x in items if isinstance(x, dict) and "path" in x and "sha256" in x)
    unique = {x["path"]: x for x in sources}
    write_json(ROOT / "provenance/native_evidence_validation.json", dict(
        status="passed", completed_at=now(), script=stamp(__file__), checks=len(checks),
        results=checks, inputs=list(unique.values()), scientific_tests=6,
        scope="Original whole-library MEnet molecular evidence and native Nanomix parity; separate from new caller experiments",
        biological_accuracy_validated=False))
    print("PASS:", len(checks), "native MEnet/Nanomix evidence checks", flush=True)

if __name__ == "__main__":
    validate()
