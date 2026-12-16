#!/usr/bin/env python3
"""Audit the collected studies and prepare a new, isolated blood-reference experiment."""
import argparse, concurrent.futures, gzip, importlib.util, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver
from expanded_common import *

sys.path.insert(0, str(ROOT / "scripts"))
from common import REFERENCE

def load_bigwig():
    try:
        import pyBigWig
        return pyBigWig
    except ImportError:
        path = os.environ.get("FIG4_PYBIGWIG_LIBRARY")
        if not path:
            raise RuntimeError("Install pyBigWig, or set FIG4_PYBIGWIG_LIBRARY to its compatible extension.")
        spec = importlib.util.spec_from_file_location("pyBigWig", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

def region_lookup():
    regions = read_tsv(PAPER / "Supp3/inputs/menet_regions.tsv")
    assert len(regions) == 70339
    lookup = {(r["chrom"], int(r["start"]) // 1000): i for i, r in enumerate(regions)}
    return regions, lookup

def identify_salas(row):
    annotation = json.loads(row["annotations"])
    desc = annotation.get("description", [])
    explicit = {
        "Baso": ("Granulocyte", "Basophil"), "Bas": ("Granulocyte", "Basophil"), "Eos": ("Granulocyte", "Eosinophil"),
        "Bmem": ("B cell", "Memory B cell"), "Bnv": ("B cell", "Naive B cell"),
        "CD4mem": ("CD4 T cell", "Memory CD4 T cell"),
        "CD4nv": ("CD4 T cell", "Naive CD4 T cell"),
        "CD8mem": ("CD8 T cell", "Memory CD8 T cell"),
        "CD8nv": ("CD8 T cell", "Naive CD8 T cell"),
        "Treg": ("CD4 T cell", "Regulatory T cell"),
        "Mono": ("Monocyte", "Monocyte"), "NK": ("NK cell", "NK cell"),
        "Neu": ("Granulocyte", "Neutrophil"),
    }
    for label in desc:
        if label in explicit:
            return explicit[label], "GEO description: " + label
    return None, ""

def curate():
    update_status("auditing_references")
    with catalog() as conn:
        files = [dict(r) for r in conn.execute(
            "SELECT * FROM files WHERE status IN ('downloaded','archived','reused_existing')")]
    records, selected, mixtures = [], set(), []
    # Existing pilot's actual donor IDs were resolved from publisher Table S1.
    frozen = json.loads((ROOT / "blood_menet/provenance/preparation.json").read_text())
    refpath = ROOT / "blood_menet/inputs/reference_donors.npz"
    frozen_input = next(r for r in frozen["outputs"] if Path(r["path"]).name == refpath.name)
    assert sha(refpath) == frozen_input["sha256"]
    z = np.load(refpath)
    for i, (cell, donor, fold) in enumerate(zip(z["cell_type"], z["donor"], z["fold"])):
        broad, fine = FARLIK[str(cell)]
        records.append(dict(id=f"Farlik_{donor}_{cell}", study="GSE87196", kind="frozen_farlik",
            source=str(refpath), sha256=frozen_input["sha256"], matrix_row=i,
            broad=broad, fine=fine, donor=str(donor), group="Farlik:" + str(donor),
            donor_status="publisher-resolved donor", fold=int(fold),
            label_evidence="Publisher Table S1 and sorted population", purity="not separately quantified",
            source_sample=str(cell), units="pooled methylated/total calls within donor and cell state"))
    for row in files:
        if row["accession"] == "GSE87196":
            selected.add(row["url"])  # audit below distinguishes only frozen pilot accessions
        if row["accession"] == "GSE186458" and row["destination"].endswith(".hg38.bigwig"):
            fields = characteristics(row)
            label = fields.get("cell type", "")
            if label not in LOYFER:
                continue
            broad, fine = LOYFER[label]
            records.append(dict(id=row["sample"], study=row["accession"], kind="loyfer_bigwig",
                source=row["destination"], sha256=row["sha256"], matrix_row=-1,
                broad=broad, fine=fine, donor="", group="GSE186458:unresolved_donors",
                donor_status="unresolved; entire study kept in one validation block", fold=1,
                label_evidence="GEO cell type: " + label, purity="published sorted population",
                source_sample=row["title"], units="unweighted mean of reported CpG dyad beta values"))
            selected.add(row["url"])
    samples = {r["sample"]: r for r in files if r["accession"] == "GSE167998" and r["sample"].startswith("GSM")}
    matrix = next(r for r in files if r["accession"] == "GSE167998" and
                  r["destination"].endswith("_matrix_processed.txt.gz"))
    for sid, row in sorted(samples.items()):
        fields = characteristics(row)
        labels, evidence = identify_salas(row)
        basename = fields.get("basename", "").replace("\\", "/").rsplit("/", 1)[-1]
        if row["title"].lower().startswith("mem mix"):
            values = [float(fields[k]) for k in ("bcell", "cd4t", "cd8t", "nk", "mono", "gran")]
            assert abs(sum(values) - 1) < .005, (sid, values)
            mixtures.append(dict(id=sid, basename=basename, title=row["title"],
                truth=json.dumps(dict(zip(["B cell", "CD4 T cell", "CD8 T cell",
                                           "NK cell", "Monocyte", "Granulocyte"], values))),
                evaluation="laboratory mixture; donor independence from sorted reference is not established"))
            continue
        if labels is None or fields.get("exclude", "").lower() == "yes" or fields.get("exclude2", "").lower() == "yes":
            continue
        purity = float(fields["purity"]) if fields.get("purity", "NA") != "NA" else None
        if purity is not None and purity < 80:
            continue
        broad, fine = labels
        records.append(dict(id=sid, study="GSE167998", kind="salas_array",
            source=matrix["destination"], sha256=matrix["sha256"], matrix_row=-1,
            broad=broad, fine=fine, donor="", group="GSE167998:unresolved_donors",
            donor_status="unresolved; entire study kept in one validation block", fold=0,
            label_evidence=evidence, purity=purity if purity is not None else "not reported",
            source_sample=basename, units="mean of passing array-probe beta values; no invented read counts"))
    selected.add(matrix["url"])
    write_tsv(BASE / "inputs/reference_profiles.tsv", records)
    write_tsv(BASE / "inputs/laboratory_mixtures.tsv", mixtures)
    pilot_ids = {r["id"] for r in read_tsv(ROOT / "blood_menet/inputs/reference_profiles.tsv")}
    rows = []
    for row in files:
        name = Path(row["destination"]).name
        if row["accession"] == "GSE87196" and row["sample"] in pilot_ids:
            decision, reason = "represented_by_frozen_donor_cache", "Actual donor identities already audited"
        elif row["url"] in selected and row["accession"] != "GSE87196":
            decision, reason = "selected_input", "Explicit label and coordinate adapter"
        elif row["accession"] == "GSE341094":
            decision, reason = "not_admitted", "Per-cell subtype labels not present in collected GEO annotations; whole-blood labels are not cell-type truth"
        elif row["accession"] == "GSE303678":
            decision, reason = "pending_single_cell_adapter", "Published PBMC barcode labels available; one donor and labels derived from methylation"
        elif re.search(r"contact|hic|DMR-|dMML|JSD|NME|MSI|MeDIP|MethylCap|GpC", name, re.I):
            decision, reason = "not_admitted", "Companion or contrast/enrichment signal; not direct CpG methylation fractions"
        else:
            decision, reason = "not_admitted", "No audited pure-cell label, donor/block and coordinate/assay adapter for this version"
        rows.append(dict(series=row["accession"], sample=row["sample"], filename=name,
                        decision=decision, reason=reason, sha256=row["sha256"]))
    write_tsv(BASE / "source_data/collection_admission.tsv", rows)
    summary = dict(completed_at=now(), retrieved_files=len(files),
        contributing_series=len({r["accession"] for r in files}), reference_profiles=len(records),
        reference_profile_counts={s: sum(r["study"] == s for r in records) for s in sorted({r["study"] for r in records})},
        known_independent_donors=len({r["donor"] for r in records if r["donor"]}),
        unresolved_donor_studies=["GSE167998", "GSE186458"],
        leakage_control="Unknown donor studies are indivisible validation blocks; sample IDs are not assumed to be donors.",
        laboratory_mixtures=len(mixtures), scripts=[stamp(__file__), stamp(Path(__file__).with_name("expanded_common.py"))])
    write_json(BASE / "provenance/admission.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return records

def profile_cache(row, regions):
    output = BASE / "cache" / (row["id"] + ".npz")
    receipt = output.with_suffix(".json")
    inputs = dict(source_sha256=row["sha256"], regions=sha(PAPER / "Supp3/inputs/menet_regions.tsv"),
                  code=sha(__file__), kind=row["kind"])
    if output.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old["inputs"] == inputs and sha(output) == old["output"]["sha256"]:
            return str(output)
    if sha(row["source"]) != row["sha256"]:
        raise ValueError("Source checksum mismatch: " + row["source"])
    bigwig = load_bigwig()
    beta = np.full(len(regions), np.nan, np.float32)
    observations = np.zeros(len(regions), np.int32)
    with bigwig.open(row["source"]) as handle:
        assert handle.chroms()["chr1"] == 248956422, "Expected hg38"
        for i, region in enumerate(regions):
            start, end = int(region["start"]), int(region["end"])
            intervals = handle.intervals(region["chrom"], start, end)
            if not intervals:
                continue
            # wgbstools --keep_na encodes uncovered CpGs as -1 (beta2bw.py).
            values = [v for a, b, v in intervals if start <= a and b <= end and b - a == 2
                      and v != -1 and np.isfinite(v)]
            if values:
                if not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
                    raise ValueError("Invalid CpG beta value")
                beta[i] = np.mean(values)
                observations[i] = len(values)
    np.savez_compressed(output, beta=beta, observations=observations)
    write_json(receipt, dict(inputs=inputs, output=stamp(output), observed_regions=int(np.isfinite(beta).sum()),
                             units=row["units"], completed_at=now()))
    print("Prepared", row["id"], int(np.isfinite(beta).sum()), "regions", flush=True)
    return str(output)

def array_coordinates(regions, lookup):
    out = BASE / "cache/epic_feature_map.npz"
    receipt = out.with_suffix(".json")
    source = ROOT / "raw_data/methylome_atlases/coordinates/EPIC_hg19_Locations.rda"
    chain = ROOT / "inputs/references/hg19ToHg38.over.chain.gz"
    inputs = dict(source=stamp(source), chain=stamp(chain), features=sha(PAPER / "Supp3/inputs/menet_regions.tsv"),
                  code=sha(__file__))
    if out.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old["inputs"] == inputs and sha(out) == old["output"]["sha256"]:
            return dict(zip(*[np.load(out)[k] for k in ("probe", "feature")]))
    tsv = BASE / "cache/epic_coordinates_hg19.tsv"
    command = 'a<-commandArgs(TRUE); e<-new.env(); load(a[1],e); x<-as.data.frame(e$Locations); write.table(data.frame(probe=rownames(x),x),a[2],sep="\\t",row.names=FALSE,quote=FALSE)'
    subprocess.run(["/usr/bin/Rscript", "-e", command, str(source), str(tsv)], check=True)
    frame = pd.read_csv(tsv, sep="\t")
    lift = LiftOver(str(chain))
    mapping = {}
    sequence = {}
    with pysam.FastaFile(str(REFERENCE)) as fa:
        for chrom, group in frame.groupby("chr", sort=False):
            if chrom not in {f"chr{i}" for i in range(1, 23)}:
                continue
            for row in group.itertuples(index=False):
                hits = lift.convert_coordinate(chrom, int(row.pos) - 1)
                if len(hits or []) != 1:
                    continue
                ch, pos, strand, score = hits[0]
                pos = int(pos)
                if ch != chrom:
                    continue
                index = lookup.get((ch, pos // 1000))
                if index is None:
                    continue
                if ch not in sequence:
                    sequence[ch] = fa.fetch(ch).upper()
                seq = sequence[ch]
                if seq[pos:pos+2] == "CG":
                    anchor = pos
                elif pos > 0 and seq[pos-1:pos+1] == "CG":
                    anchor = pos - 1
                else:
                    continue
                if anchor // 1000 != (anchor + 1) // 1000:
                    continue
                index = lookup.get((ch, anchor // 1000))
                if index is not None:
                    mapping[str(row.probe)] = index
    np.savez_compressed(out, probe=np.array(list(mapping)), feature=np.array(list(mapping.values())))
    write_json(receipt, dict(inputs=inputs, output=stamp(out), mapped_probes=len(mapping),
        coordinate_policy="Unique hg19 to hg38 mapping, autosomes only, reference-confirmed CpG anchor; whole dyad inside 1-kb feature"))
    return mapping

def prepare_arrays(records, regions, lookup):
    rows = [r for r in records if r["kind"] == "salas_array"]
    mixtures = read_tsv(BASE / "inputs/laboratory_mixtures.tsv")
    output = BASE / "cache/salas_array.npz"
    receipt = output.with_suffix(".json")
    source = Path(rows[0]["source"])
    ids = [r["source_sample"] for r in rows] + [r["basename"] for r in mixtures]
    inputs = dict(source_sha256=rows[0]["sha256"], ids=ids, features=sha(PAPER / "Supp3/inputs/menet_regions.tsv"), code=sha(__file__))
    if output.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old["inputs"] == inputs and sha(output) == old["output"]["sha256"]:
            return
    if sha(source) != rows[0]["sha256"]:
        raise ValueError("Changed array matrix")
    mapping = array_coordinates(regions, lookup)
    sums = np.zeros((len(ids), len(regions)), np.float64)
    counts = np.zeros_like(sums, np.int32)
    columns = ["ID_REF"] + [x for sid in ids for x in (sid, sid + " Detection Pval")]
    for frame in pd.read_csv(source, sep="\t", usecols=columns, chunksize=20000):
        ix = frame.ID_REF.map(mapping)
        keep = ix.notna().to_numpy()
        target = ix[keep].to_numpy(dtype=int)
        for i, sid in enumerate(ids):
            beta = frame.loc[keep, sid].to_numpy(float)
            pval = frame.loc[keep, sid + " Detection Pval"].to_numpy(float)
            valid = np.isfinite(beta) & (beta >= 0) & (beta <= 1) & np.isfinite(pval) & (pval < .05)
            np.add.at(sums[i], target[valid], beta[valid])
            np.add.at(counts[i], target[valid], 1)
    beta = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0).astype(np.float32)
    np.savez_compressed(output, beta=beta, observations=counts, ids=np.array(ids))
    write_json(receipt, dict(inputs=inputs, output=stamp(output), completed_at=now(),
        detection_p_threshold=.05, counts_are_probes_not_sequencing_reads=True))
    print("Prepared", len(rows), "array references and", len(mixtures), "laboratory mixtures", flush=True)

def assemble(records, regions):
    matrices, observations = [], []
    with np.load(ROOT / "blood_menet/inputs/reference_donors.npz") as handle:
        farlik = {key: handle[key] for key in ("beta", "total")}
    with np.load(BASE / "cache/salas_array.npz") as handle:
        arrays = {key: handle[key] for key in handle.files}
    for row in records:
        if row["kind"] == "frozen_farlik":
            i = row["matrix_row"]
            beta, obs = farlik["beta"][i], farlik["total"][i]
        elif row["kind"] == "salas_array":
            i = list(arrays["ids"]).index(row["source_sample"])
            beta, obs = arrays["beta"][i], arrays["observations"][i]
        else:
            cache = np.load(BASE / "cache" / (row["id"] + ".npz"))
            beta, obs = cache["beta"], cache["observations"]
        assert beta.shape == (len(regions),)
        assert np.all((np.isnan(beta)) | ((beta >= 0) & (beta <= 1)))
        matrices.append(beta)
        observations.append(obs)
    np.savez_compressed(BASE / "inputs/references.npz", beta=np.stack(matrices).astype(np.float32),
        observations=np.stack(observations).astype(np.float32), ids=np.array([r["id"] for r in records]),
        broad=np.array([r["broad"] for r in records]), fine=np.array([r["fine"] for r in records]),
        group=np.array([r["group"] for r in records]), study=np.array([r["study"] for r in records]),
        fold=np.array([r["fold"] for r in records]), features=np.array([r["feature_id"] for r in regions]))
    mix = read_tsv(BASE / "inputs/laboratory_mixtures.tsv")
    np.savez_compressed(BASE / "inputs/laboratory_mixtures.npz",
        beta=arrays["beta"][-len(mix):], observations=arrays["observations"][-len(mix):],
        ids=np.array([r["id"] for r in mix]))
    patient_path = ROOT / "blood_menet/inputs/patients.npz"
    prep = json.loads((ROOT / "blood_menet/provenance/preparation.json").read_text())
    item = next(r for r in prep["outputs"] if Path(r["path"]).name == patient_path.name)
    assert sha(patient_path) == item["sha256"], "Changed accepted patient features"
    import shutil
    shutil.copy2(patient_path, BASE / "inputs/patients.npz")
    classes = {task: sorted({r[task] for r in records if r[task]}) for task in ("broad", "fine")}
    summary = dict(status="complete", completed_at=now(), profiles=len(records), classes=classes,
        n_classes={k: len(v) for k, v in classes.items()}, candidate_regions=len(regions),
        patient_labels_used=False, pretrained_weights_used=False,
        known_donors=37, unresolved_donor_studies=["GSE167998", "GSE186458"],
        validation="Farlik donor blocks and indivisible new-study blocks; unrepresented held-out classes counted as unevaluable",
        limitations=[
            "Only explicitly admitted sources enter this version; the full 1.16 TB collection is not treated as labeled training data.",
            "Published MEnet candidate regions are fixed external features, not newly discovered without prior study exposure.",
            "Sorted references are not perfectly pure; array versus sequencing region averages differ.",
            "Normal-reference allocations are not leukemia blast fractions or validated absolute cell percentages.",
            "The Amethyst PBMC resource requires a separate barcode/count adapter; unlabelled whole-blood single cells are not ground truth."
        ],
        inputs=[stamp(BASE / "inputs/reference_profiles.tsv"), stamp(PAPER / "Supp3/inputs/menet_regions.tsv"),
                stamp(BASE / "provenance/admission.json"), stamp(patient_path)],
        outputs=[stamp(BASE / "inputs" / name) for name in
                 ("references.npz", "patients.npz", "laboratory_mixtures.npz")],
        scripts=[stamp(__file__), stamp(Path(__file__).with_name("expanded_common.py"))])
    write_json(BASE / "provenance/preparation.json", summary)
    update_status("prepared", profiles=len(records), classes=classes)
    print("Expanded references prepared", summary["n_classes"], flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for folder in ("inputs", "source_data", "cache", "models", "logs", "provenance"):
        (BASE / folder).mkdir(parents=True, exist_ok=True)
    records = curate()
    if args.audit_only:
        return
    regions, lookup = region_lookup()
    update_status("preparing_sorted_references", profiles=len(records), workers=args.workers)
    jobs = [r for r in records if r["kind"] == "loyfer_bigwig"]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(profile_cache, row, regions) for row in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    update_status("preparing_array_references")
    prepare_arrays(records, regions, lookup)
    assemble(records, regions)

if __name__ == "__main__":
    main()
