"""Summarize observed native/ReQuant calls; no imputed-site or truth claims.

These counts apply to matched pilot reads before cross-caller reference/baseQ
harmonization. Multiple CpGs in a group share a likelihood. Libraries are the
reporting unit; paired aliquots are not treated as independent patients.
"""
import csv
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]


def load_tsv(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main():
    summary, paired, excluded = [], [], []
    inventory = load_tsv(ROOT.parent / "source_data/library_inventory.tsv")
    for info in inventory:
        sample = info["sample"]
        folder = ROOT / "pilot" / sample
        status = folder / "requant/run_status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "complete":
            excluded.append(dict(sample=sample, reason="comparison not complete"))
            continue
        ledger = json.loads(status.read_text())
        preparation = json.loads((folder / "preparation.json").read_text())["summary"]
        request = json.loads((folder / "requant/request.json").read_text())
        threshold = request["parameters"]["llr_threshold"]
        arm_data = {}
        for arm in ["native_f5c", "requant_replaced"]:
            groups = load_tsv(folder / "requant" / (arm + ".read_groups.tsv"))
            sites = load_tsv(folder / "requant" / (arm + ".site_frequency.tsv"))
            keys = {}
            for row in groups:
                key = tuple(row[k] for k in ["chromosome", "strand", "start", "end", "read_name"])
                llr = float(row["log_lik_ratio"])
                if key in keys or not math.isfinite(llr):
                    raise ValueError("Duplicated group key or nonfinite LLR")
                keys[key] = llr
            confident = {k: v for k, v in keys.items() if abs(v) >= threshold}
            site_set = {(r["chromosome"], int(r["start"])) for r in sites}
            if len(site_set) != len(sites):
                raise ValueError("Duplicate split-site frequency row")
            log = (folder / "requant" / (arm + "_call.log")).read_text()
            matches = re.findall(r"total entries: (\d+), qc fail: (\d+), could not calibrate: (\d+), no alignment: (\d+), bad reads: (\d+)", log)
            qc = [int(x) for x in matches[-1]] if matches else [None] * 5
            seconds = next(r["seconds"] for r in ledger["stages"] if r["name"] == arm + "_call" and r["returncode"] == 0)
            row = dict(sample=sample, domain=info["domain"], arm=arm, selected_signal_reads=preparation["matched_signal_reads"], evaluated_read_groups=len(groups), reads_with_evaluated_group=len({r["read_name"] for r in groups}), evaluated_CpG_read_observations=sum(int(r["num_motifs"]) for r in groups), confident_groups=len(confident), confident_group_fraction=len(confident) / len(groups) if groups else None, confident_distinct_CpG_coordinates=len(sites), confident_CpG_read_observations=sum(int(r["called_sites"]) for r in sites), confident_modified_CpG_read_observations=sum(int(r["called_sites_methylated"]) for r in sites), median_absolute_group_LLR=statistics.median(abs(x) for x in keys.values()) if keys else None, total_caller_entries=qc[0], qc_failed=qc[1], failed_calibration=qc[2], failed_alignment=qc[3], bad_reads=qc[4], caller_seconds=seconds, absolute_LLR_threshold=threshold, genomic_CpG_imputation=False, read_truth_available=False)
            summary.append(row)
            arm_data[arm] = dict(all_groups=keys, confident=confident, sites=site_set, summary=row)
        native, adjusted = arm_data["native_f5c"], arm_data["requant_replaced"]
        shared_groups = set(native["confident"]) & set(adjusted["confident"])
        pair = dict(sample=sample, domain=info["domain"], selected_signal_reads=preparation["matched_signal_reads"], native_distinct_confident_CpGs=len(native["sites"]), requant_distinct_confident_CpGs=len(adjusted["sites"]), difference_distinct_confident_CpGs=len(adjusted["sites"]) - len(native["sites"]), relative_difference_pct=100 * (len(adjusted["sites"]) / len(native["sites"]) - 1) if native["sites"] else None, shared_confident_CpG_coordinates=len(native["sites"] & adjusted["sites"]), requant_only_confident_CpG_coordinates=len(adjusted["sites"] - native["sites"]), native_only_confident_CpG_coordinates=len(native["sites"] - adjusted["sites"]), identical_evaluated_group_keys=set(native["all_groups"]) == set(adjusted["all_groups"]), shared_confident_read_groups=len(shared_groups), shared_confident_group_sign_agreement=sum((native["confident"][k] > 0) == (adjusted["confident"][k] > 0) for k in shared_groups) / len(shared_groups) if shared_groups else None, calibrated_accuracy_established=False)
        paired.append(pair)
    out = ROOT / "source_data"
    write_tsv(out / "requant_pilot_summary.tsv", summary)
    write_tsv(out / "requant_pilot_pairs.tsv", paired)
    (out / "requant_summary_status.json").write_text(json.dumps(dict(completed_libraries=len(paired), expected_libraries=len(inventory), excluded=excluded, semantics="Observed calls on selected chr20/21 reads; before cross-caller baseQ/reference harmonization. Group expansion does not create independent likelihoods. Coverage difference is not accuracy.", patient_independence="LocalStudy64b2f616913a1491 and LocalStudyedcb7f25ddedac4a are paired aliquots; no independent-patient p-values computed here."), indent=2) + "\n")
    print(json.dumps(dict(completed_libraries=len(paired), expected_libraries=len(inventory), median_relative_CpG_recovery_change_pct=statistics.median(r["relative_difference_pct"] for r in paired if r["relative_difference_pct"] is not None) if paired else None, improved_libraries=sum(r["difference_distinct_confident_CpGs"] > 0 for r in paired), decreased_libraries=sum(r["difference_distinct_confident_CpGs"] < 0 for r in paired)), indent=2))


if __name__ == "__main__":
    main()
