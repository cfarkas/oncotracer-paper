"""Reuse the direct ONT calls and thresholds of the single-layer benchmark."""

from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import pysam
from tf_common import CACHE, META, PAPER


def read_one(job):
    sample, path = job
    hits = []
    chroms = {f"chr{i}": i for i in range(1, 23)}
    with pysam.VariantFile(path) as src:
        assert len(src.header.samples) == 1
        for site in src:
            if site.contig not in chroms or "PASS" not in site.filter or len(site.alleles) != 2:
                continue
            ref, alt = site.alleles
            if ref == alt or {ref, alt} - set("ACGT"):
                continue
            g = site.samples[0]
            dp, ad, gt, q = g.get("DP"), g.get("AD"), g.get("GT"), g.get("GQ")
            if (
                (q or 0) < 20
                or (dp or 0) < 3
                or not ad
                or len(ad) != 2
                or (ad[1] or 0) < 2
                or 1 not in (gt or ())
            ):
                continue
            hits.append(
                (sample, chroms[site.contig], site.start, ref, alt, dp, ad[0], ad[1], q, int(0 in gt))
            )
    print(sample, len(hits), flush=True)
    return pd.DataFrame(hits, columns="sample chrom pos ref alt dp ref_n alt_n gq het".split())


def main():
    libs = pd.read_table(PAPER / "Fig2/source_data/library_inventory.tsv").query(
        "library_id.str.startswith('ONT:')", engine="python"
    )
    jobs = libs.set_index("sample").loc[META["sample"], "germline_vcf"]
    with ProcessPoolExecutor(8) as pool:
        calls = pd.concat(pool.map(read_one, jobs.items()), ignore_index=True)
    expected = pd.read_table(
        PAPER / "analyses/single_layer_diagnosis/direct_substitution_counts.tsv"
    ).query("platform=='ONT' and policy=='low_depth'")
    counts = calls.groupby("sample").size()
    assert len(expected) == 16
    for row in expected.itertuples():
        assert counts[row.library_id[4:]] == row.observed_snvs
    calls.to_csv(CACHE / "direct.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
