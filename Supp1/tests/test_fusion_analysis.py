"""Synthetic BAM tests. No study reads are used or modified."""
from pathlib import Path
import collections
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import pysam

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fusion_analysis as fa


def alignment(name, chrom=0, start=1000, cigar="50M50S", flag=0, sa="chr2,1001,+,50S50M,60,0;", mq=60, rg="lib"):
    read = pysam.AlignedSegment()
    read.query_name = name
    read.reference_id = chrom
    read.reference_start = start
    read.flag = flag
    read.mapping_quality = mq
    read.cigarstring = cigar
    length = sum(n for n, op in [(int(n), op) for n, op in fa.CIGAR.findall(cigar)] if op in "MIS=X")
    read.query_sequence = "A" * length
    read.query_qualities = pysam.qualitystring_to_array("I" * length)
    read.set_tag("NM", 0)
    read.set_tag("RG", rg)
    if sa is not None: read.set_tag("SA", sa)
    return read


def write_bam(path, reads, *, chrom_prefix="chr"):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": chrom_prefix + c, "LN": fa.HG38[c]} for c in ("1", "2", "3")],
              "RG": [{"ID": "lib", "SM": "synthetic"}]}
    with pysam.AlignmentFile(str(path), "wb", header=header) as bam:
        for read in sorted(reads, key=lambda r: (r.reference_id, r.reference_start)):
            bam.write(read)
    pysam.index(str(path))
    os.utime(path, (1000, 1000)); os.utime(str(path) + ".bai", (1001, 1001))
    return path


def write_gtf(path):
    path.write_text('chr1\ttest\tgene\t101\t5000\t.\t+\t.\tgene_id "A"; gene_name "GENEA";\n'
                    'chr2\ttest\tgene\t101\t5000\t.\t-\t.\tgene_id "B"; gene_name "GENEB";\n'
                    'chr3\ttest\tgene\t101\t5000\t.\t+\t.\tgene_id "C"; gene_name "GENEC";\n'
                    'chr1\ttest\tgene\t20001\t30000\t.\t+\t.\tgene_id "D"; gene_name "GENED";\n')
    return path


def read_csv(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fusion-test-")
        self.root = Path(self.temp.name)
        self.annotation = write_gtf(self.root / "genes.gtf")

    def tearDown(self):
        self.temp.cleanup()

    def execute(self, libraries, extra=()):
        manifest = self.root / "samples.csv"
        fa.write_csv(manifest, ["collection", "sample", "bam", "specimen_id", "role"], libraries)
        out = self.root / "output"
        command = [sys.executable, "-B", str(ROOT / "fusion_analysis.py"), "--paper", str(self.root),
                   "--manifest", str(manifest), "--annotation", str(self.annotation), "--annotation-format", "gtf",
                   "--outdir", str(out), "--stable-seconds", "0", "--no-progress", *extra]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertIn(run.returncode, (0, 2), run.stdout + run.stderr)
        return run, out / "latest"

    def lib(self, sample, reads, collection="FFPE", specimen="", role="tumor"):
        path = write_bam(self.root / (sample + ".bam"), reads)
        return dict(collection=collection, sample=sample, bam=str(path), specimen_id=specimen, role=role)

    def test_explicit_bam_folders_run_independently_without_raw_reads_or_fasta(self):
        for collection in fa.COLLECTIONS:
            with self.subTest(collection=collection):
                folder = self.root / collection / "bams"
                suffix = ".sorted.bam" if collection == "ONT" else "_markdup.bam"
                reads = [alignment("r1", cigar="100M100S", sa="chr2,1001,+,100S100M,60,0;"),
                         alignment("r2", cigar="100M100S", sa="chr2,1001,+,100S100M,60,0;")]
                write_bam(folder / ("SAMPLE" + suffix), reads)
                # A nested duplicate is intentionally excluded from discovery.
                write_bam(folder / "old" / ("SAMPLE" + suffix), reads)
                out = self.root / collection / "reports"
                command = [sys.executable, "-B", str(ROOT / "fusion_analysis.py"), "--paper", str(self.root),
                           "--bam-folder", str(folder), "--collection", collection,
                           "--annotation", str(self.annotation), "--annotation-format", "gtf",
                           "--outdir", str(out), "--stable-seconds", "0", "--no-progress"]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                inventory = read_csv(out / "latest/sample_inventory.csv")
                self.assertEqual([(r["collection"], r["sample"]) for r in inventory], [(collection, "SAMPLE")])
                self.assertEqual(read_csv(out / "latest/recurrent_fusion_candidates.csv")[0]["split_supported_libraries"], "1")

    def test_folder_keeps_incomplete_bam_visible(self):
        bam = write_bam(self.root / "bams/SAMPLE_markdup.bam", [alignment("r")])
        Path(str(bam) + ".bai").unlink()
        rows = fa.discover(self.root, None, False, bam.parent, "FFPE")
        self.assertEqual(fa.readiness(rows[0], 0)["status"], "pending_index")

    def test_folder_preserves_checkpoint_requirement_after_project_rename(self):
        bam = write_bam(self.root / "renamed/results/01_samurai_ont/bam/SAMPLE.sorted.bam", [alignment("r")])
        rows = fa.discover(self.root, None, False, bam.parent, "ONT")
        self.assertEqual(rows[0]["bam_source"], "oncotracer_completed_stage")
        self.assertEqual(fa.readiness(rows[0], 0)["status"], "pending_checkpoint")

    def test_bam_folder_requires_collection_and_separate_output(self):
        folder = self.root / "bams"; folder.mkdir()
        for extra in (["--bam-folder", str(folder)], ["--collection", "ONT"],
                      ["--bam-folder", str(folder), "--collection", "ONT", "--outdir", str(folder / "reports")]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                fa.main(["--paper", str(self.root), "--annotation", str(self.annotation), *extra])

    def test_full_tables_all_platforms_recurrence_and_specimen_dedup(self):
        libraries = [self.lib("FF1", [alignment("ff1"), alignment("ff2")], "FFPE", "SPEC1"),
                     self.lib("IL1", [alignment("il1"), alignment("il2")], "Illumina_fresh", "SPEC1", "control"),
                     self.lib("ON1", [alignment("on1", cigar="100M100S", sa="chr2,1001,+,100S100M,60,0;"),
                                      alignment("on2", cigar="100M100S", sa="chr2,1001,+,100S100M,60,0;")], "ONT", "SPEC2")]
        run, out = self.execute(libraries)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = read_csv(out / "recurrent_fusion_candidates.csv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["split_supported_libraries"], "3")
        self.assertEqual(rows[0]["known_specimens_with_split_support"], "2")
        self.assertEqual(rows[0]["split_supported_control_libraries"], "1")
        self.assertEqual(rows[0]["unique_templates"], "6")
        self.assertEqual(len(read_csv(out / "fusion_evidence_complete.csv")), 6)
        self.assertTrue(json.loads((out / "run_manifest.json").read_text())["cohort_complete"])

    def test_secondary_supplementary_duplicate_and_low_quality_not_support(self):
        reads = [alignment("good"), alignment("good", flag=2048), alignment("secondary", flag=256),
                 alignment("duplicate", flag=1024), alignment("qcfail", flag=512), alignment("low", mq=0),
                 alignment("unknown", mq=255), alignment("low_sa", sa="chr2,1001,+,50S50M,0,0;")]
        run, out = self.execute([self.lib("X", reads)])
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv"), [])
        rows = read_csv(out / "fusion_evidence_complete.csv")
        self.assertEqual([r["read_name"] for r in rows], ["good"])

    def test_mates_of_one_template_do_not_count_as_two_split_reads(self):
        reads = [alignment("same", flag=65), alignment("same", flag=129)]
        _, out = self.execute([self.lib("X", reads)])
        events = read_csv(out / "sample_fusion_candidates.csv")
        self.assertEqual(events[0]["unique_templates"], "1")
        self.assertEqual(events[0]["split_templates"], "1")
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv"), [])

    def test_hard_clipping_and_reverse_coordinates(self):
        a = fa.segment("chr1", 1000, "-", "100H100M", 60)
        b = fa.segment("chr2", 2000, "-", "100M100H", 60)
        self.assertEqual((a.qstart, a.qend, b.qstart, b.qend), (0, 100, 100, 200))
        self.assertEqual(fa.breakend(a, True), (1000, "left"))
        self.assertEqual(fa.breakend(b, False), (2099, "right"))
        reads = [alignment("r1", flag=16, cigar="50S50M", sa="chr2,1001,-,50M50S,60,0;"),
                 alignment("r2", flag=16, cigar="50S50M", sa="chr2,1001,-,50M50S,60,0;")]
        _, out = self.execute([self.lib("X", reads)])
        evidence = read_csv(out / "fusion_evidence_complete.csv")[0]
        self.assertEqual((evidence["breakend_a_1based"], evidence["side_a"], evidence["breakend_b_1based"], evidence["side_b"]),
                         ("1001", "left", "1050", "right"))

    def test_only_adjacent_query_segments_and_no_bridge_over_low_quality(self):
        read = alignment("three", chrom=1, cigar="100S100M100S", sa="chr1,1001,+,100M200S,60,0;chr3,1001,+,200S100M,60,0;")
        bam = write_bam(self.root / "segments.bam", [read])
        args = fa.parser().parse_args([])
        with pysam.AlignmentFile(bam) as handle:
            observed = list(fa.split_junctions(next(handle), args, collections.Counter()))
        self.assertEqual([(a.chrom, b.chrom) for a, b, _ in observed], [("1", "2"), ("2", "3")])
        reads = [alignment("badmiddle", cigar="100M200S", sa="chr2,1001,+,100S100M100S,0,0;chr3,1001,+,200S100M,60,0;")]
        _, out = self.execute([self.lib("X", reads, "ONT")])
        self.assertEqual(read_csv(out / "fusion_evidence_complete.csv"), [])

    def test_malformed_sa_does_not_construct_false_junction(self):
        _, out = self.execute([self.lib("X", [alignment("bad", sa="chr2,1001,+,50S50M,60,0;malformed;")])])
        self.assertEqual(read_csv(out / "fusion_evidence_complete.csv"), [])
        self.assertEqual(read_csv(out / "sample_status.csv")[0]["malformed_sa_segments"], "1")

    def test_pair_support_requires_both_quality_mates_and_remains_pair_only(self):
        reads = []
        for name in ("p1", "p2", "p3"):
            a = alignment(name, cigar="100M", flag=65, sa=None)
            b = alignment(name, chrom=1, cigar="100M", flag=145, sa=None)
            a.next_reference_id = 1; a.next_reference_start = 1000
            b.next_reference_id = 0; b.next_reference_start = 1000
            reads += [a, b]
        missing = alignment("missing", cigar="100M", flag=65, sa=None)
        missing.next_reference_id = 1; missing.next_reference_start = 1000
        reads += [missing]
        _, out = self.execute([self.lib("X", reads)])
        rows = read_csv(out / "sample_fusion_candidates.csv")
        self.assertEqual(rows[0]["discordant_pair_templates"], "3")
        self.assertEqual(rows[0]["support_class"], "discordant_pairs_only")
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv"), [])
        self.assertEqual(len(read_csv(out / "fusion_evidence_complete.csv")), 3)

    def test_large_cigar_deletion_is_captured_on_both_strands(self):
        reads = [alignment("d1", cigar="100M20000D100M", sa=None),
                 alignment("d2", cigar="100M20000D100M", sa=None, flag=16)]
        _, out = self.execute([self.lib("X", reads, "ONT")])
        evidence = read_csv(out / "fusion_evidence_complete.csv")
        self.assertEqual(len(evidence), 2)
        self.assertTrue(all(r["junction_source"] == "large_cigar_deletion" for r in evidence))
        self.assertTrue(all((r["breakend_a_1based"], r["breakend_b_1based"]) == ("1100", "21101") for r in evidence))
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv")[0]["split_templates"], "2")

    def test_large_deletion_hard_clipping_and_insertions(self):
        read = alignment("hard", cigar="20H20S100M10I20000D100M30S", sa=None, flag=16)
        bam = write_bam(self.root / "hard.bam", [read])
        with pysam.AlignmentFile(bam) as handle:
            pairs = list(fa.deletion_junctions(next(handle), fa.parser().parse_args([])))
        a, b, gap = pairs[0]
        self.assertEqual(gap, 0)
        self.assertEqual((a.qstart, a.qend, b.qstart, b.qend, a.qlength), (30, 130, 130, 240, 280))

    def test_nearby_genes_and_normal_pairs_not_fusions(self):
        # Same chromosome, same gene and short reference displacement.
        reads = [alignment("near", sa="chr1,2001,+,50S50M,60,0;"), alignment("normal", cigar="100M", flag=99, sa=None)]
        _, out = self.execute([self.lib("X", reads)])
        self.assertEqual(read_csv(out / "fusion_evidence_complete.csv"), [])

    def test_partial_bam_and_absent_bam_are_not_negative_screens(self):
        good = self.lib("good", [alignment("a"), alignment("b")])
        bad = self.lib("bad", [alignment("c")])
        path = Path(bad["bam"])
        path.write_bytes(path.read_bytes()[:-28])
        os.utime(path, (1000, 1000))
        missing = dict(good, sample="absent", bam=str(self.root / "absent.bam"))
        run, out = self.execute([good, bad, missing])
        self.assertEqual(run.returncode, 2)
        states = {r["sample"]: r["status"] for r in read_csv(out / "sample_status.csv")}
        self.assertEqual(states, {"good": "complete", "bad": "invalid_bam", "absent": "pending_alignment"})
        self.assertFalse(json.loads((out / "run_manifest.json").read_text())["cohort_complete"])

    def test_completed_scan_cache_reused_and_input_change_invalidates_it(self):
        lib = self.lib("X", [alignment("one"), alignment("two")])
        _, out = self.execute([lib])
        first = read_csv(out / "sample_status.csv")[0]
        _, out = self.execute([lib])
        cached = read_csv(out / "sample_status.csv")[0]
        self.assertEqual(first["cache_database"], cached["cache_database"])
        self.assertIn("cached", cached["reason"])
        write_bam(Path(lib["bam"]), [alignment("new")])
        _, out = self.execute([lib])
        self.assertNotEqual(first["cache_database"], read_csv(out / "sample_status.csv")[0]["cache_database"])
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv"), [])

    def test_modified_checkpoint_refuses_complete_looking_bam(self):
        bam = self.root / "oncotracer_outputs/ONT_Fresh/results/01_samurai_ont/bam/X.sorted.bam"
        write_bam(bam, [alignment("x")])
        row = dict(collection="ONT", sample="X", bam=str(bam), bam_source="oncotracer_completed_stage")
        self.assertEqual(fa.readiness(row, 0)["status"], "pending_checkpoint")
        state = self.root / "oncotracer_outputs/ONT_Fresh/results/.oncotracer-native/state.json"
        state.parent.mkdir()
        outputs = [{**fa.identity(p), "sha256": None} for p in (bam, Path(str(bam) + ".bai"))]
        state.write_text(json.dumps({"stages": {"ont-align-X": {"completed_at": "now", "outputs": outputs}}}))
        self.assertEqual(fa.readiness(row, 0)["status"], "ready")
        os.utime(bam, (1002, 1002))
        self.assertEqual(fa.readiness(row, 0)["status"], "pending_checkpoint")

    def test_hg19_is_rejected_not_mixed_with_hg38(self):
        bam = self.root / "hg19.bam"
        with pysam.AlignmentFile(bam, "wb", header={"HD": {"SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 249250621}]}) as handle:
            handle.write(alignment("wrong", sa=None))
        pysam.index(str(bam))
        row = dict(collection="ONT", sample="X", bam=str(bam), bam_source="explicit_manifest")
        self.assertEqual(fa.readiness(row, 0)["status"], "invalid_bam")

    def test_gtf_coordinates_and_disjoint_refgene_copies(self):
        genes = fa.Genes.load(self.annotation, "gtf")
        self.assertEqual(genes.at("1", 99), [])
        self.assertEqual(genes.at("1", 100)[0].name, "GENEA")
        self.assertEqual(genes.at("1", 5000), [])
        ref = self.root / "refgene.txt"
        ref.write_text('0\tNM_1\tchr1\t+\t100\t200\t100\t200\t1\t100,\t200,\t0\tCOPY\tcmpl\tcmpl\t0,\n'
                       '0\tNM_2\tchr1\t+\t1000\t1200\t1000\t1200\t1\t1000,\t1200,\t0\tCOPY\tcmpl\tcmpl\t0,\n')
        genes = fa.Genes.load(ref, "refgene")
        self.assertEqual(len(genes.genes), 2)
        self.assertEqual(genes.at("1", 500), [])

    def test_clusters_do_not_chain_distant_breakpoints(self):
        db = fa.initialize_db(self.root / "cluster.sqlite")
        for i, p in enumerate((100, 500, 900)):
            data = json.dumps({"gene_pair": "A--B"})
            db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,NULL)", (str(i), str(i), "split_read", "same", p, p, data))
        args = fa.parser().parse_args([]); args.breakpoint_window = 500
        fa.cluster_evidence(db, args)
        clusters = [r[0] for r in db.execute("SELECT cluster FROM evidence ORDER BY pa")]
        self.assertEqual(clusters[0], clusters[1])
        self.assertNotEqual(clusters[0], clusters[2])
        db.close()

    def test_input_change_during_scan_never_publishes_partial_cache(self):
        lib = self.lib("X", [alignment("a"), alignment("b")])
        row = dict(lib, library_id="FFPE:X", bam_source="explicit_manifest")
        row.update(fa.readiness(row, 0))
        args = fa.parser().parse_args(["--no-progress"])
        genes = fa.Genes.load(self.annotation, "gtf")
        original = genes.at
        changed = False
        def mutate(chrom, pos):
            nonlocal changed
            if not changed:
                os.utime(row["bam"], (1003, 1003)); changed = True
            return original(chrom, pos)
        genes.at = mutate
        cache = self.root / "cache"; cache.mkdir()
        with self.assertRaisesRegex(ValueError, "changed during scanning"):
            fa.scan_sample(row, genes, args, cache, fa.digest(self.annotation), "script")
        self.assertTrue(list(cache.glob("*.partial-*.sqlite")))
        self.assertFalse([p for p in cache.glob("*.sqlite") if '.partial-' not in p.name])

    def test_empty_bam_explicitly_not_a_negative_screen(self):
        _, out = self.execute([self.lib("empty", [])])
        row = read_csv(out / "sample_status.csv")[0]
        self.assertEqual(row["screen_assessment"], "no_eligible_read_evidence_not_a_negative_screen")
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv"), [])

    def test_chr_aliases_and_low_quality_mate(self):
        path = self.root / "alias.bam"
        write_bam(path, [alignment("a", sa="2,1001,+,50S50M,60,0;"), alignment("b", sa="2,1001,+,50S50M,60,0;")], chrom_prefix="")
        _, out = self.execute([dict(collection="FFPE", sample="alias", bam=str(path))])
        self.assertEqual(read_csv(out / "recurrent_fusion_candidates.csv")[0]["gene_pair"], "GENEA--GENEB")
        a = alignment("pair", cigar="100M", flag=65, sa=None)
        b = alignment("pair", chrom=1, cigar="100M", flag=145, sa=None, mq=0)
        a.next_reference_id = 1; a.next_reference_start = 1000
        b.next_reference_id = 0; b.next_reference_start = 1000
        _, out = self.execute([self.lib("lowmate", [a, b])])
        self.assertEqual(read_csv(out / "fusion_evidence_complete.csv"), [])

    def test_incompatible_annotation_assembly_is_rejected(self):
        self.annotation.write_text('#!genome-build GRCh37\n' + self.annotation.read_text())
        with self.assertRaisesRegex(ValueError, "incompatible genome"):
            fa.Genes.load(self.annotation, "gtf")

    def test_gene_assignment_ambiguity_is_retained_in_summary(self):
        with self.annotation.open('a') as handle:
            handle.write('chr1\ttest\tgene\t101\t5000\t.\t+\t.\tgene_id "A2"; gene_name "GENEA2";\n')
        _, out = self.execute([self.lib("X", [alignment("a"), alignment("b")])])
        summary = read_csv(out / "recurrent_fusion_candidates.csv")
        self.assertEqual(len(summary), 2)
        self.assertTrue(all(int(r["ambiguous_event_clusters"]) > 0 for r in summary))


if __name__ == "__main__":
    unittest.main()
