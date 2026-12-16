#!/usr/bin/env python3
"""Read-only DNA fusion-candidate screening of completed Illumina and ONT BAMs.

This is a research screening tool, not an RNA fusion caller. No alignment, BAM
indexing, or alteration of OncoTracer results is performed. See README.txt.
"""
from __future__ import annotations

import argparse
import collections
import csv
from dataclasses import asdict, dataclass
import datetime as dt
import fcntl
import gzip
import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path
import re
import sqlite3
import sys
import time
import uuid

try:
    import pysam
    from tqdm import tqdm
except ImportError as exc:
    raise SystemExit(f"Missing dependency: {exc.name}. Install with: python3 -m pip install -r {Path(__file__).with_name('requirements.txt')}") from exc

from fusion_classification import annotate_export

VERSION = "0.3.0"
PAPER = Path(__file__).resolve().parent.parent
COLLECTIONS = {"FFPE": "Illumina_FFPE", "Illumina_fresh": "Illumina_Fresh", "ONT": "ONT_Fresh"}
HG38 = {"1": 248956422, "2": 242193529, "3": 198295559, "4": 190214555,
        "5": 181538259, "6": 170805979, "7": 159345973, "8": 145138636,
        "9": 138394717, "10": 133797422, "11": 135086622, "12": 133275309,
        "13": 114364328, "14": 107043718, "15": 101991189, "16": 90338345,
        "17": 83257441, "18": 80373285, "19": 58617616, "20": 64444167,
        "21": 46709983, "22": 50818468, "X": 156040895, "Y": 57227415, "M": 16569}
CIGAR = re.compile(r"(\d+)([MIDNSHP=X])")
INVENTORY_FIELDS = ["collection", "sample", "library_id", "specimen_id", "role", "raw_read_files",
                    "raw_read_bytes", "bam", "bam_source", "index", "status", "reason"]
EVIDENCE_FIELDS = ["library_id", "collection", "sample", "specimen_id", "role", "bam", "event_id",
                  "evidence_id", "evidence_type", "read_name", "read_group", "read_end",
                  "gene_pair", "gene_a", "gene_b", "gene_id_a", "gene_id_b", "gene_strand_a", "gene_strand_b",
                  "chrom_a", "breakend_a_1based", "side_a", "chrom_b", "breakend_b_1based", "side_b",
                  "alignment_strand_a", "alignment_strand_b", "mapq_a", "mapq_b", "anchor_bases_a", "anchor_bases_b",
                  "cigar_a", "cigar_b", "alignment_start_a_1based", "alignment_end_a_1based",
                  "alignment_start_b_1based", "alignment_end_b_1based", "nm_a", "nm_b",
                  "query_gap_bases", "primary_read_flag", "mate_read_flag", "sa_tag", "junction_source", "original_cigar", "ambiguous_gene_assignment",
                  "precision", "event_support_class", "event_unique_templates", "event_split_templates",
                  "event_discordant_pair_templates", "interpretation"]
EVENT_FIELDS = ["library_id", "collection", "sample", "specimen_id", "role", "event_id", "gene_pair",
                "gene_a", "gene_b", "chrom_a", "side_a", "breakend_a_min_1based", "breakend_a_max_1based",
                "chrom_b", "side_b", "breakend_b_min_1based", "breakend_b_max_1based", "unique_templates",
                "split_templates", "discordant_pair_templates", "support_class", "ambiguous_gene_assignment",
                "eligible_primary_alignment_records", "support_per_million_primary_records", "interpretation"]
SUMMARY_FIELDS = ["rank", "gene_pair", "gene_a", "gene_b", "split_supported_libraries",
                  "known_specimens_with_split_support", "unlinked_libraries_with_split_support",
                  "split_supported_tumor_libraries", "split_supported_control_libraries", "pair_only_libraries",
                  "libraries_with_any_evidence", "split_templates", "discordant_pair_templates", "unique_templates",
                  "sample_event_clusters", "ambiguous_event_clusters", "collections", "split_supported_library_ids", "known_specimen_ids",
                  "completed_libraries", "expected_libraries", "cohort_complete", "interpretation"]
INTERPRETATION = "DNA rearrangement candidate; expressed fusion and reading frame not established"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_chrom(value: str) -> str:
    value = value[3:] if value.lower().startswith("chr") else value
    return "M" if value.upper() in ("MT", "M") else value


def identity(path: Path) -> dict:
    s = path.stat()
    return {"path": str(path.resolve()), "size": s.st_size, "mtime_ns": s.st_mtime_ns,
            "device": s.st_dev, "inode": s.st_ino}


def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_csv(path: Path, fields: list[str], rows) -> int:
    n = 0
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        out.writeheader()
        for row in rows:
            out.writerow(row)
            n += 1
    return n


@dataclass(frozen=True)
class Gene:
    chrom: str
    start: int
    end: int
    name: str
    gene_id: str
    strand: str


class Genes:
    """Small genomic-bin index; coordinates are zero-based, half-open."""
    def __init__(self, genes):
        self.genes = list(genes)
        self.bins = collections.defaultdict(list)
        for gene in self.genes:
            for b in range(gene.start // 100000, (gene.end - 1) // 100000 + 1):
                self.bins[gene.chrom, b].append(gene)
        self.chroms = {g.chrom for g in self.genes}

    def at(self, chrom: str, pos: int) -> list[Gene]:
        return sorted((g for g in self.bins.get((chrom, pos // 100000), []) if g.start <= pos < g.end),
                      key=lambda g: (g.name, g.gene_id, g.start))

    @classmethod
    def load(cls, path: Path, fmt: str):
        if re.search(r"hg19|grch37", path.name, re.IGNORECASE):
            raise ValueError("This screen requires hg38/GRCh38 annotation, not hg19/GRCh37")
        merged = collections.defaultdict(list)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if line.startswith("#"):
                    if re.search(r"genome[-_ ]build|genome[-_ ]version|assembly", line, re.IGNORECASE) and re.search(r"hg19|grch37", line, re.IGNORECASE):
                        raise ValueError("Annotation header declares an incompatible genome assembly")
                    continue
                if not line.strip():
                    continue
                a = line.rstrip("\n").split("\t")
                try:
                    if fmt == "gtf":
                        if len(a) < 9 or a[2] not in ("gene", "transcript", "exon"):
                            continue
                        attrs = dict(re.findall(r'(\S+)\s+"([^"]*)"', a[8]))
                        gid = attrs.get("gene_id", "")
                        name = attrs.get("gene_name", gid)
                        chrom, start, end, strand = canonical_chrom(a[0]), int(a[3]) - 1, int(a[4]), a[6]
                    else:
                        # UCSC/ANNOVAR extended genePred, with or without leading bin.
                        offset = 1 if a[0].isdigit() else 0
                        chrom, strand = canonical_chrom(a[offset + 1]), a[offset + 2]
                        start, end = int(a[offset + 3]), int(a[offset + 4])
                        name = a[offset + 11]
                        gid = name
                    if not name or start < 0 or end <= start or strand not in ("+", "-", "."):
                        raise ValueError("invalid gene record")
                    merged[chrom, name, gid, strand].append((start, end))
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"Invalid {fmt} annotation at line {number}: {exc}") from exc
        genes = []
        for (chrom, name, gid, strand), intervals in sorted(merged.items()):
            spans = []
            for start, end in sorted(set(intervals)):
                if spans and start <= spans[-1][1]:
                    spans[-1][1] = max(spans[-1][1], end)
                else:
                    spans.append([start, end])
            for start, end in spans:
                # Disjoint copies of a gene symbol are not bridged across the genome.
                genes.append(Gene(chrom, start, end, name, f"{gid}@{chrom}:{start}-{end}:{strand}", strand))
        if not genes:
            raise ValueError("Annotation contains no usable genes")
        return cls(genes)


def sample_metadata(paper: Path) -> tuple[dict, dict]:
    specimens, roles = {}, {}
    path = paper / "metadata/patient_metadata.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                specimen = row.get("canonical_specimen_id", "").strip()
                if not specimen:
                    continue
                for alias in json.loads(row.get("source_specimen_ids_json") or "[]"):
                    collection, sep, sample = alias.partition(":")
                    if sep and collection in COLLECTIONS:
                        key = collection, sample
                        if key in specimens and specimens[key] != specimen:
                            raise ValueError(f"Conflicting specimen identities for {key}")
                        specimens[key] = specimen
    for collection, project in COLLECTIONS.items():
        path = paper / "run_settings" / project / "sample_metadata.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                value = row.get("analysis_role", "").lower()
                roles[collection, row["sample"]] = ("control" if value in ("normal", "control") else
                                                    "tumor" if value in ("cancer", "tumor", "tumour") else "unknown")
    intake = paper / "run_settings/ont_nov2026_pool/state/specimens.tsv"
    if intake.is_file():
        with intake.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                roles["ONT", row["sample"]] = "control" if row["status"] == "normal" else "tumor"
    return specimens, roles


def managed_result_root(bam: Path) -> Path | None:
    """Recognize a managed BAM even when its project folder has been renamed."""
    for parent in bam.parents:
        if parent.name == "results" and ((parent / ".oncotracer-native").exists() or
                bam.parent.parent.name in ("01_samurai_illumina", "01_samurai_ont")):
            return parent
    return None


def discover(paper: Path, manifest: Path | None, use_raw_ont: bool,
             bam_folder: Path | None = None, collection: str | None = None) -> list[dict]:
    specimens, roles = sample_metadata(paper)
    rows = []
    if bam_folder:
        if collection not in COLLECTIONS:
            raise ValueError("--bam-folder requires --collection FFPE, Illumina_fresh or ONT")
        if not bam_folder.is_dir():
            raise ValueError(f"BAM folder does not exist: {bam_folder}; wait for alignment outputs")
        # Deliberately non-recursive: alignment and duplicate-marking copies
        # of one library must not be accidentally counted as separate samples.
        for bam in sorted(bam_folder.glob("*.bam")):
            if not bam.is_file() or bam.name.startswith("."):
                continue
            sample = re.sub(r"(?:_markdup|\.sorted)?\.bam$", "", bam.name)
            if not sample:
                raise ValueError(f"Cannot derive a sample name from {bam.name}")
            root = managed_result_root(bam)
            if root and collection != "ONT" and bam.parent.name != "markduplicates":
                raise ValueError("Select the Illumina markduplicates folder, so PCR duplicate flags are available")
            rows.append(dict(collection=collection, sample=sample, bam=str(bam.resolve()),
                             bam_source="oncotracer_completed_stage" if root else "explicit_bam_folder",
                             specimen_id=specimens.get((collection, sample), ""),
                             role=roles.get((collection, sample), "unknown"), raw_read_files="", raw_read_bytes=""))
        if not rows:
            raise ValueError(f"No BAMs directly inside {bam_folder}; select the folder containing the final BAM files")
    elif manifest:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                collection, sample = row["collection"], row["sample"]
                if collection not in COLLECTIONS or not sample or not row.get("bam"):
                    raise ValueError("Manifest requires collection (FFPE/Illumina_fresh/ONT), sample and bam")
                bam = Path(row["bam"]).expanduser()
                if not bam.is_absolute():
                    bam = manifest.parent / bam
                rows.append(dict(collection=collection, sample=sample, bam=str(bam.resolve()), bam_source="explicit_manifest",
                                 specimen_id=row.get("specimen_id") or specimens.get((collection, sample), ""),
                                 role=row.get("role") or roles.get((collection, sample), "unknown"), raw_read_files="", raw_read_bytes=""))
    else:
        for collection, project in COLLECTIONS.items():
            raw = paper / "raw_data" / collection
            if not raw.is_dir():
                raise ValueError(f"Expected inventory directory missing: {raw}")
            libraries = collections.defaultdict(list)
            if collection == "ONT":
                for directory in sorted(raw.iterdir()):
                    if directory.is_dir() and not directory.name.startswith("."):
                        fastq = directory / "fastq_pass"
                        if not fastq.is_dir():
                            continue
                        libraries[directory.name] = sorted(p for p in fastq.rglob("*") if p.is_file() and re.search(r"\.(?:fastq|fq)(?:\.gz)?$", p.name))
            else:
                for path in sorted(raw.iterdir()):
                    if not path.is_file() or not re.search(r"\.(?:fastq|fq)(?:\.gz)?$", path.name):
                        continue
                    match = re.match(r"(.+)_R([12])(?:_\d+)?\.(?:fastq|fq)(?:\.gz)?$", path.name)
                    if not match:
                        raise ValueError(f"Unrecognized FASTQ name: {path}; supply --manifest explicitly")
                    libraries[match[1]].append(path)
            intake = paper / "run_settings/ont_nov2026_pool/state/specimens.tsv"
            pooled = set()
            if collection == "ONT" and intake.is_file():
                with intake.open() as stream:
                    pooled = {r["sample"] for r in csv.DictReader(stream, delimiter="\t")}
            for sample, reads in sorted(libraries.items()):
                assigned_project = "ONT_Nov2026" if sample in pooled else project
                results = paper / "oncotracer_outputs" / assigned_project / "results"
                if collection == "ONT":
                    bam = results / "01_samurai_ont/bam" / (sample + ".sorted.bam")
                else:
                    bam = results / "01_samurai_illumina/markduplicates" / (sample + "_markdup.bam")
                source = "oncotracer_completed_stage"
                if use_raw_ont and collection == "ONT" and not bam.exists():
                    alternatives = sorted((raw / sample / "modified_bam").glob("*.bam"))
                    if len(alternatives) == 1:
                        bam, source = alternatives[0], "existing_modified_bam"
                rows.append(dict(collection=collection, sample=sample, bam=str(bam.resolve()), bam_source=source,
                                 specimen_id=specimens.get((collection, sample), ""), role=roles.get((collection, sample), "unknown"),
                                 raw_read_files=json.dumps([str(p) for p in reads]), raw_read_bytes=sum(p.stat().st_size for p in reads)))
    seen, paths = set(), set()
    for row in rows:
        row["library_id"] = row["collection"] + ":" + row["sample"]
        if row["library_id"] in seen or row["bam"] in paths:
            raise ValueError("Duplicate library or BAM in inventory; refusing to count it twice")
        seen.add(row["library_id"]); paths.add(row["bam"])
    if not rows:
        raise ValueError("No sequencing libraries found")
    return rows


def readiness(row: dict, stable_seconds: float) -> dict:
    bam = Path(row["bam"])
    if not bam.is_file():
        return dict(status="pending_alignment", reason="Expected completed BAM is not available", index="")
    indices = [Path(str(bam) + ".bai"), bam.with_suffix(".bai"), Path(str(bam) + ".csi"), bam.with_suffix(".csi")]
    index = next((p for p in indices if p.is_file()), None)
    if index is None:
        return dict(status="pending_index", reason="No BAM index; input will not be modified", index="")
    if row["bam_source"] == "oncotracer_completed_stage":
        result_root = managed_result_root(bam)
        state = result_root / ".oncotracer-native/state.json" if result_root else None
        try:
            stages = json.loads(state.read_text())["stages"] if state else {}
        except (OSError, ValueError, KeyError):
            stages = {}
        stage_name = ("ont-align-" if row["collection"] == "ONT" else "illumina-markdup-") + row["sample"]
        stage = stages.get(stage_name, {})
        outputs = {str(Path(r["path"]).resolve()): r for r in stage.get("outputs", []) if r.get("path")}
        for path in (bam, index):
            record = outputs.get(str(path.resolve()))
            if not stage.get("completed_at") or not record or any(record.get(k) != identity(path)[k] for k in ("size", "mtime_ns")):
                return dict(status="pending_checkpoint", reason="Alignment/index not certified complete by matching OncoTracer checkpoint", index=str(index))
            if path == index and record.get("sha256") and digest(index) != record["sha256"]:
                return dict(status="invalid_index", reason="Index checksum disagrees with completed checkpoint", index=str(index))
    elif time.time() - max(bam.stat().st_mtime, index.stat().st_mtime) < stable_seconds:
        return dict(status="pending_stability", reason="External BAM/index is too recent to scan safely", index=str(index))
    elif index.stat().st_mtime_ns < bam.stat().st_mtime_ns:
        return dict(status="invalid_index", reason="External BAM index is older than BAM", index=str(index))
    try:
        pysam.quickcheck(str(bam))
        with pysam.AlignmentFile(str(bam), "rb", index_filename=str(index)) as handle:
            handle.check_index()
            if handle.header.to_dict().get("HD", {}).get("SO") != "coordinate":
                raise ValueError("Expected a coordinate-sorted BAM")
            observed = {canonical_chrom(name): length for name, length in zip(handle.references, handle.lengths)}
            shared = HG38.keys() & observed.keys()
            if not shared or any(observed[c] != HG38[c] for c in shared):
                raise ValueError("BAM canonical chromosome lengths do not match GRCh38/hg38")
            sms = {g.get("SM") for g in handle.header.to_dict().get("RG", []) if g.get("SM")}
            if len(sms) > 1:
                raise ValueError("BAM contains multiple SM samples; split it before screening")
    except (OSError, ValueError, pysam.SamtoolsError) as exc:
        return dict(status="invalid_bam", reason=str(exc)[:600], index=str(index))
    return dict(status="ready", reason="Completed indexed BAM; header/EOF and hg38 coordinates checked", index=str(index))


@dataclass(frozen=True)
class Segment:
    chrom: str
    start: int
    end: int
    strand: str
    cigar: str
    mapq: int
    nm: int | None
    qstart: int
    qend: int
    qlength: int
    anchor: int


def segment(chrom: str, start: int, strand: str, cigar: str, mapq: int, nm=None) -> Segment:
    parts = [(int(n), op) for n, op in CIGAR.findall(cigar)]
    if not parts or "".join(f"{n}{op}" for n, op in parts) != cigar or any(n <= 0 for n, _ in parts):
        raise ValueError("Malformed CIGAR")
    if strand not in ("+", "-") or start < 0:
        raise ValueError("Invalid segment position/strand")
    qlength = sum(n for n, op in parts if op in "MISH=X")
    leading = sum(n for n, op in itertools.takewhile(lambda x: x[1] in "SH", parts))
    trailing = sum(n for n, op in itertools.takewhile(lambda x: x[1] in "SH", reversed(parts)))
    qstart, qend = leading, qlength - trailing
    if strand == "-":
        qstart, qend = qlength - qend, qlength - qstart
    end = start + sum(n for n, op in parts if op in "MDN=X")
    anchor = sum(n for n, op in parts if op in "M=X")
    if qend <= qstart or end <= start:
        raise ValueError("Empty aligned segment")
    return Segment(canonical_chrom(chrom), start, end, strand, cigar, mapq,
                   int(nm) if nm is not None else None, qstart, qend, qlength, anchor)


def breakend(seg: Segment, query_right: bool) -> tuple[int, str]:
    # Position of the aligned base beside the junction, zero-based internally.
    right_reference = query_right == (seg.strand == "+")
    return (seg.end - 1, "right") if right_reference else (seg.start, "left")


def primary_segment(read) -> Segment:
    return segment(read.reference_name, read.reference_start, "-" if read.is_reverse else "+",
                   read.cigarstring, read.mapping_quality, read.get_tag("NM") if read.has_tag("NM") else None)


def split_junctions(read, args, counts):
    primary = primary_segment(read)
    segments = [primary]
    invalid = False
    for value in read.get_tag("SA").split(";"):
        if not value:
            continue
        try:
            chrom, pos, strand, cigar, mq, nm = value.split(",")
            seg = segment(chrom, int(pos) - 1, strand, cigar, int(mq), int(nm))
            if seg.qlength != primary.qlength:
                raise ValueError("SA and primary query lengths disagree")
            segments.append(seg)
        except ValueError:
            counts["malformed_sa_segments"] += 1
            invalid = True
    if invalid:
        return
    # Keep low-quality segments in the ordering; never bridge across them.
    ordered = sorted(set(segments), key=lambda s: (s.qstart, s.qend, s.chrom, s.start, s.strand))
    for left, right in zip(ordered, ordered[1:]):
        gap = right.qstart - left.qend
        if gap < -args.max_query_overlap or gap > args.max_query_gap:
            counts["split_query_geometry_filtered"] += 1
            continue
        yield left, right, gap


def deletion_junctions(read, args):
    """Large D operations can encode a DNA deletion junction without an SA tag.

    Keep the original CIGAR in the evidence; derived segment CIGARs describe
    only the aligned blocks on either side. N is not interpreted as DNA loss.
    """
    parts = [(int(n), op) for n, op in CIGAR.findall(read.cigarstring or "")]
    cuts = [i for i, (n, op) in enumerate(parts) if op == "D" and n >= args.min_intrachrom_distance and n > 0]
    if not cuts:
        return
    total = sum(n for n, op in parts if op in "MISH=X")
    blocks = []
    ref = read.reference_start
    query = 0
    start_ref = ref
    start_query = query
    chunk = []
    strand = "-" if read.is_reverse else "+"
    def finish():
        nonlocal chunk
        while chunk and chunk[0][1] in "SH": chunk.pop(0)
        while chunk and chunk[-1][1] in "SH": chunk.pop()
        if not chunk:
            return None
        # Derive positions from the aligned operations rather than treating
        # hard-clipped bases as sequence present in the BAM record.
        qleft = start_query
        qspan = sum(n for n, op in chunk if op in "MI=X")
        cigar = (f"{qleft}H" if qleft else "") + "".join(f"{n}{op}" for n, op in chunk)
        cigar += f"{total-qleft-qspan}H" if total-qleft-qspan else ""
        return segment(read.reference_name, start_ref, strand, cigar, read.mapping_quality)
    for i, (n, op) in enumerate(parts):
        if i in cuts:
            blocks.append(finish())
            ref += n; start_ref = ref; start_query = query; chunk = []
        else:
            if not chunk and op in "SH":
                query += n; start_query = query
                continue
            chunk.append((n, op))
            if op in "MISH=X": query += n
            if op in "MDN=X": ref += n
    blocks.append(finish())
    if read.is_reverse:
        blocks.reverse()
    for left, right in zip(blocks, blocks[1:]):
        if left is not None and right is not None:
            yield left, right, right.qstart-left.qend


def add_evidence(db, row, genes, left, right, kind, template, details, args, counts):
    anchor = args.min_anchor_ont if row["collection"] == "ONT" else args.min_anchor_illumina
    if any(s.mapq < args.min_mapq or s.mapq == 255 or s.anchor < anchor for s in (left, right)):
        counts["junction_mapping_or_anchor_filtered"] += 1
        return
    if not args.include_alt_contigs and (left.chrom not in HG38 or right.chrom not in HG38):
        counts["noncanonical_contig_filtered"] += 1
        return
    posa, sidea = breakend(left, True)
    posb, sideb = breakend(right, kind != "split_read")
    if left.chrom == right.chrom and abs(posa - posb) < args.min_intrachrom_distance:
        counts["nearby_intrachromosomal_filtered"] += 1
        return
    ga, gb = genes.at(left.chrom, posa), genes.at(right.chrom, posb)
    if not ga or not gb:
        counts["junction_outside_annotated_gene_bodies"] += 1
        return
    for a, b in itertools.product(ga, gb):
        if a.name == b.name:
            continue
        endpoints = [(a, left, posa, sidea), (b, right, posb, sideb)]
        endpoints.sort(key=lambda e: (e[0].name, e[0].gene_id, e[1].chrom, e[2], e[3]))
        (a, sa, pa, side_a), (b, sb, pb, side_b) = endpoints
        pair = a.name + "--" + b.name
        item = {"gene_pair": pair, "gene_a": a.name, "gene_b": b.name,
                "gene_id_a": a.gene_id, "gene_id_b": b.gene_id, "gene_strand_a": a.strand, "gene_strand_b": b.strand,
                "chrom_a": sa.chrom, "breakend_a_1based": pa + 1, "side_a": side_a,
                "chrom_b": sb.chrom, "breakend_b_1based": pb + 1, "side_b": side_b,
                "alignment_strand_a": sa.strand, "alignment_strand_b": sb.strand,
                "mapq_a": sa.mapq, "mapq_b": sb.mapq, "anchor_bases_a": sa.anchor, "anchor_bases_b": sb.anchor,
                "cigar_a": sa.cigar, "cigar_b": sb.cigar, "alignment_start_a_1based": sa.start + 1,
                "alignment_end_a_1based": sa.end, "alignment_start_b_1based": sb.start + 1, "alignment_end_b_1based": sb.end,
                "nm_a": sa.nm, "nm_b": sb.nm, "evidence_type": kind,
                "ambiguous_gene_assignment": len(ga) > 1 or len(gb) > 1,
                "precision": "split_alignment_junction" if kind == "split_read" else "fragment_bounds_only",
                "interpretation": INTERPRETATION, **details}
        # Gene identity is part of the key, so overlapping genes remain explicit alternatives.
        group = json.dumps([a.gene_id, b.gene_id, sa.chrom, side_a, sb.chrom, side_b])
        key = hashlib.sha256(json.dumps([template, kind, group, pa, pb, sa.cigar, sb.cigar, details.get("read_end")]).encode()).hexdigest()
        item["evidence_id"] = key
        db.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?,NULL)",
                   (key, template, kind, group, pa + 1, pb + 1, json.dumps(item)))


def initialize_db(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA cache_size=-16000")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("CREATE TABLE evidence(id TEXT PRIMARY KEY, template TEXT, kind TEXT, locus TEXT, pa INTEGER, pb INTEGER, data TEXT, cluster INTEGER)")
    db.execute("CREATE TABLE mates(template TEXT, end INTEGER, data TEXT, PRIMARY KEY(template,end))")
    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
    return db


def cache_fingerprint(row, args, annotation_sha, script_sha):
    parameters = {name: getattr(args, name) for name in ("min_mapq", "min_anchor_ont", "min_anchor_illumina",
                  "max_query_overlap", "max_query_gap", "min_intrachrom_distance", "include_duplicates", "include_alt_contigs",
                  "breakpoint_window", "min_split_reads", "min_total_templates", "min_pair_templates")}
    return dict(bam=identity(Path(row["bam"])), index=identity(Path(row["index"])), collection=row["collection"],
                sample=row["sample"], parameters=parameters, annotation_sha256=annotation_sha,
                script_sha256=script_sha, pysam=pysam.__version__, version=VERSION)


def support_class(split, pairs, total, args):
    if split >= args.min_split_reads or (split >= 1 and total >= args.min_total_templates):
        return "split_read_supported_candidate"
    if pairs >= args.min_pair_templates and split == 0:
        return "discordant_pairs_only"
    return "below_support_threshold"


def cluster_evidence(db, args):
    """Deterministic two-coordinate clustering with bounded diameter, no chaining."""
    db.execute("CREATE INDEX evidence_order ON evidence(locus,pa,pb,id)")
    group, active, counter = None, [], 0
    for eid, locus, pa, pb in db.execute("SELECT id,locus,pa,pb FROM evidence ORDER BY locus,pa,pb,id"):
        if locus != group:
            group, active = locus, []
        active = [c for c in active if pa - c[1] <= args.breakpoint_window]
        fits = [c for c in active if max(pb, c[3]) - min(pb, c[2]) <= args.breakpoint_window]
        if fits:
            chosen = min(fits, key=lambda c: (abs(pb - (c[2] + c[3]) / 2), c[0]))
            chosen[2] = min(chosen[2], pb); chosen[3] = max(chosen[3], pb)
        else:
            counter += 1
            chosen = [counter, pa, pb, pb]
            active.append(chosen)
        db.execute("UPDATE evidence SET cluster=? WHERE id=?", (chosen[0], eid))
    db.execute("CREATE INDEX evidence_clusters ON evidence(cluster)")
    db.execute("CREATE INDEX evidence_pairs ON evidence(json_extract(data,'$.gene_pair'),kind,template)")
    db.commit()


def scan_sample(row, genes, args, cache, annotation_sha, script_sha):
    fingerprint = cache_fingerprint(row, args, annotation_sha, script_sha)
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    destination = cache / (key + ".sqlite")
    if destination.exists() and not args.rescan:
        with sqlite3.connect(destination.resolve().as_uri() + "?mode=ro", uri=True) as db:
            meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
            if meta.get("complete") is True and meta.get("fingerprint") == fingerprint and db.execute("PRAGMA quick_check").fetchone()[0] == "ok":
                return destination, meta["counts"], True
        raise ValueError("Invalid cached scan; use --rescan after inspecting the cache")
    temporary = cache / (key + ".partial-" + uuid.uuid4().hex + ".sqlite")
    db = initialize_db(temporary)
    counts = collections.Counter()
    counts["primary_eligible_records"] = 0
    try:
        with pysam.AlignmentFile(row["bam"], "rb", index_filename=row["index"], threads=args.threads) as bam:
            total = bam.mapped + bam.unmapped
            if not genes.chroms.intersection(canonical_chrom(c) for c in bam.references):
                raise ValueError("Annotation and BAM have no shared chromosomes")
            with tqdm(total=total or None, desc=row["library_id"], unit="alignments", unit_scale=True,
                      mininterval=1, disable=args.no_progress, leave=False) as bar:
                batch = 0
                for read in bam.fetch(until_eof=True):
                    counts["alignment_records"] += 1; batch += 1
                    if batch >= 10000:
                        bar.update(batch); batch = 0; db.commit()
                    if read.is_secondary or read.is_supplementary or read.is_unmapped or read.is_qcfail:
                        counts["nonprimary_unmapped_or_qcfail"] += 1; continue
                    if read.is_duplicate and not args.include_duplicates:
                        counts["duplicate_flag_filtered"] += 1; continue
                    if read.mapping_quality < args.min_mapq or read.mapping_quality == 255:
                        counts["primary_low_or_unknown_mapq"] += 1; continue
                    if read.has_tag("NH") and read.get_tag("NH") > 1:
                        counts["primary_multimapping_filtered"] += 1; continue
                    counts["primary_eligible_records"] += 1
                    has_sa = read.has_tag("SA")
                    has_deletion = any(op == 2 and length >= args.min_intrachrom_distance and length > 0
                                       for op, length in (read.cigartuples or []))
                    potential_pair = (row["collection"] != "ONT" and read.is_paired and not read.is_proper_pair
                                      and not read.mate_is_unmapped and read.is_read1 != read.is_read2
                                      and read.next_reference_id >= 0 and read.next_reference_start >= 0
                                      and (read.reference_id != read.next_reference_id
                                           or abs(read.reference_start - read.next_reference_start) >= args.min_intrachrom_distance))
                    if not (has_sa or has_deletion or potential_pair):
                        continue
                    rg = read.get_tag("RG") if read.has_tag("RG") else ""
                    template = json.dumps([rg, read.query_name])
                    details = dict(read_name=read.query_name, read_group=rg, read_end=1 if read.is_read1 else 2 if read.is_read2 else 0,
                                   primary_read_flag=read.flag, mate_read_flag="", sa_tag=read.get_tag("SA") if read.has_tag("SA") else "", query_gap_bases="",
                                   junction_source="SA_tag", original_cigar=read.cigarstring)
                    if has_sa:
                        counts["primary_records_with_sa"] += 1
                        for left, right, gap in split_junctions(read, args, counts):
                            add_evidence(db, row, genes, left, right, "split_read", template, {**details, "query_gap_bases": gap}, args, counts)
                    if has_deletion:
                        for left, right, gap in deletion_junctions(read, args):
                            add_evidence(db, row, genes, left, right, "split_read", template,
                                         {**details, "query_gap_bases": gap, "junction_source": "large_cigar_deletion"}, args, counts)
                    if potential_pair:
                        observation = dict(segment=asdict(primary_segment(read)), reference=read.reference_name,
                                           start=read.reference_start, mate_reference=read.next_reference_name,
                                           mate_start=read.next_reference_start, details=details)
                        prior = db.execute("SELECT data FROM mates WHERE template=? AND end=?", (template, details["read_end"])).fetchone()
                        if prior:
                            counts["duplicate_primary_mate_observations"] += 1
                            db.execute("UPDATE mates SET data='null' WHERE template=? AND end=?", (template, details["read_end"]))
                        else:
                            db.execute("INSERT INTO mates VALUES (?,?,?)", (template, details["read_end"], json.dumps(observation)))
                bar.update(batch)
        db.commit()
        for template, one, two in db.execute("SELECT a.template,a.data,b.data FROM mates a JOIN mates b ON a.template=b.template WHERE a.end=1 AND b.end=2"):
            a, b = json.loads(one), json.loads(two)
            if not a or not b or a["mate_reference"] != b["reference"] or b["mate_reference"] != a["reference"] or a["mate_start"] != b["start"] or b["mate_start"] != a["start"]:
                counts["mate_identity_conflicts"] += 1; continue
            details = {**a["details"], "read_end": "pair", "mate_read_flag": b["details"]["primary_read_flag"], "sa_tag": "",
                       "junction_source": "reciprocal_mapped_mates"}
            add_evidence(db, row, genes, Segment(**a["segment"]), Segment(**b["segment"]),
                         "discordant_pair", template, details, args, counts)
        counts["unmatched_discordant_templates"] = db.execute("SELECT COUNT(*) FROM (SELECT template FROM mates GROUP BY template HAVING COUNT(*)!=2)").fetchone()[0]
        db.execute("DROP TABLE mates")
        cluster_evidence(db, args)
        counts["retained_evidence_rows"] = db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
        if fingerprint != cache_fingerprint(row, args, annotation_sha, script_sha):
            raise ValueError("BAM/index changed during scanning; partial evidence was not published")
        for name, value in (("complete", True), ("fingerprint", fingerprint), ("counts", dict(counts))):
            db.execute("INSERT INTO metadata VALUES (?,?)", (name, json.dumps(value)))
        db.commit(); db.close()
        os.replace(temporary, destination)
        return destination, dict(counts), False
    except BaseException:
        db.close()
        raise


def sample_events(db, row, counts, args):
    rows = {}
    query = """SELECT cluster,MIN(pa),MAX(pa),MIN(pb),MAX(pb),COUNT(DISTINCT template),
               COUNT(DISTINCT CASE WHEN kind='split_read' THEN template END),
               COUNT(DISTINCT CASE WHEN kind='discordant_pair' THEN template END)
               FROM evidence GROUP BY cluster ORDER BY cluster"""
    for cid, mina, maxa, minb, maxb, total, split, pairs in db.execute(query):
        first = json.loads(db.execute("SELECT data FROM evidence WHERE cluster=? ORDER BY pa,pb,id LIMIT 1", (cid,)).fetchone()[0])
        ambiguous = any(json.loads(r[0])["ambiguous_gene_assignment"] for r in db.execute("SELECT data FROM evidence WHERE cluster=?", (cid,)))
        event_id = row["library_id"] + ":event-" + str(cid)
        rows[cid] = {**{k: row[k] for k in ("library_id", "collection", "sample", "specimen_id", "role")},
                     **{k: first[k] for k in ("gene_pair", "gene_a", "gene_b", "chrom_a", "side_a", "chrom_b", "side_b")},
                     "event_id": event_id, "breakend_a_min_1based": mina, "breakend_a_max_1based": maxa,
                     "breakend_b_min_1based": minb, "breakend_b_max_1based": maxb,
                     "unique_templates": total, "split_templates": split, "discordant_pair_templates": pairs,
                     "support_class": support_class(split, pairs, total, args), "ambiguous_gene_assignment": ambiguous,
                     "eligible_primary_alignment_records": counts["primary_eligible_records"],
                     "support_per_million_primary_records": round(total * 1e6 / max(1, counts["primary_eligible_records"]), 6),
                     "interpretation": INTERPRETATION}
    return rows


def export_results(folder, inventory, completed, args, annotation, annotation_sha, script_sha):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    pending = folder / (".export-" + stamp); pending.mkdir()
    complete_cohort = len(completed) == len(inventory)
    status_rows, event_rows, aggregate = [], [], {}
    table = pending / "fusion_evidence_complete.csv"
    evidence_count = 0
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, EVIDENCE_FIELDS, extrasaction="ignore"); writer.writeheader()
        for row in inventory:
            status_rows.append({**row})
            result = completed.get(row["library_id"])
            if not result:
                continue
            database, counts, reused = result
            status_rows[-1].update(status="complete", reason="Full BAM scan finished" if not reused else "Verified cached full BAM scan",
                                   **counts, cache_database=str(database),
                                   screen_assessment="candidate_screen_only" if counts["primary_eligible_records"] else "no_eligible_read_evidence_not_a_negative_screen")
            with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
                events = sample_events(db, row, counts, args)
                event_rows.extend(events.values())
                by_pair = collections.defaultdict(list)
                for event in events.values(): by_pair[event["gene_pair"]].append(event)
                for pair, local in sorted(by_pair.items()):
                    group = aggregate.setdefault(pair, dict(gene_pair=pair, gene_a=local[0]["gene_a"], gene_b=local[0]["gene_b"],
                        supported=set(), specimens=set(), unlinked=set(), tumors=set(), controls=set(), pair_only=set(), libraries=set(),
                        collections=set(), split_templates=0, discordant_pair_templates=0, unique_templates=0, sample_event_clusters=0,
                        ambiguous_event_clusters=0))
                    group["libraries"].add(row["library_id"]); group["collections"].add(row["collection"])
                    group["sample_event_clusters"] += len(local)
                    group["ambiguous_event_clusters"] += sum(bool(e["ambiguous_gene_assignment"]) for e in local)
                    if any(e["support_class"] == "split_read_supported_candidate" for e in local):
                        group["supported"].add(row["library_id"])
                        group["specimens" if row["specimen_id"] else "unlinked"].add(row["specimen_id"] or row["library_id"])
                        if row["role"] == "tumor": group["tumors"].add(row["library_id"])
                        if row["role"] == "control": group["controls"].add(row["library_id"])
                    elif any(e["support_class"] == "discordant_pairs_only" for e in local):
                        group["pair_only"].add(row["library_id"])
                    for kind, key in (("split_read", "split_templates"), ("discordant_pair", "discordant_pair_templates")):
                        group[key] += db.execute("SELECT COUNT(DISTINCT template) FROM evidence WHERE json_extract(data,'$.gene_pair')=? AND kind=?", (pair, kind)).fetchone()[0]
                    group["unique_templates"] += db.execute("SELECT COUNT(DISTINCT template) FROM evidence WHERE json_extract(data,'$.gene_pair')=?", (pair,)).fetchone()[0]
                for payload, cid in db.execute("SELECT data,cluster FROM evidence ORDER BY cluster,id"):
                    event = events[cid]
                    data = {**row, **json.loads(payload), "event_id": event["event_id"],
                            "event_support_class": event["support_class"], "event_unique_templates": event["unique_templates"],
                            "event_split_templates": event["split_templates"], "event_discordant_pair_templates": event["discordant_pair_templates"]}
                    writer.writerow(data); evidence_count += 1
    summary = []
    for group in aggregate.values():
        summary.append({k: group[k] for k in ("gene_pair", "gene_a", "gene_b", "split_templates", "discordant_pair_templates", "unique_templates", "sample_event_clusters", "ambiguous_event_clusters")})
        summary[-1].update(split_supported_libraries=len(group["supported"]), known_specimens_with_split_support=len(group["specimens"]),
            unlinked_libraries_with_split_support=len(group["unlinked"]), split_supported_tumor_libraries=len(group["tumors"]),
            split_supported_control_libraries=len(group["controls"]), pair_only_libraries=len(group["pair_only"]),
            libraries_with_any_evidence=len(group["libraries"]), collections=";".join(sorted(group["collections"])),
            split_supported_library_ids=";".join(sorted(group["supported"])), known_specimen_ids=";".join(sorted(group["specimens"])),
            completed_libraries=len(completed), expected_libraries=len(inventory), cohort_complete=complete_cohort, interpretation=INTERPRETATION)
    summary.sort(key=lambda r: (-r["split_supported_libraries"], -r["known_specimens_with_split_support"], -r["split_templates"], r["gene_pair"]))
    for i, row in enumerate(summary, 1): row["rank"] = i
    output_counts = {"fusion_evidence_complete.csv": evidence_count}
    output_counts["gene_pair_evidence.csv"] = write_csv(pending / "gene_pair_evidence.csv", SUMMARY_FIELDS, summary)
    output_counts["recurrent_fusion_candidates.csv"] = write_csv(pending / "recurrent_fusion_candidates.csv", SUMMARY_FIELDS,
                                                               (r for r in summary if r["split_supported_libraries"] > 0))
    output_counts["sample_fusion_candidates.csv"] = write_csv(pending / "sample_fusion_candidates.csv", EVENT_FIELDS, event_rows)
    output_counts["sample_inventory.csv"] = write_csv(pending / "sample_inventory.csv", INVENTORY_FIELDS, inventory)
    extra = sorted(set().union(*(set(r) for r in status_rows)) - set(INVENTORY_FIELDS))
    output_counts["sample_status.csv"] = write_csv(pending / "sample_status.csv", INVENTORY_FIELDS + extra, status_rows)
    # Release large raw aggregates before streaming the native annotations.
    del event_rows, summary, aggregate
    classified_counts, classification = annotate_export(pending, complete_cohort, args.control_match_window, read_exclusions(args.exclude_libraries))
    output_counts.update(classified_counts)
    manifest = {"schema": "dna-fusion-screen-v2", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "script_version": VERSION, "script_sha256": script_sha, "pysam": pysam.__version__, "assembly": "GRCh38/hg38",
        "evidence_source_script_sha256": script_sha, "classification": classification,
        "classification_artifacts": {name: {"sha256": digest(pending / name)} for name in ["classification.json", "fusion_candidates_classified.html"]},
        "annotation": str(annotation), "annotation_sha256": annotation_sha,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "completed_libraries": len(completed), "expected_libraries": len(inventory), "cohort_complete": complete_cohort,
        "outputs": {name: {"rows": count, "sha256": digest(pending / name)} for name, count in output_counts.items()},
        "scope": INTERPRETATION, "recurrence_unit": "sequencing library and explicitly linked specimen; not independent patient",
        "limitations": ["Absence of candidates does not exclude a fusion at low DNA coverage.",
            "SA tags and discordant pairs may reflect mapping, repeat, library or FFPE artifacts.",
            "Pairs alone are excluded from the recurrent split-supported candidate table.",
            "Gene bodies must contain both breakends; intergenic regulatory rearrangements are not captured.",
            "Nearby rearrangements below min_intrachrom_distance and large unaligned query gaps are filtered.",
            "Annotations and alignments are not experimental fusion validation."]}
    write_json(pending / "run_manifest.json", manifest)
    destination = folder / ("run-" + stamp); pending.rename(destination)
    link = folder / "latest"
    if link.exists() and not link.is_symlink():
        raise ValueError(f"Refusing to replace a non-symlink directory: {link}")
    temporary_link = folder / (".latest-" + stamp); temporary_link.symlink_to(destination.name, target_is_directory=True)
    os.replace(temporary_link, link)
    write_json(folder / "latest_run.json", {"directory": str(destination), "cohort_complete": complete_cohort})
    return destination




def read_exclusions(path):
    if path is None:return set()
    with path.open(newline="") as handle:return {r["library_id"] for r in csv.DictReader(handle, delimiter="\t")}


def reclassify_verified_export(source, folder, args, script_sha):
    """Apply current classification to a checksum-verified completed evidence export."""
    source = source.expanduser().resolve()
    original = json.loads((source / "run_manifest.json").read_text())
    required = ("fusion_evidence_complete.csv", "sample_fusion_candidates.csv", "sample_status.csv",
                "sample_inventory.csv", "gene_pair_evidence.csv", "recurrent_fusion_candidates.csv")
    for name in required:
        if digest(source / name) != original["outputs"][name]["sha256"]:
            raise ValueError("Input export checksum mismatch: " + name)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    pending = folder / (".export-" + stamp); pending.mkdir()
    for name in required:
        # The event/status tables are replaced atomically when enriched; originals
        # are immutable. Complete evidence and other raw tables remain byte-identical.
        try: os.link(source / name, pending / name)
        except OSError: shutil.copy2(source / name, pending / name)
    with (pending / "sample_status.csv").open(newline="") as handle:
        reader = csv.DictReader(handle); fields = reader.fieldnames; statuses = list(reader)
    old_prefix = str(PAPER / "fusion_analysis") + "/"
    for row in statuses:
        value = row.get("cache_database", "")
        if value.startswith(old_prefix):
            row["cache_database"] = str(Path(__file__).resolve().parent / value[len(old_prefix):])
    write_csv(pending / "sample_status.tmp.csv", fields, statuses)
    (pending / "sample_status.tmp.csv").replace(pending / "sample_status.csv")
    counts = {name: original["outputs"][name]["rows"] for name in required}
    enriched, classification = annotate_export(pending, original["cohort_complete"], args.control_match_window, read_exclusions(args.exclude_libraries))
    counts.update(enriched)
    manifest = dict(original)
    manifest.update(schema="dna-fusion-screen-v2", script_version=VERSION,
        script_sha256=script_sha, created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        evidence_source_script_sha256=original.get("evidence_source_script_sha256", original["script_sha256"]),
        classification=classification,
        reclassification={"source_export":str(source), "source_manifest_sha256":digest(source / "run_manifest.json"),
            "source_outputs":original["outputs"], "full_bam_rescan":False,
            "reason":"Native good/strong labels and control/repeated-alignment review flags; original read evidence retained."},
        outputs={name:{"rows":n, "sha256":digest(pending / name)} for name,n in counts.items()},
        classification_artifacts={name:{"sha256":digest(pending / name)} for name in ["classification.json", "fusion_candidates_classified.html"]})
    write_json(pending / "run_manifest.json", manifest)
    destination = folder / ("run-" + stamp); pending.rename(destination)
    latest = folder / "latest"
    if latest.exists() and not latest.is_symlink():raise ValueError("Refusing to replace a non-symlink latest directory")
    link = folder / (".latest-" + stamp); link.symlink_to(destination.name, target_is_directory=True); link.replace(latest)
    write_json(folder / "latest_run.json", {"directory":str(destination), "cohort_complete":original["cohort_complete"]})
    print("Classified verified evidence:", destination, flush=True)
    print("Good:", classification["label_counts"].get("good_candidate",0), "Strong:", classification["label_counts"].get("strong_candidate",0), flush=True)
    return 0 if original["cohort_complete"] else 2


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--paper", type=Path, default=PAPER)
    p.add_argument("--annotation", type=Path, default=Path("LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt"))
    p.add_argument("--annotation-format", choices=("refgene", "gtf"), default="refgene")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Optional CSV: collection,sample,bam[,specimen_id,role]; relative BAMs resolve beside the manifest")
    source.add_argument("--bam-folder", type=Path, help="Folder directly containing final coordinate-sorted BAMs; pair with --collection")
    p.add_argument("--collection", choices=tuple(COLLECTIONS), help="Platform/preservation for --bam-folder; determines read filters and metadata aliases")
    p.add_argument("--outdir", type=Path, help="Report directory; defaults to results/<collection> for a BAM folder, or results for the full inventory")
    p.add_argument("--reclassify-export", type=Path, help="Reclassify a verified evidence export without another full BAM scan")
    p.add_argument("--exclude-libraries", type=Path, help="TSV with library_id: exclude from good/strong summaries and control comparisons, retaining the raw audit evidence")
    p.add_argument("--control-match-window", type=int, default=500, help="Maximum combined breakend span for cross-library control comparisons")
    p.add_argument("--inventory-only", action="store_true", help="List all libraries and readiness; do not scan reads")
    p.add_argument("--use-raw-ont-bams", action="store_true", help="Allow a single existing modified_bam when a new ONT alignment does not yet exist")
    p.add_argument("--watch", action="store_true", help="Recheck pending alignments and update reports until all libraries are screened")
    p.add_argument("--poll-seconds", type=float, default=300)
    p.add_argument("--stable-seconds", type=float, default=60, help="Minimum age for externally supplied BAM/index")
    p.add_argument("--threads", type=int, default=1, help="BAM decompression threads; samples are scanned serially")
    p.add_argument("--min-mapq", type=int, default=30)
    p.add_argument("--min-anchor-illumina", type=int, default=30)
    p.add_argument("--min-anchor-ont", type=int, default=100)
    p.add_argument("--max-query-overlap", type=int, default=30)
    p.add_argument("--max-query-gap", type=int, default=1000)
    p.add_argument("--min-intrachrom-distance", type=int, default=10000)
    p.add_argument("--breakpoint-window", type=int, default=500, help="Maximum span on each breakend within one sample event")
    p.add_argument("--min-split-reads", type=int, default=2)
    p.add_argument("--min-total-templates", type=int, default=3, help="Alternative support: at least one split template plus this many total distinct templates")
    p.add_argument("--min-pair-templates", type=int, default=3)
    p.add_argument("--include-duplicates", action="store_true")
    p.add_argument("--include-alt-contigs", action="store_true")
    p.add_argument("--rescan", action="store_true", help="Regenerate cached full scans")
    p.add_argument("--no-progress", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for key in ("threads", "min_anchor_illumina", "min_anchor_ont", "min_split_reads", "min_total_templates", "min_pair_templates"):
        if getattr(args, key) < 1: raise ValueError(f"--{key.replace('_', '-')} must be positive")
    for key in ("stable_seconds", "max_query_overlap", "max_query_gap", "min_intrachrom_distance", "breakpoint_window", "control_match_window"):
        if getattr(args, key) < 0: raise ValueError(f"--{key.replace('_', '-')} cannot be negative")
    if not 0 <= args.min_mapq < 255 or args.poll_seconds < 1:
        raise ValueError("Require 0 <= min-mapq < 255 and poll-seconds >= 1")
    if args.reclassify_export and (args.rescan or args.watch or args.inventory_only or args.manifest or args.bam_folder):
        raise ValueError("--reclassify-export cannot be combined with scan/input-selection modes")
    if args.rescan and args.watch:
        raise ValueError("Use --rescan for a single pass; --watch already reuses verified scans")
    if bool(args.bam_folder) != bool(args.collection):
        raise ValueError("Supply --bam-folder and --collection together")
    if args.use_raw_ont_bams and (args.bam_folder or args.manifest):
        raise ValueError("--use-raw-ont-bams applies only to automatic full-inventory discovery")
    if args.bam_folder: args.bam_folder = args.bam_folder.expanduser().resolve()
    args.paper = args.paper.expanduser().resolve()
    args.outdir = (args.outdir or Path(__file__).resolve().parent / "results" / (args.collection or "")).expanduser().resolve()
    if args.bam_folder and (args.outdir == args.bam_folder or args.outdir.is_relative_to(args.bam_folder)):
        raise ValueError("Keep fusion reports outside the input BAM folder")
    if args.manifest: args.manifest = args.manifest.expanduser().resolve()
    if args.outdir == args.paper or args.outdir.is_relative_to(args.paper / "raw_data") or args.outdir.is_relative_to(args.paper / "oncotracer_outputs"):
        raise ValueError("Keep fusion reports separate from raw reads and OncoTracer results")
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / ".scan.lock").open("a") as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc: raise ValueError("Another fusion screen is using this output directory") from exc
        if args.reclassify_export:
            return reclassify_verified_export(args.reclassify_export, args.outdir, args, digest(Path(__file__).resolve()))
        annotation = args.annotation.expanduser().resolve()
        genes = None if args.inventory_only else Genes.load(annotation, args.annotation_format)
        annotation_sha = "" if args.inventory_only else digest(annotation)
        script_sha = digest(Path(__file__).resolve())
        cache = args.outdir / ".cache"
        if not args.inventory_only: cache.mkdir(exist_ok=True)
        last_snapshot = None
        while True:
            inventory = discover(args.paper, args.manifest, args.use_raw_ont_bams, args.bam_folder, args.collection)
            for row in inventory: row.update(readiness(row, args.stable_seconds))
            if args.inventory_only:
                temporary = args.outdir / ".sample_inventory.tmp.csv"
                write_csv(temporary, INVENTORY_FIELDS, inventory); os.replace(temporary, args.outdir / "sample_inventory.csv")
                print(json.dumps({"libraries": len(inventory), "ready": sum(r['status'] == 'ready' for r in inventory),
                                  "inventory": str(args.outdir / 'sample_inventory.csv'), "read_scan_started": False}, indent=2))
                return 0
            completed = {}
            for row in tqdm(inventory, desc="Sequencing libraries", unit="library", disable=args.no_progress):
                if row["status"] != "ready": continue
                row.update(readiness(row, args.stable_seconds))
                if row["status"] != "ready": continue
                try:
                    completed[row["library_id"]] = scan_sample(row, genes, args, cache, annotation_sha, script_sha)
                except (OSError, ValueError, sqlite3.Error, pysam.SamtoolsError) as exc:
                    row.update(status="scan_failed", reason=str(exc)[:1000])
                    tqdm.write(f"{row['library_id']}: scan failed; partial evidence excluded: {exc}", file=sys.stderr)
            snapshot = json.dumps([(r["library_id"], r["status"], r["reason"],
                str(completed[r["library_id"]][0]) if r["library_id"] in completed else "") for r in inventory])
            if snapshot != last_snapshot:
                destination = export_results(args.outdir, inventory, completed, args, annotation, annotation_sha, script_sha)
                print(f"Screened {len(completed)}/{len(inventory)} libraries. Reports: {destination}", flush=True)
                last_snapshot = snapshot
            if len(completed) == len(inventory): return 0
            failed = [r for r in inventory if r["status"] in ("scan_failed", "invalid_bam", "invalid_index")]
            if failed or not args.watch:
                print("Incomplete cohort: see sample_status.csv. Missing/failed samples are not negative fusion screens.", file=sys.stderr)
                return 2
            print(f"Waiting {args.poll_seconds:g} seconds for pending alignments. Ctrl+C stops this screen only.", flush=True)
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed fusion scans remain cached; OncoTracer jobs were not changed.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Fusion screen: {exc}", file=sys.stderr)
        raise SystemExit(1)
