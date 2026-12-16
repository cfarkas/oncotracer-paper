#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=analyses/depth_benchmark/paired
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -O3 -std=c++17 analyses/depth_benchmark/scripts/template_depth.cpp $(pkg-config --cflags --libs htslib) -Wl,-rpath,"$(pkg-config --variable=libdir htslib)" -o "$tmp"/sample
fasta=$(PYTHONPATH=Fig5/scripts Fig4/env/bin/python -c 'from blast_sites import FASTA;print(FASTA)')
pids=()
for id in LocalStudy50e53f19b747ad4e LocalStudy1faa992886c2b1a6 LocalStudyb08ecfc87cf481fc LocalStudy2c99b75a6094aee3 LocalStudyc9d9311b8584d7fe LocalStudy7d484e0727ea687c LocalStudyec74a0b612eee283; do
    bam="oncotracer_outputs/Illumina_Fresh/results/01_samurai_illumina/markduplicates/""$id""_markdup.bam"
    "$tmp"/sample "$bam" "$fasta" >"$tmp/$id.tsv" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
mv "$tmp"/*.tsv "$out"/
