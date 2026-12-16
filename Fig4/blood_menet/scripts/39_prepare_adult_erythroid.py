#!/usr/bin/env python3
"""Admit published adult cultured erythroblast betas for broad-lineage fitting only.

GSE56491 contains twelve adult and twelve fetal profiles. Adult profiles share one
study group; donor independence is unresolved. Cultured erythroblasts do not have
validated matching fine-subtype labels and are excluded from fine training.
"""
import argparse, csv, gzip, json
from pathlib import Path
import numpy as np
import pandas as pd
from retraining_common import ROOT, FROZEN, load_npz, stamp, sha, write_json, write_tsv, now

SOURCE = ROOT / 'blood_menet/retrained_20261123'
DEFAULT = ROOT / 'blood_menet/retrained_20261125'
MATRIX_URL = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE56nnn/GSE56491/matrix/GSE56491_series_matrix.txt.gz'

def parse_header(path):
    meta = {}
    with gzip.open(path, 'rt') as handle:
        for line_no, line in enumerate(handle):
            fields = next(csv.reader([line], delimiter='\t'))
            if not fields:continue
            if fields[0] == '!series_matrix_table_begin':
                return meta, line_no + 1
            if fields[0].startswith('!Sample_'):
                meta.setdefault(fields[0], []).append(fields[1:])
    raise ValueError('Missing GEO matrix table')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT)
    args=ap.parse_args(); out=args.output.resolve()
    matrix=out/'inputs/GSE56491_series_matrix.txt.gz'
    metadata=out/'provenance/GSE56491_metadata.soft'
    raw=ROOT/'blood_menet/reference_correction_20261124/raw_data/GSE56491/GSE56491_methylated_unmethylated_signals.txt.gz'
    probe=FROZEN/'cache/probe_coordinates.npz'
    for p in [matrix,metadata,raw,probe,SOURCE/'inputs/references.npz']:
        if not p.is_file():raise ValueError('Required audited input absent: '+str(p))
    receipt=out/'provenance/adult_erythroid_preparation.json'
    identity=dict(script=stamp(__file__),matrix=stamp(matrix),metadata=stamp(metadata),raw=stamp(raw),mapping=stamp(probe),original=stamp(SOURCE/'inputs/references.npz'))
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['inputs']!=identity:raise ValueError('Preparation inputs changed; use a new output')
        for entry in old['outputs']:
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Prepared output changed')
        print('Verified completed reference preparation',flush=True);return
    meta,skip=parse_header(matrix)
    ids=meta['!Sample_geo_accession'][0];titles=meta['!Sample_title'][0]
    chars=list(zip(*meta['!Sample_characteristics_ch1']))
    selected=[i for i,c in enumerate(chars) if 'developmental stage: adult' in c and 'tissue: Bone marrow' in c]
    if len(selected)!=12 or len(ids)!=24:raise ValueError('Unexpected adult/fetal structure')
    if not all('ARRm V1.1.0' in meta['!Sample_data_processing'][0][i] for i in selected):raise ValueError('Normalization differs')
    chosen=[ids[i] for i in selected]
    mapping=load_npz(probe); lookup=dict(zip(mapping['probe'],mapping['feature']))
    # Input probes are the previously audited unique reference-confirmed hg38 dyads.
    if len(set(mapping['probe']))!=len(mapping['probe']):raise ValueError('Duplicated mapped probe')
    base=load_npz(SOURCE/'inputs/references.npz'); width=len(base['features'])
    sums=np.zeros((len(selected),width),np.float64);counts=np.zeros_like(sums,dtype=np.int32)
    # Detection P values come from the corresponding original signals, not beta reconstruction.
    with gzip.open(raw,'rt') as f: raw_header=next(f).split()
    pcols=[f'BM{titles[i].rsplit("rep",1)[1]}_detection_Pval' for i in selected]
    # Assert source schema instead of guessing whether names use underscores or spaces.
    if not all(c in raw_header for c in pcols):
        raise ValueError('Detection-P columns differ: '+repr(raw_header[:10]))
    detection=pd.read_csv(raw,sep=r'\s+',usecols=[raw_header[0],*pcols],index_col=0)
    if detection.index.duplicated().any():raise ValueError('Duplicated source probe')
    seen=set();total=0;passed=np.zeros(len(selected),int);out_of_range=np.zeros(len(selected),int)
    for frame in pd.read_csv(matrix,sep='\t',skiprows=skip,comment='!',usecols=['ID_REF',*chosen],chunksize=25000):
        probes=frame['ID_REF']; total+=len(frame)
        if probes.duplicated().any() or seen.intersection(probes):raise ValueError('Duplicated normalized probe')
        seen.update(probes)
        index=probes.map(lookup);keep=index.notna();ii=index[keep].to_numpy(int)
        d=detection.reindex(probes[keep])
        for j,sid in enumerate(chosen):
            b=pd.to_numeric(frame.loc[keep,sid],errors='coerce').to_numpy()
            p=pd.to_numeric(d[pcols[j]],errors='coerce').to_numpy()
            outside=np.isfinite(b)&((b<0)|(b>1));out_of_range[j]+=outside.sum()
            good=np.isfinite(b)&~outside&np.isfinite(p)&(p<.05)
            np.add.at(sums[j],ii[good],b[good]);np.add.at(counts[j],ii[good],1);passed[j]+=good.sum()
    if np.any(out_of_range>100):raise ValueError('Unexpectedly many nonphysical normalized beta values')
    if total!=402818:raise ValueError('Unexpected normalized CpG count: '+str(total))
    beta=np.divide(sums,counts,out=np.full(sums.shape,np.nan),where=counts>0).astype(np.float32)
    if np.any((counts>0).sum(1)<50000):raise ValueError('Insufficient mapped regions')
    manifest=[]
    for j,i in enumerate(selected):
        manifest.append(dict(id=ids[i],title=titles[i],study='GSE56491',group='GSE56491:whole_study',
            broad='Erythroid progenitor',fine='',role='auxiliary_broad_only',fold=-2,
            kind='adult_cultured_erythroblast',developmental_stage='adult',tissue='Bone marrow',
            label_scope='Broad erythroid lineage only; historical key Erythroid progenitor is retained for paired comparison',
            fine_label_justification='None: differentiated cultured erythroblasts are not primary erythroid progenitor fine-label truth',
            donor_independence='Unresolved; all 12 kept together, auxiliary fitting only',
            excluded_out_of_range=int(out_of_range[j]),normalized_CpGs=int(passed[j]),observed_regions=int((counts[j]>0).sum()),matrix_url=MATRIX_URL))
    result={k:v.copy() for k,v in base.items()}
    result['beta']=np.concatenate([base['beta'],beta]);result['observations']=np.concatenate([base['observations'],counts.astype(np.float32)])
    for key in ['id','broad','fine','study','group','fold','role','kind']:
        result[key]=np.concatenate([base[key],np.array([r[key] for r in manifest])])
    if not np.array_equal(result['beta'][:len(base['beta'])],base['beta'],equal_nan=True):raise AssertionError('Original beta changed')
    for name in ['inputs','source_data','provenance']:(out/name).mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'inputs/references.npz',**result)
    write_tsv(out/'inputs/additional_reference_manifest.tsv',manifest)
    outputs=[stamp(out/'inputs/references.npz'),stamp(out/'inputs/additional_reference_manifest.tsv')]
    write_json(receipt,dict(completed_at=now(),inputs=identity,outputs=outputs,profiles_added=12,
        broad_training_profiles=int((base['role']=='train').sum()+12),fine_profiles_added=0,
        normalized_probe_rows=total,metadata_reported_probe_rows=402819,metadata_row_discrepancy=1,out_of_range_values_excluded=out_of_range.tolist(),reference_betas_imputed=False,patient_calls_changed=False,
        broad_taxonomy_coarsening='Erythroid lineage; cultured origin retained. Do not claim progenitor stage resolution.',
        aggregation='Unweighted mean of observed, detection-P<0.05, author-normalized, uniquely mapped CpG betas per 1kb region; counts are observed probes, not read depth.',
        new_external_test=False))
    print('Prepared',len(manifest),'adult cultured erythroblast profiles; broad-only auxiliary training',flush=True)

if __name__=='__main__':main()
