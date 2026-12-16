#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Independent neonatal erythroid challenge using already downloaded GEO tables.

GSE68456 is validation-only. Native ONT coverage masks are imposed on normalized
array profiles. Nucleated neonatal RBCs challenge erythroid recognition, not
adult-marrow fractions, adult erythroid maturation labels, or AML blast truth.
"""
import argparse,gzip,json,re,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from retraining_common import module,load_npz,stamp,write_json,now,FINE_PARENT
import reference_correction_model as correction
RUN=module('24_compare_tape_nnls.py','erythroid_challenge_api')
HOLD=module('29_assess_new_normal_holdout.py','erythroid_mixture_api')
DEFAULT=RUN.ROOT/'blood_menet/reference_correction_20261124'
LABELS={x:x for x in ['B cell','CD4 T cell','CD8 T cell','Granulocyte','Monocyte','NK cell']}
LABELS['RBC nRBC']='Erythroid progenitor'


def publication(path):
    pmids=[]
    with gzip.open(path,'rt') as f:
        for line in f:
            if line.startswith('^SAMPLE'):break
            if line.startswith('!Series_pubmed_id = '):pmids.append(line.strip().split(' = ',1)[1])
    return pmids


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    raw=RUN.ROOT/'blood_menet/metadata/GSE68456_family.soft.gz'
    ix=np.unique(np.concatenate([load_npz(out.parent/'models'/f'{task}_final.npz')['ix'] for task in ['broad','fine']]))
    mapping=load_npz(RUN.ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz')
    table=pd.DataFrame({k:mapping[k] for k in ['probe','feature','chrom','anchor']})
    table=table[table.feature.isin(ix)].sort_values('probe').drop_duplicates(['chrom','anchor'])
    loc={int(v):i for i,v in enumerate(ix)};lookup=dict(zip(table.probe,table.feature.map(loc)))
    arrays=[];counts=[];records=[];sample={};sums=None;den=None;active=False;header=None;seen=set();rejected=0;total=0
    def finish():
        if sums is not None:
            donor=re.search(r'_ind(\d+)$',sample['title'])
            if donor is None:raise ValueError('Unresolved donor '+sample['id'])
            arrays.append(sums.copy());counts.append(den.copy())
            records.append(dict(sample=sample['id'],title=sample['title'],donor='GSE68456:ind'+donor[1],
                                broad=LABELS[sample['cell type']],source_cell_type=sample['cell type'],
                                tissue='cord blood',role='validation_only'))
    with gzip.open(raw,'rt') as f:
        for line in f:
            if line.startswith('^SAMPLE = '):
                finish();sample={'id':line.strip().split(' = ')[1]};sums=den=None;active=False;seen=set()
            elif line.startswith('!Sample_title = '):sample['title']=line.strip().split(' = ',1)[1]
            elif line.startswith('!Sample_characteristics_ch1 = '):
                k,_,v=line.strip().split(' = ',1)[1].partition(': ');sample[k.lower()]=v
            elif line.startswith('!sample_table_begin'):
                active=sample.get('facs strategy','').startswith('Stringent') and sample.get('cell type') in LABELS
                if active:sums=np.zeros(len(ix));den=np.zeros(len(ix),np.int32);header=None
            elif line.startswith('!sample_table_end'):active=False
            elif active:
                fields=line.rstrip('\n').split('\t')
                if header is None:
                    header=fields
                    if header!=['ID_REF','VALUE','Detection Pval']:raise ValueError('Unexpected processed table '+str(header))
                    continue
                probe=fields[0]
                if probe not in lookup:continue
                if probe in seen:raise ValueError('Duplicate probe in sample table')
                seen.add(probe);total+=1
                try:b,p=float(fields[1]),float(fields[2])
                except (ValueError,IndexError):rejected+=1;continue
                if not np.isfinite(b) or not 0<=b<=1 or not np.isfinite(p) or p>=.05:
                    rejected+=1;continue
                j=lookup[probe];sums[j]+=b;den[j]+=1
        finish()
    if len(records)!=47:raise ValueError('Unexpected stringent-FACS profile count: '+str(len(records)))
    if sum(r['broad']=='Erythroid progenitor' for r in records)!=7:raise ValueError('Missing erythroid profiles')
    sums=np.array(arrays);den=np.array(counts)
    beta=np.divide(sums,den,out=np.full_like(sums,np.nan),where=den>0).astype(np.float32)
    current=load_npz(RUN.SOURCE/'inputs/references.npz')
    if set(current['id'])&set(r['sample'] for r in records):raise ValueError('GSM overlap with existing input')
    audit=[]
    for study in sorted(set(current['study'])):
        path=RUN.ROOT/'blood_menet/metadata'/f'{study}_family.soft.gz'
        pmids=publication(path)
        if '26366232' in pmids:raise ValueError('Publication overlap with fitting or previous test inputs')
        audit.append(dict(study=str(study),pmids=pmids,publication_overlap=False))
    path=out/'references.npz'
    np.savez_compressed(path,beta=beta,observations=den,ix=ix,
        samples=np.array([r['sample'] for r in records]),donors=np.array([r['donor'] for r in records]),
        broad=np.array([r['broad'] for r in records]))
    pd.DataFrame(records).to_csv(out/'samples.tsv',sep='\t',index=False)
    write_json(out/'prepared.json',dict(prepared_at=now(),source=stamp(raw),source_study='GSE68456',PMID='26366232',
        profiles=len(records),individual_identifiers=len(set(r['donor'] for r in records)),erythroid_profiles=7,
        expected_design_profiles=48,available_stringent_profiles=47,
        missing_profile_note='GEO describes 48 stringent profiles; 47 deposited sample tables are available and used. No sample was imputed.',
        processed_values='Deposited beta values: background/color/SWAN/surrogate-variable normalization by study authors.',
        admission='Stringent FACS only; original nRBC label mapped to broad erythroid for a neonatal domain-shift challenge.',
        exclusions='All 15 standard-FACS profiles excluded; mature RBCs have no nuclear genome and are not the target.',
        processed_probe_observations=total,failed_probe_observations=rejected,unique_CpG_mapping=stamp(RUN.ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz'),
        minimum_observed_regions=int((den>0).sum(1).min()),training_overlap_audit=audit,
        diagnostic_SNP_donor_identity_check_performed=False,training_used=False,model_selection_used=False,
        output=stamp(path),script=stamp(__file__)))
    return load_npz(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=DEFAULT);ap.add_argument('--device',default='cpu')
    a=ap.parse_args();root=a.output;out=root/'erythroid_challenge';out.mkdir(parents=True,exist_ok=True)
    if (out/'assessment.json').exists():raise SystemExit('Completed challenge is immutable.')
    selection=json.loads((root/'selection_locked.json').read_text())
    screen=json.loads((root/'screen_locked.json').read_text())
    # Register the challenge before reading any beta values.
    write_json(out/'protocol.json',dict(created_at=now(),selection=stamp(root/'selection_locked.json'),
        screen=stamp(root/'screen_locked.json'),reference_only=False,validation_only=True,
        series='GSE68456',methods=['tuned_NNLS','neural_weighting_NNLS','selected_reference_correction'],
        task='broad',mixtures_per_donor=32,seed=20261126,
        caveat='Neonatal nRBC versus adult erythroid-progenitor reference; synthetic mixtures, not known native ONT mixtures.'))
    start=time.monotonic();torch.set_num_threads(4)
    ref=prepare(out) if not (out/'prepared.json').exists() else load_npz(out/'references.npz')
    s=load_npz(root/'models/broad_final.npz');s['classes']=s['classes'].tolist()
    patient=load_npz(RUN.SOURCE/'inputs/patients.npz')
    data=HOLD.make_cases(ref,patient,s,20261126,32)
    recipe=pd.read_csv(RUN.NNLS/'source_data/final_recipes.tsv',sep='\t').query('task=="broad"').iloc[0].recipe
    predictions={'tuned_NNLS':RUN.nnls_predictions(data,s,recipe)}
    model=RUN.build_model('neural_weighting',s,a.device)
    folder=RUN.DEFAULT/'models/broad_final_neural_weighting'
    model.load_state_dict(torch.load(folder/'weights.pt',map_location=a.device,weights_only=True))
    config=argparse.Namespace(batch_size=64,device=a.device)
    pred,residual=RUN.raw_predict(model,data,s,config);pred[np.asarray(residual)>2e-5]=np.nan
    predictions['neural_weighting_NNLS']=pred
    predictions['selected_reference_correction']=correction.predict(s,data,selection['final_recipes']['broad'])[0]
    rows=[];summaries=[];state_rows=[];e=s['classes'].index('Erythroid progenitor')
    for method,pred in predictions.items():
        error,valid,reason=RUN.total_errors(pred,data,s)
        absent=valid&(data['y'][:,e]==0);present=valid&(data['y'][:,e]>=.1)
        threshold=screen['thresholds']['broad']['Erythroid progenitor'] if method=='selected_reference_correction' else .05
        summary=dict(method=method,attempts=len(pred),evaluable=int(valid.sum()),median_TV=float(np.median(error)),
          mean_TV=float(error.mean()),p90_TV=float(np.quantile(error,.9)),erythroid_negative_cases=int(absent.sum()),
          erythroid_false_positive_rate_5pct=float((pred[absent,e]>.05).mean()),
          erythroid_positive_cases_true_ge_10pct=int(present.sum()),erythroid_positive_MAE=float(np.abs(pred[present,e]-data['y'][present,e]).mean()),
          erythroid_sensitivity_at_5pct=float((pred[present,e]>.05).mean()),screening_threshold=threshold,
          erythroid_FPR_at_screen_threshold=float((pred[absent,e]>threshold).mean()),
          erythroid_sensitivity_at_screen_threshold=float((pred[present,e]>threshold).mean()))
        summaries.append(summary);print(summary,flush=True)
        for j in range(len(pred)):
            row=dict(method=method,donor=str(data['donor'][j]),sample=str(data['sample'][j]),replicate=int(data['replicate'][j]),
                     evaluable=bool(valid[j]),total_variation=float(error[j]))
            for k,c in enumerate(s['classes']):row['true_'+c]=float(data['y'][j,k]);row['predicted_'+c]=float(pred[j,k])
            rows.append(row)
    pd.DataFrame(rows).to_csv(out/'predictions.tsv',sep='\t',index=False)
    pd.DataFrame(summaries).to_csv(out/'comparison.tsv',sep='\t',index=False)
    np.savez_compressed(out/'observations.npz',**data)
    write_json(out/'assessment.json',dict(completed_at=now(),elapsed_seconds=time.monotonic()-start,
      peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,CPU_threads=4,GPU_used=a.device.startswith('cuda'),
      comparison=stamp(out/'comparison.tsv'),predictions=stamp(out/'predictions.tsv'),observations=stamp(out/'observations.npz'),
      script=stamp(__file__),no_model_refitting=True,fine_subtype_truth_available=False,independent_adult_marrow_validation=False))

if __name__=='__main__':main()
