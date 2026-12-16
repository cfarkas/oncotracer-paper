"""Paths, fixed policy and read-pattern likelihood for the refinement experiment."""
from benchmark_common import *
import numpy as np
BASE=ROOT/'refinement'
SC=ROOT/'single_cell'
POLICY=load_json(BASE/'inputs/policy.json')
RAW=ROOT/'raw_data/single_cell_methylomes'

def adult_records():
 rows=[r for r in load_json(SC/'inputs/geo_resource_catalog.json')['resources'] if r['resource']=='farlik2016' and r['tissue'] in ('peripheral_blood','bone_marrow')]
 return [dict(r,label={'HSCbm':'HSC','MPPbm':'MPP'}.get(r['cell_type'],r['cell_type'])) for r in rows]

def reference_split(records):
 # Reserve the donor with the fewest profiles so training single cells stay intact.
 # A donor ID is only claimed to be consistent within its published category.
 labels=sorted({r['label'] for r in records});train=[];test=[]
 for label in labels:
  ix=[i for i,r in enumerate(records) if r['label']==label]
  donors=sorted({records[i]['donor'] for i in ix})
  if len(donors)<2:raise ValueError('No donor holdout for '+label)
  chosen=min(donors,key=lambda d:(sum(records[i]['donor']==d for i in ix),-int(d)))
  test.extend(i for i in ix if records[i]['donor']==chosen)
  train.extend(i for i in ix if records[i]['donor']!=chosen)
 return np.array(train),np.array(test),labels
