"""Explicit interfaces between single-cell references and conservative inference."""
from benchmark_common import *
SC=ROOT/'single_cell'
def combined_atlases():
 original=load_json(BENCH/'inputs/atlas_manifest.json');path=SC/'inputs/atlas_manifest.json'
 return original+(load_json(path) if path.exists() else [])
def extend_partitions(parts):
 # Zhou's labelled MAIT cells are not forced into a CD4/CD8 identity.
 parts['B_naive_memory']['maps']['sc_zhou_pbmc12']=[['c7-b1'],['c7-b4']]
 z=[a for a in combined_atlases() if a['id']=='sc_zhou_cns38']
 if z:
  cells=z[0]['cells'];exc=[c for c in cells if c.startswith('c10-')];inh=[c for c in cells if c.startswith('c16-')]
  parts['Glial_types']['maps']['sc_zhou_cns38']=[['c31-b0'],['c14-b0','c14-b1','c14-b3','c14-b4'],['c14-b2']]
  parts['Neuronal_types']['maps']['sc_zhou_cns38']=[inh,exc]
  parts['Neuronal_subclasses']=dict(domain='CNS',parent='Neuronal',labels=['Excitatory neuron-like','SNCG neuron-like','VIP neuron-like','LAMP5 neuron-like','PVALB neuron-like','SST neuron-like'],maps={'sc_zhou_cns38':[exc,['c16-b0','c16-b13'],['c16-b1','c16-b8','c16-b10'],['c16-b7','c16-b9','c16-b11'],['c16-b2','c16-b4','c16-b12'],['c16-b3','c16-b5','c16-b6']]})
 parts['T_CD4_CD8_other']=dict(domain='blood',parent='T',labels=['CD4 T','CD8 T','MAIT-like T'],maps={'sc_zhou_pbmc12':[['c1-b8','c15-b0','c15-b1'],['c1-b12','c15-b2','c15-b3'],['c1-b13']]})
 parts['NK_CD16_CD56']=dict(domain='blood',parent='NK',labels=['CD16 NK','CD56 NK'],maps={'sc_zhou_pbmc12':[['c27-b3'],['c27-b5']]})
 parts['T_CD4_CD8']['maps']['sc_amethyst_pbmc6']=[['T_CD4+'],['T_CD8+']]
 parts['T_CD4_CD8']['maps']['sc_farlik_marrow']=[['CD4'],['CD8']]
 # Only maps whose complete source panel was actually prepared are active.
 available={a['id'] for a in combined_atlases()}
 for spec in parts.values():spec['maps']={k:v for k,v in spec['maps'].items() if k in available}
 return parts
