"""Independent clinical and specimen-domain gates for ONT model execution/reporting."""
from paper_data import DATA,read_table
CNS_TERMS=('astrocytoma','glioblastoma','glioma','spinal cord','craniospinal','intramedullary','pineal','ependymoma','schwannoma')
BLOOD_TERMS=('pbmc','peripheral blood','blood / bone marrow','bone marrow','cfdna')
def cns_context(row):
 dx=row.get('clinical_diagnosis','').lower()
 # CNS1 in ALL is staging, not a CNS tumour or tissue designation.
 return row.get('specimen_compartment','')=='CNS tissue' or any(x in dx for x in CNS_TERMS)
def blood_specimen(row):
 text=' '.join(row.get(k,'') for k in ['specimen_compartment','specimen_type']).lower()
 return any(x in text for x in BLOOD_TERMS)
def sturgeon_eligible(row):
 if row.get('collection','ONT')!='ONT' or row.get('analysis_role')=='control' or blood_specimen(row):return False
 dx=row.get('clinical_diagnosis','').lower()
 if any(x in dx for x in ('leukemia','lymphoblastic','lymphoma')):return False
 return cns_context(row)
def marlin_eligible(row):
 # Non-CNS methylomes remain exploratory when clinical diagnosis is unresolved;
 # controls are comparators. Neither a predicted class nor a score establishes disease.
 return row.get('collection','ONT')=='ONT' and not cns_context(row)
def model_eligible(row,model):
 if model=='MARLIN':return marlin_eligible(row)
 if model=='Sturgeon':return sturgeon_eligible(row)
 raise ValueError('Unknown classifier: '+model)
def exclusion_reason(row,model):
 if model_eligible(row,model):return ''
 if row.get('collection','ONT')!='ONT':return 'No ONT methylome input'
 if model=='MARLIN' and cns_context(row):return 'MARLIN excluded: CNS diagnosis or CNS tissue'
 if model=='Sturgeon' and (blood_specimen(row) or row.get('analysis_role')=='control'):return 'Sturgeon excluded: blood/marrow/PBMC specimen or control'
 return 'Sturgeon excluded: no documented CNS tumour/site'
def eligible_ids(model='Sturgeon'):
 return {r['library_id'] for r in read_table(DATA/'library_metadata.tsv') if model_eligible(r,model)}
