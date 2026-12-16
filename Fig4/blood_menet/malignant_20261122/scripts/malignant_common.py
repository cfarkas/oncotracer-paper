"""Auditable disease and assay screening; these are collection labels, not purity truth."""
import csv,datetime,gzip,hashlib,json,re,sqlite3
from pathlib import Path
import urllib.parse
BASE=Path(__file__).resolve().parents[1]
FIG4=BASE.parents[1]
OLD_DB=FIG4/"blood_menet/collection.sqlite"
DEFAULT_DESTINATION=Path("LocalDiskc8b758b334f7610f/Fig4_methylome_data/Fig4/raw_data/malignant_methylomes_additional_1TB")
ADDITIONAL_BYTES=1_000_000_000_000
COMPLETE={"downloaded","archived","reused_existing"}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
 return h.hexdigest()
def write_json(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(p)
def write_tsv(path,rows,fields=None):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
 if not rows and fields is None:raise ValueError("Empty table requires explicit fields")
 with tmp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),delimiter="\t");w.writeheader();w.writerows(rows)
 tmp.replace(p)
def readonly(path):
 c=sqlite3.connect("file:"+str(Path(path).resolve())+"?mode=ro",uri=True);c.row_factory=sqlite3.Row;return c
def text(record,*keys):
 return " | ".join(v for k in keys for v in record.get(k,[]))
def characteristics(record):
 out={}
 for item in record.get("characteristics_ch1",[]):
  k,sep,v=item.partition(":")
  if sep:out[k.strip().lower()]=v.strip()
 return out
DISEASES=[
 ("T-ALL",r"\bT[- ]?(?:cell[- ]?)?(?:ALL|(?:acute )?lymphoblastic (?:leuk(?:ae|e)mia|lymphoma))\b"),
 ("B-ALL",r"\b(?:BCP[- ]?ALL|pre[- ]?B[- ]?(?:cell[- ]?)?(?:ALL|(?:acute )?lymphoblastic)|B[- ]?(?:cell[- ]?)?(?:ALL|(?:acute )?lymphoblastic (?:leuk(?:ae|e)mia|lymphoma)))\b"),
 ("AML",r"\bAML\b|acute myeloid leuk(?:ae|e)mia|acute myelogenous leuk(?:ae|e)mia|acute promyelocytic leuk(?:ae|e)mia|\bAPL\b"),
 ("CLL",r"\bCLL\b|chronic lymphocytic leuk(?:ae|e)mia"),
 ("CML",r"\bCML\b|chronic myelo(?:id|genous) leuk(?:ae|e)mia"),
 ("MDS",r"\bMDS\b|myelodysplas"),
 ("MPN_CMML",r"\bMPN\b|\bCMML\b|myeloprolifer|chronic myelomonocytic"),
 ("Myeloma",r"multiple myeloma|plasma cell (?:myeloma|leuk(?:ae|e)mia)"),
 ("Lymphoma",r"lymphoma|Burkitt|Hodgkin|\bDLBCL\b"),
 ("ALL_unspecified",r"acute lymphoblastic|acute lymphocytic")]
def disease_label(value):
 for label,pattern in DISEASES:
  if re.search(pattern,value,re.I):return label
 # ALL is case-sensitive to avoid the ordinary English word, including all-cause mortality.
 if re.search(r"\bALL\b",value):return "ALL_unspecified"
 if re.search(r"leuk(?:ae|e)mi",value,re.I):return "Leukemia_unspecified"
 return ""
def classify(record,series_title="",assay="",series_type=""):
 fields=characteristics(record)
 context=text(record,"title","source_name_ch1","characteristics_ch1","description")
 diagnosis=" | ".join(v for k,v in fields.items() if re.search(r"diagnos|disease|subject status|immunopheno|cell type",k))
 organism=record.get("organism_ch1",[])
 strategy=text(record,"library_strategy")
 molecule=text(record,"molecule_ch1")
 assay_context=assay+" "+strategy+" "+text(record,"title","extract_protocol_ch1","label_protocol_ch1","data_processing")
 excluded=""
 if organism and "Homo sapiens" not in organism:excluded="nonhuman"
 elif re.search(r"RNA",molecule,re.I) and not re.search(r"DNA",molecule,re.I):excluded="RNA_only"
 elif re.fullmatch(r"RNA-Seq|ATAC-seq|ChIP-Seq|Hi-C|DNase-Hypersensitivity",strategy,re.I):excluded="non_methylome_assay"
 elif re.search(r"cut[ &_-]*(?:tag|run)|ATAC[-_ ]?seq|ChIP[-_ ]?seq|H3K[0-9]+(?:ac|me[0-9]+)|MACS[0-9]",text(record,"title","extract_protocol_ch1","data_processing"),re.I):excluded="chromatin_assay_not_CpG_fraction"
 elif re.search(r"hme[-_ ]?seal|5hmc[-_ ]?seal|hmedip|medip|MBD[-_ ]?(?:seq|cap)|immunoprecipitat|ChIP[-_ ](?:bisulf|BS)",assay_context,re.I):excluded="enrichment_signal_not_direct_CpG_fraction"
 elif not re.search(r"bisul(?:f|ph)ite|methylationEPIC|HumanMethylation|Infinium|WGBS|RRBS|EM[- ]seq|scmC|snmC|CpG|methylation.*beta",assay_context,re.I) and not re.search(r"methylation profiling by array",series_type,re.I):
  excluded="assay_requires_review"
 normal=bool(re.search(r"\bnormal\b|\bhealthy\b",diagnosis+" "+text(record,"source_name_ch1"),re.I))
 remission=bool(re.search(r"\bremission\b",context,re.I))
 label="Normal" if normal else disease_label(diagnosis) or disease_label(context)
 evidence="sample_metadata" if label else "study_context_only"
 context_disease=disease_label(series_title)
 line_values=[v for k,v in fields.items() if "cell line" in k]
 # Some GEO submitters put a primary CD34+ compartment in the "cell line" field.
 # Ignore empty/NA values and explicit sorted-cell phenotypes in that field.
 line_values=[v for v in line_values if not re.fullmatch(r"(?:n/?a|none|not applicable|primary.*|CD[0-9+\- ]+|PBMCs?|bone marrow)",v,re.I)]
 biological_text=text(record,"title","source_name_ch1","description")
 cell_line=bool(line_values) or bool(re.search(r"\bcell[- ]line\b",biological_text,re.I)) or bool(re.search(r"\b(?:K[- ]?562|Jurkat|THP[- ]?1|HL[- ]?60|MOLM[- ]?13|MV4[- ]?11|NB[- ]?4|NALM[- ]?6|REH|GM12878|CCRF[- ]?CEM|MOLT[- ]?4)\b",biological_text,re.I))
 xenograft=bool(re.search(r"xenograft|\bPDX\b",context,re.I))
 if not label and context_disease:label=context_disease
 if not label:excluded=excluded or "no_hematologic_malignancy_evidence"
 if label=="Normal" and not context_disease:excluded=excluded or "normal_only_study_outside_increment"
 system="cell_line" if cell_line else "xenograft" if xenograft else "primary_or_bulk"
 support_compartment=bool(re.search(r"CAR[- ]?T|chimeric antigen receptor|mesenchymal|stromal|BM[- ]MSC",context,re.I))
 if support_compartment:role="associated_nonmalignant_compartment"
 elif remission:role="remission_followup";label="Remission"
 elif cell_line:role="cell_line_sensitivity_only"
 elif xenograft:role="xenograft_challenge"
 elif label=="Normal":role="matched_normal_reference_candidate"
 elif evidence=="study_context_only":role="unresolved_sample_label"
 elif re.search(r"\bLSC\b|leukemia stem|\bBLAST\b|sorted|FACS",context,re.I):role="malignant_enriched_candidate"
 else:role="malignant_bulk_disease_classifier_candidate"
 # A disease diagnosis alone is never a 100% malignant-fraction label.
 purity=" | ".join(k+": "+v for k,v in fields.items() if re.search(r"purity|blast.*(?:percent|fraction|%)|tumou?r.*(?:percent|fraction|%)",k))
 donor=next((fields[k] for k in ["patient id","subject id","donor id","patient","donor","individual"] if fields.get(k)), "")
 rel=text(record,"relation")
 experiments=sorted(set(re.findall(r"\b[SED]RX\d+\b",rel)))
 biosamples=sorted(set(re.findall(r"\bSAM[NED][A-Z]*\d+\b",rel)))
 treatment=" | ".join(k+": "+v for k,v in fields.items() if re.search(r"treat|time.?point|diagnosis/relapse|condition|status",k))
 return dict(disease=label,role=role,model_system=system,label_evidence=evidence,donor=donor,
  experiments=";".join(experiments),biosamples=";".join(biosamples),purity_evidence=purity,treatment_evidence=treatment,
  admission="candidate" if not excluded else "excluded",exclusion=excluded,
  requires_training_audit=True,malignant_fraction_ground_truth=False,
  single_cell=bool(re.search(r"single[- ]cell|scNOMe|scmC|snmC|individual cell",context+" "+assay_context+" "+series_title,re.I)))
def useful_filename(url):
 name=Path(urllib.parse.urlparse(url).path).name
 return not re.search(r"cut[& _-]*(?:tag|run)|MACS[0-9]|H3K[0-9]+(?:ac|me[0-9]+)|\.peaks(?:\.|$)|\.pairs(?:\.|$)|\.contacts?(?:\.|$)|\.(?:hic|mcool|cool)(?:\.|$)|\.gpc\.|(?:DMR-|JSD-|dMML-|dNME-|dMSI-)",name,re.I)
def safe_url(url,raw=False):
 if raw:
  url="https://"+url.removeprefix("ftp://").removeprefix("https://")
  p=urllib.parse.urlparse(url)
  if p.hostname!="ftp.sra.ebi.ac.uk" or not p.path.startswith("/vol1/"):raise ValueError("Unexpected ENA download host/path")
  if not p.path.endswith((".fastq.gz",".fq.gz")):raise ValueError("Not a read file")
 else:
  url=url.replace("ftp://ftp.ncbi.nlm.nih.gov/","https://ftp.ncbi.nlm.nih.gov/")
  p=urllib.parse.urlparse(url)
  if p.scheme!="https" or p.hostname!="ftp.ncbi.nlm.nih.gov" or "/geo/" not in p.path:raise ValueError("Unexpected GEO download host/path")
 if ".." in p.path.split("/"):raise ValueError("Unsafe URL path")
 return urllib.parse.urlunparse(p._replace(query="",fragment=""))
