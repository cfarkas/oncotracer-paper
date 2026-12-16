"""Reuse the audited native ONT extractor for new single-cell-reference CpGs."""
import concurrent.futures
import extract_methylome_markers as native
from benchmark_common import ROOT,read_tsv,write_json,write_tsv,stamp,now
BASE=ROOT/'single_cell'
def main():
 for d in ['cache','logs','provenance','source_data']:(BASE/d).mkdir(exist_ok=True)
 native.BENCH=BASE
 rows=[l.split() for l in (BASE/'inputs/array_markers.bed').read_text().splitlines()]
 coords={(c,int(s)):i for i,(c,s,e) in enumerate(rows)}
 samples=sorted(read_tsv(ROOT/'source_data/library_inventory.tsv'),key=lambda s:int(s['bam_bytes']))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  receipts=list(pool.map(lambda s:native.extract(s,coords),samples))
 write_json(BASE/'provenance/ONT_extraction.json',dict(completed_at=now(),adapter=stamp(__file__),native_extractor=stamp(native.__file__),candidate_manifest=stamp(BASE/'provenance/candidate_markers.json'),receipts=[stamp(BASE/'cache'/r['sample']/'array_extraction.json') for r in receipts]))
 write_tsv(BASE/'source_data/ONT_evidence.tsv',receipts,['sample','domain','covered_CpGs','informative_reads','confident_calls'])
 print('Single-cell-reference evidence extracted from all 19 original ONT libraries',flush=True)
if __name__=='__main__':main()
