"""Measure ONT-only autosomal depth from the exact Fig4 modBAMs."""
import concurrent.futures,hashlib,importlib.util,json,sys
import pysam
from common import ROOT,PAPER,read_tsv,write_tsv,write_json,load_json,stamp,sha,now

SCANNER=PAPER/'Fig1/scripts/lib/coverage_data.py'
sys.path.insert(0,str(SCANNER.parent))
spec=importlib.util.spec_from_file_location('figure4_coverage_scanner',SCANNER)
scanner=importlib.util.module_from_spec(spec);spec.loader.exec_module(scanner)
sys.path.pop(0)

def measure(sample):
    bam=sample['bam'];before=scanner.identity(bam)
    payload=dict(bam_identity=before,policy=scanner.POLICY,helper_sha256=sha(SCANNER),pysam_version=pysam.__version__)
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    folder=ROOT/'cache'/sample['sample'];path=folder/'ont_depth.json'
    if path.exists() and load_json(path).get('fingerprint')==fingerprint:
        result=load_json(path)
        if result['bam_identity']!=before or result['library_id']!=sample['library_id']:raise ValueError('Depth cache identity mismatch')
        print(sample['sample'],'verified ONT depth reused',flush=True)
    else:
        print(sample['sample'],'measuring original ONT alignment depth',flush=True)
        result=scanner.measure_bam(bam,threads=2)
        if scanner.identity(bam)!=before:raise ValueError('Original modBAM changed during depth scan')
        result.update(payload,library_id=sample['library_id'],fingerprint=fingerprint,completed_at=now(),sequencing_technology='ONT')
        write_json(path,result)
    if result['policy']!=scanner.POLICY or result['helper_sha256']!=sha(SCANNER):raise ValueError('Depth measurement policy changed')
    aligned=sum(r['aligned_bases'] for r in result['chromosomes']);denom=sum(r['reference_bp'] for r in result['chromosomes'])
    if aligned!=result['aligned_bases'] or denom!=sum(scanner.HG38) or denom!=result['autosomal_reference_bp'] or result['mean_depth_x']!=aligned/denom:raise ValueError('Invalid measured depth receipt')
    print(sample['sample'],f"{result['mean_depth_x']:.6g}x",flush=True)
    return dict(library_id=sample['library_id'],sample=sample['sample'],sequencing_technology='ONT',
        mean_depth_x=result['mean_depth_x'],depth_label=f"{result['mean_depth_x']:.3g}",aligned_bases=aligned,
        autosomal_reference_bp=denom,retained_reads=result['retained_reads'],original_modbam=str(bam),
        depth_receipt=str(path),depth_receipt_sha256=sha(path))

def main():
    samples=read_tsv(ROOT/'source_data/library_inventory.tsv')
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(measure,samples))
    write_tsv(ROOT/'source_data/ont_depth.tsv',rows)
    write_json(ROOT/'provenance/ont_depth.json',dict(completed_at=now(),script=stamp(__file__),scanner=stamp(SCANNER),
        policy=scanner.POLICY,input_selection='Exact original ONT modBAM from each Fig4 library; no cross-platform substitution',
        output=stamp(ROOT/'source_data/ont_depth.tsv'),receipts=[stamp(r['depth_receipt']) for r in rows],
        input_inventory=stamp(ROOT/'source_data/library_inventory.tsv'),display_precision='Three significant digits; units in column header'))
    print('Prepared measured ONT depth for',len(rows),'libraries.',flush=True)
if __name__=='__main__':main()
