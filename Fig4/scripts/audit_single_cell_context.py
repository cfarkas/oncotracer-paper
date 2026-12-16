"""Record compatibility limits of collected datasets that cannot supply full votes."""
import gzip,tarfile,re
from benchmark_common import *
BASE=ROOT/'single_cell';RAW=ROOT/'raw_data/single_cell_methylomes'
def main():
 raw=RAW/'simple2024/GSM5929313_PBMC_wig.tar.gz';tracks=[];examples=[]
 with tarfile.open(raw,'r|gz') as tar:
  for member in tar:
   if not member.isfile():continue
   if not re.fullmatch(r'PBMC_wig/PBMC_5h?mC_CPG_1_[A-Za-z_]+\.bs_1\.wig\.gz',member.name):raise ValueError('Unexpected SIMPLE archive member '+member.name)
   name=member.name.split('/')[-1];mod='5hmC' if '_5hmC_' in name else '5mC';cell=name.split('_CPG_1_')[1].split('.bs_1')[0]
   tracks.append(dict(member=member.name,bytes=member.size,modality=mod,published_cell_label=cell))
   with gzip.GzipFile(fileobj=tar.extractfile(member)) as f:
    lines=[f.readline().decode().rstrip() for _ in range(7)]
   examples.append(dict(member=member.name,first_lines=lines))
 write_tsv(BASE/'source_data/simple_published_tracks.tsv',tracks)
 code=RAW/'simple2024/code';script=(code/'perlscripts/generate_wig_file.pl').read_text();source=(RAW/'metadata/GSE197740_family.soft').read_text()
 if 'Genome_build: hg39,mm10' not in source:raise ValueError('GEO build metadata changed; reevaluate audit')
 rows=[dict(study='SIMPLE_seq',status='context_only_not_fitted',reason='Deposited build label hg39 is ambiguous. Tracks provide separately sampled, per-cell binary-call percentages for 5mC and 5hmC without the matching denominators needed to resolve combined-modification uncertainty. The five labels include T_reg and T_naive but no explicitly complete CD4/CD8 or memory/effector T partition. No unsupported zero fill, beta clipping or invented T-cell subtype assignment is performed.',source='GSE197740/GSM5929313')]
 hui=[a for a in load_json(BASE/'inputs/geo_resource_catalog.json')['resources'] if a['resource']=='hui2018']
 completed=[a for a in hui if (RAW/a['path']).exists() and (BASE/'provenance/geo_files'/(a['id']+'.json')).exists()]
 rows.append(dict(study='Hui2018',status='HSC_only_context',reason=f'{len(completed)}/{len(hui)} indexed HSC methylomes collected. A single sorted parent class does not define a complete mature-immune reference or a validated malignant/progenitor fraction. No subtype labels are invented from cluster IDs.',source='GSE106957'))
 write_tsv(BASE/'source_data/context_compatibility.tsv',rows)
 write_json(BASE/'provenance/context_audit.json',dict(completed_at=now(),script=stamp(__file__),simple_archive=stamp(raw),GEO_metadata=stamp(RAW/'metadata/GSE197740_family.soft'),published_code=[stamp(p) for p in sorted(code.rglob('*')) if p.is_file()],published_code_commit='43dd110e85ae0e4ed2ecbf776b9ff6c7ab63ea6d',tracks=len(tracks),labels=sorted({r['published_cell_label'] for r in tracks}),examples=examples,context_status=rows,context_not_used_as_extra_votes=True))
 print('Context audit complete:',len(tracks),'SIMPLE tracks;',len(completed),'Hui HSC profiles',flush=True)
if __name__=='__main__':main()
