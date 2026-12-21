"""Select monocyte-enriched factors independently of the methylation contrasts.

Compare only cell classes shared across three sorted-cell RNA resources.
The expression ratio is a descriptive cross-reference, never a patient RNA value.
"""
import hashlib
from pathlib import Path

import pandas as pd

from output_paths import BASE, FIGURE

URL = 'https://www.proteinatlas.org/download/tsv/'
SOURCES = {
    'HPA': ('', '02990f78dcd19369009f60b541f701447c927d23f90c6fc64887f460ed02bdc3'),
    'Monaco': ('_monaco','7ed0ed672a65e396704ca979ec733e07e4fbd2bd74e9fedacbabe339be0f8058'),
    'Schmiedel': ('_schmiedel','ca2b0260c7cc2fe5d9f666c4d40a580da00028e0db7efc241177b1b9336efd77'),
}
MONO = ['classical monocyte','non-classical monocyte']
LYMPH = ['naive B-cell','naive CD4 T-cell','naive CD8 T-cell','NK-cell']
OUT = BASE/'source_data'


def read(name):
    return pd.read_table(OUT/(name+'.tsv'))


def derive():
    tables=[]
    cache=FIGURE/'work/monocyte_rna'
    cache.mkdir(exist_ok=True,parents=True)
    for cohort,(suffix,expected) in SOURCES.items():
        file=cache/('rna_immune_cell'+suffix+'.tsv.zip')
        if not file.exists():
            import requests
            r=requests.get(URL+file.name,timeout=90)
            r.raise_for_status()
            assert hashlib.sha256(r.content).hexdigest()==expected
            file.write_bytes(r.content)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
        data=pd.read_table(file)
        t=data.groupby(['Gene name','Immune cell']).TPM.sum().unstack()
        mon=t[MONO].mean(1,skipna=False)
        other=t[LYMPH].mean(1,skipna=False)
        tables.append(pd.DataFrame({cohort+'_mono_TPM':mon,cohort+'_lymph_TPM':other,
                                    cohort+'_ratio':(mon+1)/(other+1)}))
    d=pd.concat(tables,axis=1)
    ref=read('reference_cell_factors').query('eligible').pivot(
        index='factor',columns='subtype',values='deviation_pp').dropna()
    regions=read('supercell_factors').groupby('factor').regions.min()
    matched=read('switch_tests').factor
    d=d.reindex(regions.index)
    d['min_regions']=regions
    d['in_both_atlases']=d.index.isin(ref.index)&d.index.isin(matched)
    d['min_ratio']=d.filter(regex='_ratio$').min(1,skipna=False)
    d['min_TPM']=d.filter(regex='_mono_TPM$').min(1,skipna=False)
    d['selected']=(d.min_regions>=25)&d.in_both_atlases&(d.min_ratio>=3)&(d.min_TPM>=3)
    d=d.sort_values('min_ratio',ascending=False)
    d.to_csv(OUT/'monocyte_rna.tsv',sep='\t',float_format='%.10g')
    print('Monocyte-enriched RNA in all three references:',', '.join(d.index[d.selected]))


if __name__=='__main__':
    derive()
