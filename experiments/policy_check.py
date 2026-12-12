"""Change policy, hold schedule fixed. All available free lengths for these two policies."""
from paths import DATA, BUILD, prepare_output
import pandas as pd,numpy as np
from scipy.stats import t
prepare_output()
m=pd.read_csv(DATA/'mechanism_raw.csv',float_precision='round_trip')
s=m.query("layout=='free'").set_index(['method','dataset','order','seed','score','target','L'])[['gap','wrong','coverage']]
assert s.index.is_unique
delta=100*(s.loc['scan']-s.loc['lag4'])
assert not delta.isna().any().any()
rows=[];ledger=[]
for panel,rgb in [('Grayscale',False),('ResNet-20',True)]:
    g=delta[(delta.index.get_level_values('dataset')=='rgb')==rgb].groupby(['L','order']).mean()
    for length,block in g.groupby(level=0):
        assert len(block)==12
        cells=[panel,str(length)]
        for field,x in block.items():
            half=x.sem()*t.ppf(.975,11)
            vs=x.mean(),x.mean()-half,x.mean()+half
            tx=[format(x,'+.3f' if i==0 else '.3f') for i,x in enumerate(vs)]
            tx=[format(x,'.5f') if tok=='-0.000' else tok for x,tok in zip(vs,tx)]
            cells.append('$'+tx[0]+r'\;['+tx[1]+', '+tx[2]+']$')
            for term,v,tok in zip(['mean','lo','hi'],vs,tx):
                ledger.append([panel,length,field,term,v,tok,'results/extended/mechanism_raw.csv'])
        rows.append(' & '.join(cells)+r' \\')
    rows.append(r'\midrule')
rows[-1]=r'\bottomrule'
print(*rows,sep='\n')
(BUILD/'tables/policy_check.tex').write_text('\n'.join(rows)+'\n')
pd.DataFrame(ledger,columns='panel length field term value display source'.split()).to_csv(BUILD/'statistics/policy_check.csv',index=False)
