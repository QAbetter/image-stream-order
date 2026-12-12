"""Produce the two case rows directly from the recorded predictions and cutoffs."""
from pathlib import Path
import csv
b=Path(__file__).resolve().parents[1]
d=list(csv.DictReader((b/'results/analysis/case_ids.csv').open()))
out=[]
for x,label in zip(d,['MNIST','Fashion']):
    assert x['method']=='scan' and x['target']=='0.9' and x['order']==x['seed']=='0'
    assert x['blocked_accept']=='1' and x['interleaved_accept']=='0' and x['prediction']!=x['label']
    v=[float(x[k]) for k in ['msp','blocked_cutoff','interleaved_cutoff']]
    assert v[1]<v[0]<v[2]
    out.append(' & '.join([label+' '+x['id']]+[f'{n:.4f}' for n in v])+r' \\')
(b/'build/tables').mkdir(parents=True,exist_ok=True)
(b/'build/tables/examples.tex').write_text('\n'.join(out)+'\n'+r'\bottomrule'+'\n')
