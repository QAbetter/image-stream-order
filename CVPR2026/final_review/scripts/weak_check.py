"""Exploratory weak-view endpoints on the original frozen test scores."""
from pathlib import Path
import sys,itertools
import numpy as np, pandas as pd
from scipy.stats import t
d=Path(__file__).resolve().parents[1]
root=d.parents[1]
sys.path.insert(0,str(root/'review-stage'))
from mechanism import layouts
from replay import CFG, frozen, policies, SCORES, C
views=np.array([0,1,3,5])
ids=np.random.default_rng([CFG['base_seed'],1,0]).permutation(10000)[:9800].reshape(7,1400)[views].ravel()
v=np.repeat(views,1400)
rows=[]
for ds,seed in itertools.product(['mnist','fashion'],range(5)):
    z=frozen(ds,seed,'test')
    errors=z['pred'][v,ids]!=z['y'][ids]
    for order in range(12):
        for kind,L,ind in layouts(np.arange(len(ids)).reshape(4,1400),1400,order,[1,14]):
            if kind!='free':continue
            for score,c in itertools.product(SCORES,C):
                scores=z[score][v,ids][ind]
                cut=policies(scores,z['cal_'+score],c,['scan'])[0]['scan']
                margin=scores.astype(float)-cut[:,None]
                accept=margin>=0
                loc=np.mean(abs(accept.mean(axis=1)-c))
                wrong=(errors[ind]&accept).mean()
                rank=np.lexsort((ids[ind].ravel(),-margin.ravel()))
                top=rank[:int(round(c*len(ids)))]
                quota=errors[ind].ravel()[top].sum()/len(ids)
                rows.append([ds,seed,order,score,c,L,loc,wrong,wrong-errors.mean()*accept.mean(),quota])
a=pd.DataFrame(rows,columns='dataset seed order score target L gap wrong residual quota'.split())
assert len(a)==960
a.to_csv(d/'logs/weak_raw.csv',index=False)
lines=[];ledger=[]
for label,sub in [('MNIST',a[a.dataset=='mnist']),('Fashion-MNIST',a[a.dataset=='fashion']),('Grayscale',a)]:
    g=sub.groupby(['L','order'])[['gap','wrong','residual','quota']].mean()
    diff=100*(g.loc[14]-g.loc[1])
    cells=[label]
    for field,x in diff.items():
        assert len(x)==12
        h=t.ppf(.975,11)*x.sem()
        vals=(x.mean(),x.mean()-h,x.mean()+h)
        texts=[f'{vals[0]:+.3f}',f'{vals[1]:.3f}',f'{vals[2]:.3f}']
        cells.append('$'+texts[0]+r'\;['+texts[1]+', '+texts[2]+']$')
        for term,val,token in zip(['mean','lo','hi'],vals,texts):
            ledger.append([label,field,term,val,token,'weak_raw.csv'])
    lines.append(' & '.join(cells)+r' \\')
print(*lines,sep='\n')
(d/'paper/tables/weak_check.tex').write_text('\n'.join(lines)+'\n'+r'\bottomrule'+'\n')
pd.DataFrame(ledger,columns='panel field term value display source'.split()).to_csv(d/'logs/weak_check.csv',index=False)
