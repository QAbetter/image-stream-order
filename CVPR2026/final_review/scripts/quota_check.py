"""Free-schedule post hoc diagnostics from stored score arrays; no training."""
from pathlib import Path
import sys,itertools
import numpy as np,pandas as pd
from scipy.stats import t
d=Path(__file__).resolve().parents[1]
root=d.parents[1]
sys.path.insert(0,str(root/'review-stage'))
from mechanism import layouts
from replay import CFG, cache, frozen, policies, SCORES, C
r=root/'review-stage'
rows=[]
for ds in ['mnist','fashion','rgb','mobile']:
    color=ds in ('rgb','mobile')
    n=1800 if color else 1400
    last=18 if color else 14
    gr=np.arange(3600).reshape(2,n) if color else np.random.default_rng([CFG['base_seed'],1,0]).permutation(10000)[:9800].reshape(7,n)
    idxs=gr.ravel()
    cond=np.repeat(np.arange(len(gr)),n)
    for seed in ([0] if color else range(5)):
        z=cache(r/(ds+'.npz')) if color else frozen(ds,seed,'test')
        error=(z['pred']!=z['y']).ravel() if color else z['pred'][cond,idxs]!=z['y'][idxs]
        er=error.reshape(-1,n).mean(axis=1)
        for order in range(12):
            for kind,L,perm in layouts(np.arange(gr.size).reshape(gr.shape),n,order,[1,last]):
                if kind!='free':continue
                for score,c in itertools.product(SCORES,C):
                    raw=z[score].ravel() if color else z[score][cond,idxs]
                    x=raw[perm]
                    q=policies(x,z['cal_'+score],c,['scan'])[0]['scan']
                    benefit=np.empty(len(error))
                    benefit[perm.ravel()]=(x-q[:,None]).ravel()
                    mask=benefit>=0
                    assert np.array_equal(mask[perm],x>=q[:,None])
                    coverage=mask.mean()
                    wrong=(mask&error).mean()
                    cutoff=int(np.ceil(c*len(error)))
                    winners=np.lexsort((idxs,-benefit))[:cutoff]
                    quota=error[winners].sum()/len(error)
                    between=np.mean((er-er.mean())*mask.reshape(-1,n).mean(axis=1))
                    within=((mask*error).reshape(-1,n).mean(axis=1)-mask.reshape(-1,n).mean(axis=1)*er).mean()
                    assert abs(between+within-(wrong-error.mean()*coverage))<1e-12
                    rows.append([ds,seed,order,score,c,L,coverage,wrong,quota,between,within])
a=pd.DataFrame(rows,columns='dataset seed order score target L coverage wrong quota between within'.split())
k='dataset seed order score target L'.split()
m=pd.read_csv(r/'mechanism_raw.csv',float_precision='round_trip').query("method=='scan' and layout=='free' and dataset!='rgb'")
u=pd.read_csv(r/'transfer_raw.csv',float_precision='round_trip')
u['dataset']=u.model.replace({'resnet20':'rgb'});u['seed']=0
check=a.merge(pd.concat([m,u]),on=k,validate='1:1')
assert len(check)==len(a)==1152
for f in ['coverage','wrong']:np.testing.assert_allclose(check[f+'_x'],check[f+'_y'],rtol=0,atol=1e-12)
for f in ['between','within']:
    sub=check[check.dataset.isin(['rgb','mobile'])]
    np.testing.assert_allclose(sub[f+'_x'],sub[f+'_y'],rtol=0,atol=1e-12)
a.to_csv(d/'logs/quota_replay.csv',index=False)
fields=['quota','between','within']
lines=[]; ledger=[]
for group,label,end in [('mnist','MNIST',14),('fashion','Fashion-MNIST',14),('both','Grayscale',14),('rgb','ResNet-20',18),('mobile','MobileNetV2',18)]:
    sel=a[a.dataset.isin(['mnist','fashion']) if group=='both' else a.dataset==group]
    v=sel.groupby(['L','order'])[fields].mean()
    diff=100*(v.loc[end]-v.loc[1])
    pts=[label]
    for k in fields:
        x=diff[k]
        assert len(x)==12
        h=t.ppf(.975,11)*x.sem()
        tokens=[f'{x.mean():+.3f}',f'{x.mean()-h:.3f}',f'{x.mean()+h:.3f}']
        pts.append('$'+tokens[0]+r'\;['+tokens[1]+', '+tokens[2]+']$')
        for stat,val,tok in zip(['mean','lo','hi'],[x.mean(),x.mean()-h,x.mean()+h],tokens):
            ledger.append([label,k,stat,val,tok,'quota_replay.csv'])
    lines.append(' & '.join(pts)+r' \\')
(d/'paper/tables/quota_check.tex').write_text('\n'.join(lines)+'\n'+r'\bottomrule'+'\n')
pd.DataFrame(ledger,columns='panel field term value display source'.split()).to_csv(d/'logs/quota_check.csv',index=False)
print('Checked',len(check),'records')
print(*lines,sep='\n')
