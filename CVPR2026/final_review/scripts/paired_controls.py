from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
d=Path(__file__).resolve().parents[1]
src=d.parents[1]/'review-stage'
a=pd.read_csv(src/'transfer_raw.csv',float_precision='round_trip')
m=pd.read_csv(src/'mechanism_raw.csv',float_precision='round_trip')
rows=[]; log=[]; ordlog=[]
def cell(model,metric,v):
    assert len(v)==12 and v.notna().all()
    for i,o in v.items():ordlog.append((model,metric,i,o))
    mean=v.mean(); h=t.ppf(.975,11)*v.sem()
    tokens=[f'{mean:+.3f}',f'{mean-h:.3f}',f'{mean+h:.3f}']
    for stat,val,txt in zip(['mean','lo','hi'],[mean,mean-h,mean+h],tokens):
        log.append([model,metric,stat,val,txt,'mechanism_raw.csv' if model=='Grayscale' else 'transfer_raw.csv'])
    return '$'+tokens[0]+r'\;['+tokens[1]+', '+tokens[2]+']$'
for name,sub,end in [('Grayscale',m[(m.dataset!='rgb')&(m.method=='scan')&(m.layout=='free')],14),('ResNet-20',a[a.model=='resnet20'],18),('MobileNetV2',a[a.model=='mobile'],18)]:
    sub=sub.copy()
    assert sub.coverage.min()>0
    sub['risk']=sub.wrong/sub.coverage
    v=sub.groupby(['L','order'])[['coverage','risk']].mean()
    delta=100*(v.loc[end]-v.loc[1])
    rows.append(name+' & '+cell(name,'coverage',delta.coverage)+' & '+cell(name,'risk',delta.risk)+r' \\')
rows.extend([r'\midrule',r'Model & Between sources & Within sources \\',r'\midrule'])
for key,name in [('resnet20','ResNet-20'),('mobile','MobileNetV2')]:
    v=a[a.model==key].groupby(['target','L','order'])[['between','within']].mean()
    delta=100*((v.loc[.9,18]-v.loc[.9,1])-(v.loc[.8,18]-v.loc[.8,1]))
    rows.append(name+' & '+cell(name,'between',delta.between)+' & '+cell(name,'within',delta.within)+r' \\')
(d/'paper/tables/paired_controls.tex').write_text('\n'.join(rows)+'\n'+r'\bottomrule'+'\n')
pd.DataFrame(log,columns='panel field term value display source'.split()).to_csv(d/'logs/paired_controls.csv',index=False)
pd.DataFrame(ordlog,columns='panel field order value'.split()).to_csv(d/'logs/paired_orders.csv',index=False)
