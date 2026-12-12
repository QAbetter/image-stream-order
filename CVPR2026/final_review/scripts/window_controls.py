"""All stored fixed-window endpoint contrasts. This script runs on existing experiment records."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
d=Path(__file__).resolve().parents[1]
src=d.parents[1]/'review-stage/mechanism_raw.csv'
data=pd.read_csv(src,float_precision='round_trip')
log=[]; lines=[]
for label,is_rgb,end in [('Grayscale',False,14),('ResNet-20',True,18)]:
    for schedule in ['balanced','free']:
        part=data[(data.layout==schedule)&((data.dataset=='rgb')==is_rgb)]
        assert set(part.method)=={'lag1','lag4','lag8','scan','fixed'}
        idx=['order','dataset','seed','score','target','method']
        match=part[part.L==end].merge(part[part.L==1],on=idx,validate='one_to_one',suffixes=['_end','_start'])
        assert len(match)==(240 if is_rgb else 2400)
        assert np.allclose(match.error_start,match.error_end)
        for m in ['fixed','lag1','lag4','lag8','scan']:
            z=match[match.method==m]
            w=z.wrong_end-z.wrong_start
            vals=[z.gap_end-z.gap_start,w,w-z.error_start*(z.coverage_end-z.coverage_start)]
            row=[label,schedule.capitalize(),dict(lag1='Lag-1',lag4='Lag-4',lag8='Lag-8',scan='Scan',fixed='Fixed')[m]]
            for k,v in zip(['gap','wrong','residual'],vals):
                means=v.groupby(z.order).mean().to_numpy()*100
                assert len(means)==12
                mean=means.mean()
                half=t.ppf(.975,11)*means.std(ddof=1)/np.sqrt(12)
                if m=='fixed':
                    assert max(abs(means))<1e-11
                    continue
                tokens=[format(mean,'+.3f'),format(mean-half,'.3f'),format(mean+half,'.3f')]
                row.append('$'+tokens[0]+r'\;['+tokens[1]+', '+tokens[2]+']$')
                for term,x,token in zip(['mean','lo','hi'],[mean,mean-half,mean+half],tokens):
                    log.append(dict(panel=label,schedule=schedule,method=m,field=k,term=term,value=x,display=token,source='review-stage/mechanism_raw.csv'))
            if m!='fixed':lines.append(' & '.join(row)+r' \\')
        lines.append(r'\midrule')
lines[-1]=r'\bottomrule'
(d/'paper/tables/all_windows.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
pd.DataFrame(log).to_csv(d/'logs/window_controls.csv',index=False)
