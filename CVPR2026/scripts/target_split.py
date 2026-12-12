"""Post hoc stratification of archived Scan replays. Units per 100 arrivals."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parents[1]
r=base.parent/'review-stage'
p=base/'paper'
a=base/'audit'
raw=pd.read_csv(r/'transfer_raw.csv',float_precision='round_trip')
ix=['model','target','order','score']
assert len(raw)==480 and not raw.duplicated(ix+['L']).any()
terms=['wrong','realloc','between','within']
by=raw.set_index(['L']+ix)[terms]
delta=100*(by.loc[18]-by.loc[1]).groupby(level=ix[:3]).mean()
np.testing.assert_allclose(delta.between+delta.within,delta.realloc,atol=1e-12)
delta.to_csv(a/'target_orders.csv')
rows=[]; ledger=[]; tex=[]; groups=[]
for model,name,src in [('resnet20','ResNet-20','natural'),('mobile','MobileNetV2','mobile')]:
    q=pd.read_csv(r/(src+'.csv'),float_precision='round_trip').query('method=="scan"')
    assert len(q)==96 and not q.duplicated(['target','order','score']).any()
    for c in [.8,.9]:
        d=delta.loc[model,c]
        contrast=q[q.target==c].groupby('order').wrong.mean()*100
        assert len(d)==12 and len(contrast)==24
        cells=[name,fr'{100*c:.0f}\%']; stats={}
        for k,s in [('round',contrast)]+[(k,d[k]) for k in terms]:
            v=s.mean(); h=s.sem()*t.ppf(.975,len(s)-1)
            stats[k]=(v,h)
            for item,x in [('mean',v),('low',v-h),('high',v+h)]:
                ledger.append((model,c,k,item,x,f'{x:.3f}',len(s),src+'.csv' if k=='round' else 'transfer_raw.csv'))
            cells.append('$'+fr'{v:.3f}\;[{v-h:.3f}, {v+h:.3f}]$')
        share=100*d.between.mean()/d.realloc.mean()
        cells.append(fr'{share:.1f}\%')
        ledger.append((model,c,'between / residual','ratio',share,f'{share:.1f}',12,'transfer_raw.csv'))
        rows.append(cells)
        groups.append((name,c,stats))
        tex.append(fr'\newcommand{{\{("Res" if src=="natural" else "Mob")}Share{("Low" if c==.8 else "High")}}}{{{share:.1f}}}')
pd.DataFrame(ledger,columns=['model','target','metric','estimate','unrounded','printed','orders','file']).to_csv(a/'target_cells.csv',index=False)
(p/'tables/target_values.tex').write_text('\n'.join(tex)+'\n')
def subset(ids):
    return '\n'.join(' & '.join(s[i] for i in ids)+r' \\' for s in rows)
(p/'tables/target_rows.tex').write_text(subset([0,1,2,3,4])+r'''
\midrule
Model & Target & Between sources & Within sources & Between / $U$ \\
\midrule
'''+subset([0,1,5,6,7])+'\n'+r'\bottomrule'+'\n')
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.4,
                     'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
                     'axes.edgecolor':'#8a9aa6','text.color':'#172f42','axes.titleweight':'bold'})
fig,axes=plt.subplots(1,2,figsize=(6.85,2.00),sharey=True)
fig.subplots_adjust(left=.207,right=.984,top=.80,bottom=.235,wspace=.13)
for ax,pair,title in zip(axes,[('round','wrong'),('between','within')],['Change in wrong admissions','Free schedule: residual terms']):
    ax.set_title(title,fontsize=9,pad=11)
    ax.axvline(0,color='#556d7e',lw=.9)
    ax.axhline(1.5,color='#c8d2d8',lw=.6)
    for j,k in enumerate(pair):
        y=np.arange(4)[::-1]+(.15 if j==0 else -.15)
        x,h=np.array([g[2][k] for g in groups]).T
        ax.errorbar(x,y,xerr=h,fmt=['o','s'][j],color=['#007772','#b24b19'][j],ms=4,lw=1.15,
                    label={'round':'B − I','wrong':'18 − 1','between':'Between','within':'Within'}[k],capsize=2)
    ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.10),fontsize=8,handletextpad=.3)
    ax.set_ylim(-.55,4.45)
    ax.tick_params(axis='y',length=0)
    ax.set_yticks([3,2,1,0],['ResNet-20   80%','90%','MobileNetV2   80%','90%'])
    ax.set_xlabel('Errors per 100 arrivals',labelpad=1)
    ax.tick_params(axis='x',length=2,pad=2)
    ax.set_xticks([-.2,0,.2,.4,.6] if ax==axes[0] else [-.1,0,.1,.2,.3,.4])
    ax.set_xlim((-.235,.65) if ax==axes[0] else (-.18,.465))
fig.savefig(p/'figures/target_split.pdf')
fig.savefig(a/'target_split.png',dpi=180)


