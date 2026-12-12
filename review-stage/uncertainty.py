"""Conditional order variability, never treat repeated models or examples as IID."""
from replay import *
from scipy.stats import t
raw=pd.read_csv(OUT/"mechanism_raw.csv")
raw["panel"]=np.where(raw.dataset=="rgb","rgb","gray")
idx=["dataset","seed","order","score","target","method"]
r=raw.loc[raw.L==0,idx+["wrong","coverage"]]
x=raw[raw.L>0].merge(r,on=idx,suffixes=("","_I"),validate="many_to_one")
x["delta"]=x.wrong-x.wrong_I
x["realloc"]=x.delta-(x.coverage-x.coverage_I)*x.error
means=x.groupby(["dataset","layout","L","method"])[["switch","gap","delta","realloc"]].mean()
pd.testing.assert_frame_equal(means,pd.read_csv(OUT/"mechanism.csv",index_col=[0,1,2,3]))
rows=[]
def summary(group,source,layout,metric,vals):
    n=len(vals)
    avg=vals.mean()
    se=vals.std(ddof=1)/np.sqrt(n)
    half=se*t.ppf(.975,n-1)
    rows.append([group,source,layout,metric,n,avg,se,avg-half,avg+half,vals.min(),vals.max(),(vals>0).sum()])
for source in ["mnist","fashion","gray","rgb"]:
    sub=x[(x.dataset==source)|(x.panel==source)]
    for layout in ["balanced","free"]:
        z=sub[sub.layout==layout].groupby(["order","L","method"])[["delta","gap","realloc","coverage","wrong"]].mean()
        scan=z.xs("scan",level=2)
        lag=z.xs("lag4",level=2)
        biggest=scan.index.get_level_values("L").max()
        diff=scan.xs(biggest,level=1)-scan.xs(1,level=1)
        for metric in ["gap","wrong","realloc","coverage"]:
            summary("long-short",source,layout,metric,diff[metric])
        for L in sorted(scan.index.get_level_values("L").unique()):
            summary("Scan-Lag4",source,layout,str(L),(scan.gap-lag.gap).xs(L,level=1))
            for metric in ["delta","realloc"]:
                summary("Scan-"+metric,source,layout,str(L),scan[metric].xs(L,level=1))
for tab in ["reference","natural","ablation"]:
    a=pd.read_csv(OUT/(tab+".csv"))
    for case,b in a[a.method=="scan"].groupby("case"):
        for metric in ["excess","flip","wrong","matched_B","matched_I"]:
            if b[metric].isna().all():continue
            summary("Scan",case,"B/I",metric,b.groupby(b.order//2)[metric].mean())
        if tab!="ablation":
            summary("Scan",case,"B/I","matched_diff",(b.matched_B-b.matched_I).groupby(b.order//2).mean())
pd.DataFrame(rows,columns="comparison source layout metric n estimate se lo hi min max positive".split()).to_csv(OUT/"uncertainty.csv",index=False)
