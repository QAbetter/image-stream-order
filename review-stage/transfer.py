"""Second architecture and within/between-source analysis of Scan."""
from replay import *
from mechanism import layouts
from scipy.stats import t
from src.controllers import past_decisions

a=cache(OUT/"rgb.npz")
b=cache(OUT/"mobile.npz")
for key in ["id","cal_id","y"]:np.testing.assert_array_equal(a[key],b[key])
choices=json.loads((OUT/"choices.json").read_text())["selected"]
cols=pd.read_csv(OUT/"natural.csv",nrows=0).columns
mob=pd.DataFrame(paired(b,None,"rgb",0,1800,50,6,0,[0,1],"rgb",24,choices),columns=cols)
mob["dataset"]="mobile"
assert len(mob)==864
mob.to_csv(OUT/"mobile.csv",index=False)
mob.groupby("method")[list(cols[10:])].mean().to_csv(OUT/"mobile_means.csv")
print(mob[mob.method=="scan"].iloc[:,10:].mean())
rows=[]
assoc=[]
intervals=[]
for name,z in [("resnet20",a),("mobile",b)]:
    wrong=z["pred"]!=z["y"]
    for f in SCORES:
        for j in [0,1]:
            assoc.append([name,j,f,wrong[j].mean(),z[f][j].mean(),np.corrcoef(z[f][j],wrong[j])[0,1]])
    for o in range(12):
        for kind,L,idx in layouts(np.arange(3600).reshape(2,1800),1800,o,[1,3,6,9,18]):
            if kind!="free":continue
            for f,c in itertools.product(SCORES,C):
                x=z[f].ravel()[idx]
                # Independent reference implementation, same causal information.
                scan=past_decisions(x,z["cal_"+f],c,np.zeros_like(x),CFG)["scan"]
                q=policies(x,z["cal_"+f],c,["scan"])[0]["scan"]
                np.testing.assert_array_equal(q,scan.cutoff)
                mask=scan.accepted
                idmask=mask.ravel()[idx.ravel().argsort()].reshape(2,1800)
                cov=idmask.mean(1)
                errors=wrong.mean(1)
                joint=(idmask&wrong).mean(1)
                between=(errors[1]-errors[0])*(cov[1]-cov[0])/4
                within=(joint-errors*cov).mean()
                assert np.isclose(joint.mean()-wrong.mean()*idmask.mean(),between+within)
                rows.append([name,o,f,c,L,abs(mask.mean(1)-c).mean(),*cov,cov[1]-cov[0],
                             idmask.mean(),joint.mean(),between+within,between,within])
df=pd.DataFrame(rows,columns="model order score target L gap cov0 cov1 diff coverage wrong realloc between within".split())
df.to_csv(OUT/"transfer_raw.csv",index=False)
pd.DataFrame(assoc,columns="model source score error mean_score corr_error".split()).to_csv(OUT/"association.csv",index=False)
df.groupby(["model","L"])[list(df.columns[5:])].mean().to_csv(OUT/"transfer_means.csv")
for model,g in df.groupby("model"):
    effects=g.groupby(["L","order"])[list(df.columns[5:])].mean()
    delta=effects.loc[18]-effects.loc[1]
    for key,x in delta.items():
        h=t.ppf(.975,11)*x.sem()
        intervals.append([model,key,x.mean(),x.mean()-h,x.mean()+h,int((x>0).sum())])
out=pd.DataFrame(intervals,columns="model metric estimate lo hi positive".split())
out.to_csv(OUT/"transfer.csv",index=False)
print(out.to_string(index=False))
