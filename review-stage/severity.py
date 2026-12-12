"""Drop severe transformations while keeping original per-view pools."""
from replay import *
pick=json.loads((OUT/"choices.json").read_text())["selected"]
rows=[]
for d,s in itertools.product(CFG["datasets"],CFG["seeds"]):
    z=frozen(d,s,"test")
    for name,views in [("mild",[0,1,3,4,5]),("weak_only",[0,1,3,5])]:
        rows.extend(paired(z,None,d,s,1400,50,7,0,views,name,24,pick))
cols=pd.read_csv(OUT/"reference.csv",nrows=0).columns
df=pd.DataFrame(rows,columns=cols)
df.to_csv(OUT/"ablation.csv",index=False)
df.groupby(["case","method"])[list(cols[10:])].mean().to_csv(OUT/"ablation_means.csv")
