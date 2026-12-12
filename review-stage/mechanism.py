"""Hold intact cohorts and a global interleaving fixed across persistence interventions."""
from replay import *
def layouts(groups,n,o,lengths):
    # grouped IDs: source x blocks x examples
    r=np.random.default_rng([812,o])
    groups=np.stack([r.permutation(g) for g in groups]).reshape(len(groups),n//50,50)
    yield "global",0,r.permutation(groups.ravel()).reshape(-1,50)
    for L in lengths:
        episodes=groups.reshape(len(groups),-1,L,50)
        r=np.random.default_rng([813,o,L])
        rounds=[]
        for j in range(episodes.shape[1]):
            p=r.permutation(len(groups))
            while rounds and p[0]==rounds[-1][-1]:
                p=r.permutation(len(groups))
            rounds.append(p)
        yield "balanced",L,episodes[np.array(rounds),np.arange(len(rounds))[:,None]].reshape(-1,50)
        yield "free",L,r.permutation(episodes.reshape(-1,L,50)).reshape(-1,50)
def main():
    rows=[]
    for d in ["mnist","fashion","rgb"]:
        rgb=d=="rgb"
        n=1800 if rgb else 1400
        if rgb:
            groups=np.arange(3600).reshape(2,n)
        else:
            groups=np.random.default_rng([CFG["base_seed"],1,0]).permutation(10000)[:9800].reshape(7,n)
        for s in ([0] if rgb else range(5)):
            z=cache(OUT/"rgb.npz") if rgb else frozen(d,s,"test")
            sub=np.repeat(np.arange(len(groups)),n)
            truth=(z["pred"]!=z["y"]).ravel() if rgb else (z["pred"][sub,groups.ravel()]!=z["y"][groups.ravel()])
            for o in range(12):
                for kind,L,idx in layouts(np.arange(groups.size).reshape(groups.shape),n,o,[1,3,6,9,18] if rgb else [1,4,7,14]):
                    np.testing.assert_array_equal(np.sort(idx.ravel()),np.arange(groups.size))
                    switch=(sub[idx[1:,0]]!=sub[idx[:-1,0]]).mean() if L else np.nan
                    for f,c in itertools.product(SCORES,C):
                        x=(z[f].ravel() if rgb else z[f][sub,groups.ravel()])[idx]
                        qs=policies(x,z["cal_"+f],c,["scan","lag4","lag1","lag8","fixed"])[0]
                        for m,q in qs.items():
                            mask=x>=q[:,None]
                            rows.append([d,s,o,f,c,kind,L,m,switch,abs(mask.mean(1)-c).mean(),mask.mean(),(mask&truth[idx]).mean(),truth.mean()])
    df=pd.DataFrame(rows,columns="dataset seed order score target layout L method switch gap coverage wrong error".split())
    keys="dataset seed order score target method".split()
    ref=df[df.L==0][keys+["wrong","coverage"]]
    comp=df[df.L>0].merge(ref,on=keys,suffixes=("","_I"),validate="m:1")
    comp["delta"]=comp.wrong-comp.wrong_I
    comp["realloc"]=comp.delta-(comp.coverage-comp.coverage_I)*comp.error
    assert (comp.loc[comp.method=="fixed","delta"]==0).all()
    df.to_csv(OUT/"mechanism_raw.csv",index=False)
    comp.groupby(["dataset","layout","L","method"])[["switch","gap","delta","realloc"]].mean().to_csv(OUT/"mechanism.csv")
    print(len(df),"rows")
if __name__=="__main__":main()
