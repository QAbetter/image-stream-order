"""Cross-check new controller code against the frozen implementation, then audit summaries."""
from replay import *
from src.controllers import past_decisions

rng=np.random.default_rng(802)
for b in [50,100]:
    for c in C:
        for x in [rng.random((48,b)),rng.integers(0,5,(48,b))/4]:
            cal=rng.random(200)
            names=["fixed","lag1","lag4","scan","scan_h8","scan_h2","scan_z3","ew50"]
            q,w,_=policies(x,cal,c,names)
            ref=past_decisions(x,cal,c,np.zeros_like(x),CFG)
            for k in names:
                np.testing.assert_array_equal(q[k],ref["ew" if k=="ew50" else k].cutoff)
            all_names=sum(GRID.values(),[])
            original=policies(x,cal,c,all_names)[0]
            for t in (0,1,2,4,8,15):
                changed=x.copy()
                changed[t:]=rng.random(changed[t:].shape)
                for k,val in policies(changed,cal,c,all_names)[0].items():
                    np.testing.assert_array_equal(val[:t+1],original[k][:t+1])
print("Frozen controller equivalence and prefix tests passed.")
for case,count in [("reference",9600),("scale",21600),("ablation",17280),("natural",864)]:
    x=pd.read_csv(OUT/(case+".csv"))
    assert len(x)==count and not x.duplicated(list(x.columns[:10])).any()
    assert x.iloc[:,10:].drop(columns=["matched_B","matched_I","intact"]).notna().all().all()
    assert (x["flip"]+1e-12>=x.abs_volume).all()
    np.testing.assert_allclose(x.wrong,x.risk_B*x.cov_B-x.risk_I*x.cov_I,atol=1e-12)
    assert (x[x.method=="fixed"][["flip","excess","wrong"]]==0).all().all()
    if case=="reference":
        y=pd.read_csv("results/controller/test/summary.csv")
        z=x[x.method.isin(["fixed","lag1","lag4","ew50","scan","scan_h8"])].replace({"method":{"ew50":"ew"},"score":{"score":"msp"}})
        for k,layout in [("B","blocked"),("I","interleaved")]:
            t=z.merge(y[y.schedule==layout],on="dataset seed score target order method".split(),validate="1:1")
            assert len(t)==5760
            for a,b in [("local_gap","gap"),("coverage","cov"),("risk","risk")]:
                np.testing.assert_allclose(t[a],t[b+"_"+k],atol=1e-12)
    print(case,count,"rows verified")
