from pathlib import Path
import itertools, numpy as np, pandas as pd
from scipy.stats import t
from paths import DATA as R
for table,label in [("reference","原灰度"),("natural","彩色"),("ablation","消融"),("mobile","第二架构")]:
    x=pd.read_csv(R/(table+".csv"))
    print(label)
    print((x[x.method=="scan"].groupby("case")[["flip","cross","BB","II","excess","intact","wrong","abs_volume"]].mean()*100).round(3).to_string())
    print((x[x.method.isin(["lag4","ew50","scan_h8","scan","blind","mix_fixed"])].groupby(["case","method"])[["gap_B","gap_I","matched_B","matched_I"]].mean()*100).round(3).to_string())
    assert (x[x.method=="fixed"].flip==0).all()
    assert np.allclose(x.excess, x.cross-(x.BB+x.II)/2)
    assert np.allclose(x.wrong,x.cov_B*x.risk_B-x.cov_I*x.risk_I)
m=pd.read_csv(R/"transfer_raw.csv")
np.testing.assert_allclose(m.realloc,m.between+m.within)
z=pd.read_csv(R/"transfer.csv")
for r in z.itertuples():
    x=m[m.model==r.model].groupby(["order","L"])[r.metric].mean().unstack()
    diff=x[18]-x[1]
    np.testing.assert_allclose([r.estimate,r.lo,r.hi],[diff.mean(),*t.interval(.95,11,loc=diff.mean(),scale=diff.sem())])
assert len(m)==480
print("Transfer checks passed.")
