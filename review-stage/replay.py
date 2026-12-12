"""Exploratory paired replays. Run from the release root. All rates are fractions."""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from src.controllers import top_cut,scan_choice,ew_cut,quota
from src.scenarios import make_orders

CFG=json.loads(Path("configs/controllers.json").read_text())
GRID={"lag":["lag1","lag2","lag4","lag8"],"ew":["ew25","ew50","ew75","ew90"],
      "scan":["scan_h2","scan","scan_h8","scan_z3"]}
SCORES=["score","margin"]
C=CFG["targets"]
def cache(p):
    with np.load(p) as z:return dict(z)
def frozen(dataset,seed,split):
    return cache(f"results/streams/{dataset}_s{seed}_{split}.npz")

def policies(x,cal,c,names,blind=None):
    x=x.astype(float)
    t,b=x.shape
    steps=np.arange(t)
    prior=top_cut(cal,c)
    cuts=np.full((9,t),prior,dtype=float)
    qs={"fixed":cuts[0]}
    windows={}
    for h in range(1,9):
        hist=sliding_window_view(x[:-1],(h,b))[:,0]
        cuts[h,h:]=top_cut(hist.reshape(t-h,-1),c)
        if h in (1,2,4,8):
            qs[f"lag{h}"]=cuts[np.minimum(h,steps),steps]
    for name in names:
        if name.startswith("ew"):
            q=np.full(t,prior,dtype=float)
            for h in range(1,9):
                end=h+1 if h<8 else t
                a=sliding_window_view(x[:-1],(h,b))[:end-h,0]
                q[h:end]=ew_cut(a,c,int(name[2:])/100)
            qs[name]=q
        if name.startswith("scan"):
            H={"scan_h2":2,"scan_h8":8}.get(name,4)
            w=np.minimum(steps,H)
            for h in range(2,H+1):
                end=h+1 if h<H else t
                hist=sliding_window_view(x[:-1],(h,b))[:end-h,0]
                _,best,z=scan_choice(hist,c)
                w[h:end]=np.where(z>(3 if name=="scan_z3" else 2),best,h)
            windows[name]=w
            qs[name]=cuts[w,steps]
    if blind is not None:qs["blind"]=cuts[blind,steps]
    return {k:qs[k] for k in names},windows,cuts

def validation():
    names=sum(GRID.values(),[])
    rows=[]
    for d,s in itertools.product(CFG["datasets"],CFG["seeds"]):
        z=frozen(d,s,"val")
        for o in range(24):
            for layout,a in make_orders(len(z["id"]),"val",o,CFG).items():
                for f,c in itertools.product(SCORES,C):
                    x=z[f][a.condition,a.origin]
                    for m,q in policies(x,z["cal_"+f],c,names)[0].items():
                        rows.append([d,s,o,layout,f,c,m,abs((x>=q[:,None]).mean(1)-c).mean()])
    frame=pd.DataFrame(rows,columns="dataset seed order layout score target method gap".split())
    frame.to_csv(OUT/"validation.csv",index=False)
    loss=frame.groupby("method").gap.mean()
    pick={k:min(v,key=lambda m:loss[m]) for k,v in GRID.items()}
    (OUT/"choices.json").write_text(json.dumps(dict(loss=loss.to_dict(),selected=pick),indent=2))
    print(pick,flush=True)

def schedules(n,b,L,a,o,views,rgb):
    pool=views if rgb else list(range(7))
    cfg=dict(CFG,conditions=pool,block_size=b,episode_blocks=L,
             split_sweeps={"test":n//(b*L)},base_seed=CFG["base_seed"]+a*701)
    pair=make_orders(n*len(views) if rgb else 10000,"test",o,cfg)
    result={}
    for name,v in pair.items():
        take=np.isin(v.condition,views)
        cond=v.condition[take].reshape(-1,b)
        ids=v.origin[take].reshape(-1,b)
        if rgb: # fixed partition ranks within each source, independent of arrival order
            ids=ids.copy()
            for j in views:
                use=cond==j
                ids[use]=ids[use].argsort().argsort()
            ids=ids+n*cond
        result[name]=(cond,ids)
    if rgb:
        perm=np.random.default_rng([678,o]).permuted(np.arange(72).reshape(6,12),axis=1).ravel()
        result["intact"]=tuple(x[perm] for x in result["blocked"])
    return result

def paired(z,v,d,s,n,b,L,a,views,case,orders,chosen):
    rgb=d=="rgb"
    full=case in ("original","rgb")
    names=list(dict.fromkeys(["fixed","lag1","lag2","lag4","lag8","ew50","scan"]+list(chosen.values())))
    maps=[schedules(n,b,L,a,o,views,rgb) for o in range(orders)]
    base=np.sort(maps[0]["blocked"][1].ravel())
    origin_cond=maps[0]["blocked"][0].ravel()[maps[0]["blocked"][1].ravel().argsort()]
    assert len(np.unique(base))==n*len(views)
    for f,c in itertools.product(SCORES,C):
        cal=z["cal_"+f]
        if v is not None:
            # Same held-out validation origin appears once, with one balanced assigned view.
            va=make_orders(len(v["id"]),"val",0,CFG)["blocked"]
            mix=top_cut(v[f][va.condition,va.origin].ravel(),c)
        assert orders%4==0
        for o in range(0,orders,4):
            outs=[]
            for r in range(o,o+4):
                rec={}
                for k,(cond,idx) in maps[r].items():
                    flat=idx.ravel()
                    inv=flat.argsort()
                    assert np.array_equal(flat[inv],base)
                    x=z[f].ravel()[idx] if rgb else z[f][cond,idx]
                    qs,w,cuts=policies(x,cal,c,names)
                    if v is not None:qs["mix_fixed"]=np.full(len(x),mix)
                    err=(z["pred"].ravel()[idx]!=z["y"].ravel()[idx]) if rgb else (z["pred"][cond,idx]!=z["y"][idx])
                    truth=err.ravel()[inv]
                    assert np.array_equal(cond.ravel()[inv],origin_cond)
                    rec[k]=(x,inv,qs,w["scan"],cuts,truth)
                outs.append(rec)
            records=[]
            for j,rec in enumerate(outs):
                stats={}
                for k,(x,inv,qs,w,cuts,truth) in rec.items():
                    # Swap entire independent pairs. The two orders used to
                    # estimate excess never supply each other's histories.
                    other=outs[j^2][k][3]
                    qs["blind"]=cuts[other,np.arange(len(x))]
                    for m,q in qs.items():
                        mask=x>=q[:,None]
                        idmask=mask.ravel()[inv]
                        local=abs(mask.mean(1)-c).mean()
                        risk=truth[idmask].mean()
                        matched=np.nan
                        if full:
                            # Offline rank of signed distance to each time-specific cutoff
                            delta=(x-q[:,None]).ravel()[inv]
                            matched=truth[np.argsort(-delta,kind="stable")[:quota(c,len(delta))]].mean()
                        stats[m,k]=(idmask,local,risk,matched)
                records.append(stats)
            for j,rec in enumerate(records):
                for m,k in rec:
                    if k!="blocked":continue
                    B,lb,rb,mb=rec[m,k]
                    I,li,ri,mi=rec[m,"interleaved"]
                    B2=records[j^1][m,k][0]
                    I2=records[j^1][m,"interleaved"][0]
                    # Both directions averaged over even/odd rows. Negative estimates are retained.
                    bb=(B!=B2).mean()
                    ii=(I!=I2).mean()
                    cross=(B!=I2).mean()
                    intact=(B!=rec[m,"intact"][0]).mean() if rgb else np.nan
                    if m in ("fixed","mix_fixed"):
                        assert np.array_equal(B,I) and bb==ii==0 and (not full or mb==mi)
                    delta=B.astype(float)-I
                    wrong=(delta*truth).mean()
                    yield [case,d,s,a,b,L,o+j,f,c,m,lb,li,B.mean(),I.mean(),rb,ri,mb,mi,
                           abs(delta).mean(),abs(delta.mean()),wrong,wrong-delta.mean()*truth.mean(),
                           bb,ii,cross,cross-(bb+ii)/2,intact]

def evaluate():
    pick=json.loads((OUT/"choices.json").read_text())["selected"]
    cols="case dataset seed assignment block episode order score target method gap_B gap_I cov_B cov_I risk_B risk_I matched_B matched_I flip abs_volume wrong realloc BB II cross excess intact".split()
    def save(rows,name):
        df=pd.DataFrame(rows,columns=cols)
        df.to_csv(OUT/(name+".csv"),index=False)
        df.groupby(["case","block","episode","method"])[cols[10:]].mean().to_csv(OUT/(name+"_means.csv"))
        print(name,len(df),flush=True)
    save(paired(cache(OUT/"rgb.npz"),None,"rgb",0,1800,50,6,0,[0,1],"rgb",24,pick),"natural")
    rows=[]
    for d,s in itertools.product(CFG["datasets"],CFG["seeds"]):
        z=frozen(d,s,"test")
        v=frozen(d,s,"val")
        rows.extend(paired(z,v,d,s,1400,50,7,0,list(range(7)),"original",24,pick))
    save(rows,"reference")
    rows=[]
    for d,s in itertools.product(CFG["datasets"],CFG["seeds"]):
        z=frozen(d,s,"test")
        for a in (1,2,3):
            for b,L in [(50,1),(50,4),(50,7),(50,14),(100,7)]:
                rows.extend(paired(z,None,d,s,1400,b,L,a,list(range(7)),"scale",4,pick))
        print(d,s,flush=True)
    save(rows,"scale")

if __name__=="__main__":
    if sys.argv[1]=="validation":validation()
    elif sys.argv[1]=="test":evaluate()
    else:raise ValueError("use validation or test")
