"""Turn the locked test result files into CVPR table rows, values and a figure."""
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results/analysis"
P = ROOT / "paper"
T = P / "tables"
FIG = P / "figures"
CFG = json.loads((ROOT / "configs/controllers.json").read_text())
METHODS = CFG["primary"]
B, I = CFG["schedule"]
NAMES = dict(zip(METHODS, ["Fixed","Lag-1","Lag-4","EW","SGD","Scan","Random","Top"]))
NAME = dict(zip(METHODS, [r"\fixed",r"\lagone",r"\lagfour",r"\ew",r"\sgd",r"\scan",r"\randomquota",r"\topquota"]))


def save(name, rows):
    lines = [" & ".join(r) + r" \\" if isinstance(r,list) else r for r in rows]
    path = T / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n" + r"\bottomrule" + "\n",encoding="utf-8")


def pc(v,dec=2):
    return f"{100*v:.{dec}f}"


def sgn(v,dec=2):
    return f"$"+f"{100*v:+.{dec}f}"+"$"


def ms(v,s):
    return f"{pc(v)}" + r"$\,\pm\,$" + pc(s)


def turnover(f):
    plt.rcParams.update({"font.size":7.6,"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "text.color":"#192E43","axes.labelcolor":"#192E43",
                         "axes.edgecolor":"#B1C1CF","axes.spines.right":False,
                         "axes.spines.top":False,"axes.spines.left":False,
                         "xtick.color":"#192E43","ytick.color":"#192E43",
                         "xtick.major.size":1.8,"ytick.major.size":0})
    fig, ax=plt.subplots(figsize=(3.25,1.84))
    fig.subplots_adjust(left=.185,right=.967,top=.793,bottom=.178)
    g=f.loc[METHODS[:6]]
    y=np.arange(6)[::-1]
    left,right=g.absolute_change_mean*100,g.flip_rate_mean*100
    ax.set_yticks(y,list(NAMES.values())[:6])
    ax.set_xlim(-.33,11.78)
    ax.set_ylim(-.56,5.52)
    ax.grid(axis="x",lw=.45,c="#DDE5EC")
    ax.set_axisbelow(True)
    ax.set_xticks(range(0,11,2))
    ax.hlines(y,left,right,lw=1.1,color="#A4B8C4")
    ax.scatter(right,y,color="#AD461B",s=18,label="IDs flipped (%)",zorder=3)
    ax.scatter(left,y,facecolors="white",edgecolors="#165B88",s=16,marker="s",
               linewidths=1.05,label="Volume gap (pp)",zorder=4)
    for yi,x in zip(y,right):
        ax.text(x+.32,yi,f"{x:.1f}",ha="left",va="center",fontsize=7.1,color="#823415")
    fig.legend(loc="upper center",bbox_to_anchor=(.5,1.04),ncol=2,frameon=False,
               columnspacing=.9,handletextpad=.2,handlelength=1.0,fontsize=7.45)
    fig.savefig(FIG/"turnover.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    T.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    for fig in ["coverage_contrasts.pdf", "local_vs_global.pdf"]:
        shutil.copyfile(ROOT / "figures" / fig, FIG / fig)
    d=pd.read_csv(A/"main.csv").set_index(["schedule","method"])
    f=pd.read_csv(A/"flips.csv").set_index("method")
    c=pd.read_csv(A/"comparisons.csv").set_index(["schedule","baseline"])
    t=pd.read_csv(A/"mask_transport.csv").set_index("method")
    u=pd.read_csv(A/"whole_block_summary.csv").set_index("method")
    a=pd.read_csv(A/"controller_latency.csv").set_index("method")
    v=json.loads((ROOT/"results/vision/summary.json").read_text())
    diagnostic=json.loads((A/"diagnostics.json").read_text())
    assert diagnostic["split"]=="test" and diagnostic["checks"]=="passed"
    assert (d.risk_defined == 960).all() and diagnostic["zero_admissions"]==0
    assert (f.loc["fixed","flip_rate_mean"] == 0 and u.loc["fixed","flip_rate"] == 0
            and u.loc["oracle","flip_rate"] == 0)
    assert np.allclose(t.BB,d.loc[B].loc[t.index].local_gap_mean)
    assert np.allclose(t.II,d.loc[I].loc[t.index].local_gap_mean)
    turnover(f)
    vals={
        "LagFourFlip":pc(f.loc["lag4","flip_rate_mean"]),
        "LagFourAbs":pc(f.loc["lag4","absolute_change_mean"]),
        "ScanFlip":pc(f.loc["scan","flip_rate_mean"]),
        "ScanAbs":pc(f.loc["scan","absolute_change_mean"]),
        "ScanWhole":pc(u.loc["scan","flip_rate"]),
        "ScanCov":pc(f.loc["scan","reallocation_mean"],3),
        "ScanVol":pc(f.loc["scan","volume_mean"],3),
        "ScanWrong":pc(f.loc["scan","wrong_change_mean"],3),
        "ScanBlock":pc(c.loc[(B,"lag4"),"mean"],3),
        "ScanMix":pc(c.loc[(I,"lag4"),"mean"],3),
        "ScanBlockAbs":pc(abs(c.loc[(B,"lag4"),"mean"]),3),
        "ScanBlockRisk":pc(d.loc[(B,"scan"),"risk_mean"]),
        "ScanMixRisk":pc(d.loc[(I,"scan"),"risk_mean"]),
        "FixedExpected":pc(t.loc["fixed","expected_fixed"],4),
        "FixedObserved":pc(t.loc["fixed","II"],4),
        "ScanTime":f"{a.loc['scan','median_us_per_block']:.2f}",
        "PoolTime":f"{a.loc['lag4','median_us_per_block']:.2f}",
    }
    for k,label in [("mnist","Digits"),("fashion","Fashion")]:
        latency=v[k]["clean_calibration_50_image_batch_ms"]
        vals[label+"Time"]=f"{latency['median']:.3f}"
        vals[label+"Tail"]=f"{latency['p95']:.3f}"
        vals[label+"Train"]=f"{v[k]['training_seconds']['total']:.2f}"
    (T/"values.tex").write_text("".join("\\newcommand{\\"+k+"}{"+z+"}\n" for k,z in vals.items()))
    main,transport, flips, whole, timing, onset = [],[],[],[],[],[]
    for m in METHODS:
        if m=="random":
            for rows in [main,flips,whole]: rows.append(r"\midrule")
        line=[NAME[m]]
        for s in [B,I]:
            x=d.loc[(s,m)]
            line.extend([pc(x.coverage_mean),ms(x.local_gap_mean,x.local_gap_sd),
                         pc(x.global_gap_mean),pc(x.risk_mean),pc(x.wrong_admission_rate_mean)])
        main.append(line)
        x=f.loc[m]
        flips.append([NAME[m],ms(x.flip_rate_mean,x.flip_rate_sd),sgn(x.signed_change_mean,3),
            pc(x.absolute_change_mean,3),sgn(x.wrong_change_mean,3),sgn(x.volume_mean,3),
            sgn(x.reallocation_mean,3),pc(x.blocked_only_rate_mean),pc(x.interleaved_only_rate_mean)])
        z=u.loc[m]
        whole.append([NAME[m]]+[pc(z[k]) for k in ["flip_rate","original_local_gap",
            "shuffled_local_gap","original_coverage","shuffled_coverage","original_risk","shuffled_risk"]])
        if m in METHODS[:6]:
            x=t.loc[m]
            transport.append([NAME[m]]+[pc(x[k]) for k in ["BB","BI","IB","II"]]+
                             [sgn(x[k]) for k in ["grouping","mask","total"]]+[pc(z.flip_rate)])
            sec=a.loc[m]
            timing.append([NAME[m]]+[f"{sec[k+'_us_per_block']:.2f}" for k in ["median","q25","q75","p95"]])
            z=d.loc[(B,m)]
            onset.append([NAME[m],pc(z.onset_gap_mean),pc(z.steady_gap_mean),pc(z.cancellation_mean),
                          pc(d.loc[(I,m),"cancellation_mean"])])
    for k,rows in [("main",main),("transport",transport),("flips",flips),("whole",whole),
                   ("timing",timing),("onset",onset)]:
        save(k,rows)
    abl=[]
    for m,name in [("lag4","No trigger"),("scan",r"\scan{} default"),("scan_z1",r"Level 1"),
                   ("scan_z3",r"Level 3"),("scan_h2","Cap 2"),("scan_h8","Cap 8"),
                   ("sgd_slow",r"\sgd{} 0.05"),("sgd",r"\sgd{} 0.20"),("sgd_fast",r"\sgd{} 0.80")]:
        if m=="sgd_slow": abl.append(r"\midrule")
        abl.append([name]+[pc(d.loc[(s,m),k]) for s in [B,I] for k in ["local_gap_mean","global_gap_mean"]])
    save("ablation",abl)
    stat=[]
    for (s,m),x in c.iterrows():
        mant,exp=f"{x.p_bonferroni:.2e}".split("e")
        stat.append([s.title(),NAME[m],sgn(x["mean"],3),
                     "$["+pc(x.lo,3)+","+pc(x.hi,3)+"]$",
                     "$"+mant+r"\times 10^{"+str(int(exp))+"}$",
                     "$["+pc(x.minimum,3)+","+pc(x.maximum,3)+"]$",
                     "$["+pc(x.loo_min,3)+","+pc(x.loo_max,3)+"]$"])
    save("comparisons",stat)
    groups=[]
    for cat in ["dataset","score","target","seed"]:
        h=pd.read_csv(A/f"by_{cat}.csv")
        if groups: groups.append(r"\midrule")
        for key,g in h.groupby(cat):
            row=g.set_index(["schedule","method"])
            name={"fashion":"Fashion","mnist":"MNIST","msp":"MSP","margin":"Gap"}.get(key,str(key))
            if cat=="target": name=f"$c={key:.2f}$"
            if cat=="seed": name="Seed "+name
            groups.append([name]+[pc(row.loc[(s,m),"local_gap_mean"]) for s in [B,I] for m in METHODS[:6]])
    save("strata",groups)
    acc=[]
    for key,item in zip(CFG["conditions"],["Clean", "Noise 0.15","Noise 0.35","Blur 1","Blur 2","Shift 2","Shift 5"]):
        cells=[v[k]["test"]["accuracy"][key] for k in ["mnist","fashion"]]
        acc.append([item]+[ms(x["mean"],x["sample_sd"]) for x in cells])
    save("accuracy",acc)
    changes=pd.read_csv(A/"paired_deltas.csv")
    ch=changes[(changes.baseline=="lag4") & (changes.schedule==B)]
    print(ch.groupby(["dataset","target","score"]).delta.mean()*100)
    view=pd.read_csv(ROOT / "reviews/view_reallocation.csv")
    view = view[(view.dataset=="both") & (view.method=="scan")].set_index("assigned_view")
    assert len(view)==7 and (view.arrivals==960*1400).all()
    views=[]
    tags=["Clean","Noise 0.15","Noise 0.35","Blur 1","Blur 2","Shift 2","Shift 5"]
    for key,item in zip(CFG["conditions"],tags):
        x=view.loc[key]
        vals_obs=[x.flips/x.arrivals, x.blocked_minus_interleaved_admissions/x.arrivals,
                  x.blocked_minus_interleaved_errors/x.arrivals]
        assert np.allclose(np.array(vals_obs)*100,[x.flip_percent,x.delta_coverage_pp,x.delta_wrong_per_100],atol=1e-8,rtol=0)
        views.append([item,pc(vals_obs[0]),sgn(vals_obs[1]),sgn(vals_obs[2])])
    assert abs(view.flips.sum()/view.arrivals.sum() - f.loc["scan","flip_rate_mean"]) < 1e-11
    assert abs(view.blocked_minus_interleaved_errors.sum()/view.arrivals.sum() - f.loc["scan","wrong_change_mean"]) < 1e-11
    save("view",views)
    print(vals)


if __name__=="__main__":
    main()
