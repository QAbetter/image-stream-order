"""Extract two prespecified adverse episodes from real archived controller outputs."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import make_orders

def main():
    cfg = json.loads((ROOT / "configs/controllers.json").read_text())
    p = ROOT / "results/controller/test"
    summaries = pd.read_csv(p/"summary.csv")
    rows = summaries.query('seed == 0 and order == 0 and score == "msp" and target == 0.9 and method == "scan"')
    detail = pd.read_csv(p/"blocks_order0.csv")
    scenes = make_orders(10000, "test", 0, cfg)
    b, u = scenes["blocked"], scenes["interleaved"]
    start = np.where(b.condition[:, 0] == cfg["conditions"].index("translate2"))[0][0]
    B=cfg["block_size"]
    records, all_blocks = [], []
    with np.load(p / "blocks.npz") as pack:
        masks = pack["mask_packed"]
    for dataset in ["mnist", "fashion"]:
        a, z = (rows[(rows.dataset==dataset)&(rows.schedule==k)].row_id.item() for k in ["blocked","interleaved"])
        mb, mu = (np.unpackbits(masks[r],bitorder="little",count=b.origin.size).astype(bool)
                  for r in [a,z])
        inv = np.full(10000,-1,dtype=int)
        inv[u.origin.ravel()] = np.arange(b.origin.size)
        match = inv[b.origin.ravel()]
        assert (match >= 0).all() and np.array_equal(u.condition.ravel()[match],b.condition.ravel())
        with np.load(ROOT/f"results/streams/{dataset}_s0_test.npz", allow_pickle=False) as scores:
            y = scores["y"][b.origin]
            pred = scores["pred"][b.condition,b.origin]
            msp = scores["score"][b.condition,b.origin]
            ids = scores["id"][b.origin]
        checks = detail[detail.row_id==a].set_index("block")
        alt = detail[detail.row_id==z].set_index("block")
        assert np.array_equal(mb,(msp.astype(float)>=checks.cutoff.to_numpy()[:,None]).ravel())
        assert np.array_equal(mu[match],msp.ravel().astype(float)>=alt.cutoff.to_numpy()[match//B])
        eps = checks.iloc[start:start+7].copy().reset_index()
        assert (eps.condition=="translate2").all()
        eps.insert(0, "dataset",dataset)
        all_blocks.append(eps)
        mask = (pred!=y).ravel() & mb
        mask[:start*B] = False
        mask[(start+7)*B:] = False
        flip = mask & (~mu[match])
        if not mask.any():
            raise RuntimeError("No adverse case; report this finding, do not switch cohorts")
        pos=int(np.flatnonzero(flip if flip.any() else mask)[0])
        altpos=int(match[pos])
        records.append(dict(dataset=dataset,seed=0,method="scan",target=.90,score="msp",order=0,
            view="translate2", id=int(ids.ravel()[pos]),label=int(y.ravel()[pos]),
            prediction=int(pred.ravel()[pos]),msp=float(msp.ravel()[pos]),
            blocked_block=pos//B, blocked_position=pos%B, blocked_cutoff=float(checks.at[pos//B,"cutoff"]),
            blocked_accept=int(mb[pos]), interleaved_block=altpos//B,interleaved_position=altpos%B,
            interleaved_cutoff=float(alt.at[altpos//B,"cutoff"]),interleaved_accept=int(mu[altpos]),
            episode_start=int(start),episode_wrong_admissions=int(mask.sum()),episode_admissions=int(eps.accepted.sum()),
            episode_wrong_b_only=int(flip.sum())))
    ids = pd.DataFrame(records)
    obs = pd.concat(all_blocks)
    out = ROOT/"build/statistics"
    out.mkdir(parents=True,exist_ok=True)
    ids.to_csv(out/"case_ids.csv",index=False,float_format="%.15g")
    obs.to_csv(out/"case_blocks.csv",index=False,float_format="%.15g")
    print(ids.to_string(index=False))
    print(obs[["dataset","block","accepted","accepted_errors","all_errors","cutoff","window"]].to_string(index=False))
    plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "text.color":"#192E43","axes.labelcolor":"#192E43",
                         "axes.edgecolor":"#B1C1CF","axes.spines.right":False,
                         "axes.spines.top":False,"axes.spines.left":False,
                         "xtick.color":"#192E43","ytick.color":"#192E43",
                         "xtick.major.size":0,"ytick.major.size":0})
    fig,axes=plt.subplots(1,2,figsize=(6.85,2.02))
    fig.subplots_adjust(left=.081,right=.986,top=.765,bottom=.24,wspace=.13)
    for ax,(dataset,title) in zip(axes,[("mnist","MNIST"),("fashion","Fashion-MNIST")]):
        g=obs[obs.dataset==dataset]
        ax.set_axisbelow(True)
        ax.set_ylim(0,51)
        ax.grid(axis="y",c="#DDE5EC",lw=.55)
        x=g.block.to_numpy()
        ax.bar(x,g.accepted,color="#8AC2DB",width=.71,label="Correct admissions")
        ax.bar(x,g.accepted_errors,color="#AD461B",width=.71,label="Wrong admissions")
        ax.axhline(45,lw=.9,c="#192E43",ls="--",label="Target: 45 of 50")
        ax.set_xticks(x)
        ax.set_yticks([0,10,20,30,40,50])
        ax.set_xlabel("Block index (zero-based)")
        ax.set_title(title,loc="left",fontsize=8.8,fontweight="bold",pad=4)
    axes[0].set_ylabel("Images admitted")
    hh,ll = axes[0].get_legend_handles_labels()
    fig.legend(hh,ll,loc="upper center",bbox_to_anchor=(.5,1.04),ncol=3,frameon=False,
               fontsize=7.8,handlelength=1.35)
    (ROOT/"build/figures").mkdir(parents=True,exist_ok=True)
    fig.savefig(ROOT/"build/figures/cases.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__=="__main__":
    main()
