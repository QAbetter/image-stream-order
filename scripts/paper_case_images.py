"""Render the exact, traced main-supplement cases, without bundling input archives."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vision_streams import idx, normalized, view

FASHION = "T-shirt/top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot".split(",")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT/"data/idx")
    args = p.parse_args()
    cfg = json.loads((ROOT/"configs/vision.json").read_text())
    with (ROOT/"results/analysis/case_ids.csv").open() as f:
        cases = list(csv.DictReader(f))
    if not cases:
        raise ValueError("No traced cases to show")
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8,
                         "text.color":"#192E43","axes.titlepad":4})
    fig, axes = plt.subplots(len(cases),2,figsize=(3.20,1.66*len(cases)),
                             squeeze=False,constrained_layout=False)
    fig.subplots_adjust(left=.05,right=.95,bottom=.13,top=.91,wspace=.18,hspace=.44)
    for ax, item in zip(axes, cases):
        ds = item["dataset"]
        ident = int(item["id"])
        x_u8,y = idx(args.cache,cfg,ds,"test")
        x = normalized(x_u8)
        vx = view(x,cfg,ds,"test",item["view"])
        target,pred = int(item["label"]),int(item["prediction"])
        assert int(y[ident])==target
        false_c = "admitted only in B" if int(item["blocked_accept"]) and not int(item["interleaved_accept"]) else "admitted in B"
        name = "MNIST" if ds=="mnist" else "Fashion-MNIST"
        target = str(target) if ds=="mnist" else FASHION[target]
        pred = str(pred) if ds=="mnist" else FASHION[pred]
        for col, image, title, desc in [
            (0,x[ident],name+" #"+str(ident), "Label: "+target),
            (1,vx[ident],"5-pixel shift", "Pred: "+pred+"\n"+false_c),
        ]:
            ax[col].imshow(image,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax[col].set_title(title)
            ax[col].set_xlabel(desc,fontsize=7)
            ax[col].set_xticks([]);ax[col].set_yticks([])
            for s in ax[col].spines.values():s.set_color("#A9BBCC");s.set_linewidth(.6)
    (ROOT/"build/figures").mkdir(parents=True,exist_ok=True)
    fig.savefig(ROOT/"build/figures/case_images.pdf")
    plt.close(fig)

if __name__=="__main__":
    main()
