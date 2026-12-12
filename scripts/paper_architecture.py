"""Paired chronology and temporal dataflow, rendered from the actual test design."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import make_orders

INK, BLUE, ORANGE, GRAY = "#192E43", "#165B88", "#AB451B", "#627587"
TOOTH = "#BBC9D3"
CMAP = LinearSegmentedColormap.from_list("ice", [(0., "#f5f7fa"), (.20, "#87c4d9"), (1., "#123c63")])
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "text.color": INK,
                     "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})


def architecture(write_trace=True):
    cfg = json.loads((ROOT / "configs/controllers.json").read_text())
    assert cfg["conditions"] == ["clean","noise1","noise2","blur1","blur2","translate1","translate2"]
    assert cfg["block_size"] == 50 and cfg["episode_blocks"] == 7
    sched = make_orders(10000, "test", 0, cfg)
    fig = plt.figure(figsize=(6.85, 2.62))
    w, h = np.array(fig.get_size_inches()) * 72
    a = fig.add_axes([0,0,1,1], xlim=(0,w), ylim=(0,h))
    a.axis("off")

    def text(x,y,s,size=8,bold=False,col=INK,align="left"):
        return a.text(x,y,s,ha=align,va="center",fontsize=size,
                      fontweight="bold" if bold else "normal",color=col)

    def line(x0,y0,x1,y1,dashed=False):
        return a.plot([x0,x1],[y0,y1],lw=.6,c=TOOTH,ls="--" if dashed else "-",zorder=0)

    def box(x,y,ww,hh,t1,t2,orange=False):
        col = ORANGE if orange else BLUE
        fill = "#FFF2E8" if orange else "#EEF5F9"
        a.add_patch(FancyBboxPatch((x,y),ww,hh,boxstyle="round,pad=0,rounding_size=2",
                                   lw=.7, ec=col, fc=fill))
        text(x+ww/2,y+hh/2+5,t1,7.35,True,col,"center")
        text(x+ww/2,y+hh/2-5,t2,7.4,False,INK,"center")

    def arrow(x,y,xx,yy):
        a.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle="-|>",color=GRAY,
                                    mutation_scale=7,shrinkA=0,shrinkB=0,lw=.9))
    # Each tile is a count (0..50) for a real 50-item block. No fitted outcome is used.
    ticks = [1,8,15,22,29,36,43,49]
    tags = ["Clean", "Noise 1", "Noise 2", "Blur 1", "Blur 2", "Shift 1", "Shift 2"]
    grid_left = [34,252]
    counts_out = {}
    for ix,(tag,label) in enumerate([("blocked","a   Blocked"),("interleaved","b   Interleaved")]):
        sc = sched[tag]
        right = grid_left[ix]
        counts = np.stack([np.sum(sc.condition[:49] == j, axis=1) for j in range(7)])
        assert counts.shape == (7,49) and np.all(counts.sum(0)==50) and np.all(counts.sum(1)==350)
        counts_out[tag] = counts.tolist()
        step=3.62
        ytop=166
        row=8.35
        text(right-33,h-8,label,8.3,True)
        text(right+49*step,h-8,"Block in first sweep",7.25,False,GRAY,"right")
        for r,n in enumerate(tags):
            text(right-4,ytop-(r+.5)*row,n,7,False,INK,"right")
            for c,value in enumerate(counts[r]):
                a.add_patch(Rectangle((right+c*step,ytop-(r+1)*row),step,row,ec="white",
                                      fc=CMAP(value/50),lw=.16))
        for c in ticks:
            text(right+(c-.5)*step,ytop+5.2,str(c),6.9,False,GRAY,"center")
    text(463,h-8,"Count",7.3,True,INK,"center")
    for j,v in enumerate([50,25,10,5,0]):
        yy=161-j*12.2
        a.add_patch(Rectangle((448,yy-4),13,8,fc=CMAP(v/50),lw=.3,ec=TOOTH))
        text(467,yy,str(v),7.1)
    line(1,100,w-1,100)
    text(1,91,"c   One cutoff, fixed before the block starts",8.35,True)
    text(w-1,91,"Audit joins outcomes by image ID",7.4,False,ORANGE,"right")
    box(2,49,103,28,"Completed blocks","past scores only")
    box(2,9,103,28,"Current image","frozen classifier")
    box(124,49,97,28,"Threshold policy",r"choose $\tau_t$")
    box(124,9,97,28,"Confidence",r"score $s_i$")
    box(259,29,101,28,"Admit or defer",r"admit if $s_i\geq \tau_t$")
    box(388,29,103,28,"Offline evaluation","coverage and error",True)
    arrow(106,63,122,63); arrow(106,23,122,23)
    a.plot([222,240,240],[63,63,50],lw=.9,color=GRAY)
    a.plot([222,240,240],[23,23,36],lw=.9,color=GRAY)
    arrow(240,50,257,50); arrow(240,36,257,36); arrow(361,43,386,43)
    text(439,72,"True labels",7.5,True,ORANGE,"center"); arrow(439,66,439,59)
    out = ROOT / "build/figures"
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "architecture.pdf", metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)
    if not write_trace:
        return
    raw = ROOT / "results/analysis"
    raw.mkdir(exist_ok=True, parents=True)
    (raw / "paper_schedule_order0.json").write_text(json.dumps(
        {"source":"src.scenarios.make_orders(10000, 'test', 0, cfg)", "sweep":0,
         "row_order":cfg["conditions"],"counts":counts_out}, indent=1)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", action="store_true", help="Update only the figure, not the archived schedule trace.")
    architecture(write_trace=not parser.parse_args().figure_only)
