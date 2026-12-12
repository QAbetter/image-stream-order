"""Independent stdlib recomputation of key paper macros and all duration points.

This does not import the figure generator or its pandas aggregation. Input JSON
must be the trace emitted by paper_extension.py on the candidate source.
"""
from __future__ import annotations
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
TCRIT = 2.200985160082949
A = {"Gray": "reference", "Res": "natural", "Mobile": "mobile"}

def read(stem):
    with (ROOT / "results/extended" / (stem + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def est(xs):
    assert len(xs) == 12
    m = st.mean(xs)
    h = TCRIT * st.stdev(xs)/math.sqrt(12)
    return (m,m-h,m+h)

def sensitivity():
    out = {}
    for panel, path in A.items():
        rows = [x for x in read(path) if x["method"] == "scan"]
        pair = defaultdict(list)
        for r in rows:
            pair[int(r["order"])//2].append(float(r["cross"])-(float(r["BB"])+float(r["II"]))/2)
        assert set(pair)==set(range(12))
        assert len({len(g) for g in pair.values()})==1
        out[panel] = dict(flip=st.mean(float(x["flip"]) for x in rows),
                          excess=est([st.mean(g) for _,g in sorted(pair.items())]))
    return out

def panels():
    groups=defaultdict(dict)
    for r in read("mechanism_raw"):
        if r["dataset"] not in ("mnist","fashion") or r["method"]!="scan" or r["layout"]!="free":
            continue
        key=tuple(r[k] for k in ("dataset","seed","order","score","target"))
        ell=int(r["L"]); assert ell not in groups["Gray"].setdefault(key,{})
        groups["Gray"][key][ell]=(float(r["gap"]),float(r["wrong"]),float(r["coverage"]),float(r["error"]))
    for r in read("transfer_raw"):
        p={"resnet20":"Res","mobile":"Mobile"}[r["model"]]
        key=tuple(r[k] for k in ("model","order","score","target"))
        ell=int(r["L"]); assert ell not in groups[p].setdefault(key,{})
        groups[p][key][ell]=(float(r["gap"]),float(r["wrong"]),float(r["realloc"]),0.0)
    lens={"Gray":[1,4,7,14],"Res":[1,3,6,9,18],"Mobile":[1,3,6,9,18]}
    values={}
    diffs={}
    for p,data in groups.items():
        order_pos=2 if p=="Gray" else 1
        assert len(data)==(480 if p=="Gray" else 48)
        by=defaultdict(list)
        for key,v in data.items():
            assert sorted(v)==lens[p]
            o=int(key[order_pos]); _,w0,c0,_=v[1]
            for l,(g,w,c,e) in v.items():
                adj=(w-w0)-(c-c0)*e if p=="Gray" else c-c0
                for field,x in (("gap",g),("d_wrong",w-w0),("d_v",adj)):
                    by[(o,l,field)].append(x)
        for l in lens[p]:
            for field in ("gap","d_wrong","d_v"):
                values[(p,l,field)]=est([st.mean(by[o,l,field]) for o in range(12)])
        l=lens[p][-1]
        diffs[p] = {field: est([st.mean(by[o,l,field])-st.mean(by[o,1,field]) for o in range(12)])
                    for field in ("gap","d_wrong","d_v")}
    return values,diffs

def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("trace",type=Path)
    args=a.parse_args()
    sensitivity_values=sensitivity()
    points,diffs=panels()
    archive=json.loads(args.trace.read_text())
    assert len(archive["persistence"])==len(points)
    for row in archive["persistence"]:
        key=(row["panel"],row["ell"],row["field"])
        expect=points.pop(key)
        assert all(abs(a-b)<1e-12 for a,b in zip(row["mean_lo_hi"],expect)),(key,row,expect)
    assert not points
    tex=(ROOT/"build/tables/extension_values.tex").read_text()
    macros=dict(re.findall(r"\\newcommand\{\\(Ext\w+)\}\{([+-]?\d+\.\d+)\}",tex))
    vals={}
    for p in A:
        vals.update({
            f"Ext{p}Flip":(sensitivity_values[p]["flip"],False),
            f"Ext{p}Excess":(sensitivity_values[p]["excess"][0],False),
            f"Ext{p}Gap":(diffs[p]["gap"][0],True),
            f"Ext{p}Wrong":(diffs[p]["d_wrong"][0],True),
            f"Ext{p}Realloc":(diffs[p]["d_v"][0],True),
        })
    assert set(vals)==set(macros)
    for name,(num,signed) in vals.items():
        expected=format(100*num, "+.3f" if signed else ".3f")
        assert macros[name]==expected,(name,macros[name],expected)
    for p in A:
        print(p, "scaled layout", [100*x for x in sensitivity_values[p]["excess"]],
              "scaled endpoint intervals", {k:[100*x for x in v] for k,v in diffs[p].items()})
    print(f"PASS: {len(vals)} text macros and {len(archive['persistence'])} persistence point estimates / intervals.")
if __name__=="__main__":
    main()
