"""Exact pixel overlap between source partitions, before any augmentation."""
from collections import defaultdict
from pathlib import Path
import gzip,json,itertools,numpy as np
out=Path(__file__).resolve().parent
def pixels(d,part):
    with gzip.open(Path("data/idx")/d/(part+"-images-idx3-ubyte.gz")) as f:
        return np.frombuffer(f.read()[16:],np.uint8).reshape(-1,784)
def groups(x):
    ids=defaultdict(list)
    for i,img in enumerate(x):ids[img.tobytes()].append(i)
    return ids
report={}
for d in ("mnist","fashion"):
    train=pixels(d,"train")
    with np.load(f"results/vision/{d}_split.npz") as s:
        np.testing.assert_array_equal(np.sort(np.concatenate(list(s.values()))),np.arange(60000))
        parts={k:groups(train[s[k]]) for k in ("train","cal","val")}
    parts["test"]=groups(pixels(d,"t10k"))
    report[d]={}
    for a,b in itertools.combinations(parts,2):
        shared=parts[a].keys() & parts[b].keys()
        report[d][a+"-"+b]=dict(unique_images=len(shared),left=sum(len(parts[a][k]) for k in shared),right=sum(len(parts[b][k]) for k in shared))
    report[d]["test_seen_in_dev"]=sorted(i for k,ids in parts["test"].items() if any(k in parts[s] for s in ("train","cal","val")) for i in ids)
    report[d]["within_split_extra_copies"]={p:sum(len(v)-1 for v in g.values()) for p,g in parts.items()}
print(json.dumps(report,indent=2))
(out/"overlap.json").write_text(json.dumps(report,indent=2),encoding="utf8")
