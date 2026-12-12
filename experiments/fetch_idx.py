"""Retrieve only public IDX archives specified by the frozen project."""
from pathlib import Path
import json, hashlib, urllib.request, concurrent.futures
cfg=json.loads(Path("configs/vision.json").read_text())
def download(job):
    d,f=job
    spec=cfg["sources"][d]
    p=Path("data/idx")/d/f
    p.parent.mkdir(parents=True,exist_ok=True)
    for url in spec["mirrors"]:
        try:
            data=p.read_bytes() if p.exists() else urllib.request.urlopen(url+f,timeout=35).read()
            if hashlib.sha256(data).hexdigest()!=spec["sha256"][f]: raise ValueError("invalid archive")
            if not p.exists(): p.write_bytes(data)
            return str(p)
        except (OSError,ValueError) as e: print(d,f,e,flush=True)
    raise RuntimeError(str(p))
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    print(list(pool.map(download,[(d,f) for d,s in cfg["sources"].items() for f in s["sha256"]])))
