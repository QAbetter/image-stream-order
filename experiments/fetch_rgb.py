"""Download public evaluation inputs, never execute upstream code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,shutil
base=Path("data/rgb")
base.mkdir(parents=True,exist_ok=True)
urls=["https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
      "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/mobilenetv2/cifar10_mobilenetv2_x0_5-ca14ced9.pt",
      "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt",
      *["https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_"+k+".npy" for k in ("data","labels")]]
def fetch(url):
    path=base/url.split("/")[-1]
    if not path.exists():
        with urllib.request.urlopen(url,timeout=100) as resp, path.with_suffix(".part").open("wb") as f:
            shutil.copyfileobj(resp,f)
        path.with_suffix(".part").replace(path)
    print(path,path.stat().st_size,flush=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch,urls))
