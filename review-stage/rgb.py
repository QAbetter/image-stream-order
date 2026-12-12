"""One frozen RGB checkpoint. Read plain binary arrays, no external model code."""
import tarfile, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock

out=Path(__file__).resolve().parent
base=Path("data/rgb")

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,16,3,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(16)
        for j,c in enumerate([16,32,64],1):
            down=None if j==1 else nn.Sequential(nn.Conv2d(c//2,c,1,2,bias=False),nn.BatchNorm2d(c))
            first=BasicBlock(16,16) if j==1 else BasicBlock(c//2,c,2,down)
            setattr(self,"layer"+str(j),nn.Sequential(first,BasicBlock(c,c),BasicBlock(c,c)))
        self.fc=nn.Linear(64,10)

    def forward(self,x):
        x=self.bn1(self.conv1(x)).relu()
        return self.fc(self.layer3(self.layer2(self.layer1(x))).mean((2,3)))

def load(t,name):
    raw=t.extractfile("cifar-10-batches-bin/"+name+".bin").read()
    return np.frombuffer(raw,np.uint8).reshape(10000,3073)

def unique(x,seen):
    ids=[]
    for i,row in enumerate(x):
        k=row.tobytes()
        if k not in seen:
            seen.add(k)
            ids.append(i)
    return np.array(ids)

@torch.inference_mode()
def main(mobile=False):
    torch.set_num_threads(4)
    with tarfile.open(base/"cifar-10-binary.tar.gz") as t:
        seen={row.tobytes() for i in range(1,6) for row in load(t,"data_batch_"+str(i))[:,1:]}
        test=load(t,"test_batch")
    images=[test[:,1:].reshape(-1,3,32,32),np.load(base/"cifar10.1_v6_data.npy").transpose(0,3,1,2)]
    labels=[test[:,0],np.load(base/"cifar10.1_v6_labels.npy")]
    rng=np.random.default_rng(316)
    good=[rng.permutation(unique(x,seen)) for x in images]
    cal=good[0][:2000]
    ids=np.stack([good[0][2000:3800],good[1][:1800]])
    assert ids.shape==(2,1800) and not np.intersect1d(cal,ids[0]).size
    if mobile:
        from torchvision.models import mobilenet_v2
        model=mobilenet_v2(width_mult=.5,num_classes=10)
        model.features[0][0].stride=(1,1)
        model.features[2].conv[1][0].stride=(1,1)
        checkpoint="cifar10_mobilenetv2_x0_5-ca14ced9.pt"
        tag="mobile"
    else:
        model=Net()
        checkpoint="cifar10_resnet20-4118986f.pt"
        tag="rgb"
    model.load_state_dict(torch.load(base/checkpoint,weights_only=True,map_location="cpu"))
    model.eval()
    def score(x):
        x=torch.from_numpy(np.ascontiguousarray(x)).float()/255
        x=(x-torch.tensor([.4914,.4822,.4465])[None,:,None,None])/torch.tensor([.2023,.1994,.2010])[None,:,None,None]
        logits=torch.cat([model(b) for b in x.split(128)])
        prob=logits.softmax(1)
        v,p=prob.topk(2)
        return torch.stack([v[:,0],v[:,0]-v[:,1],p[:,0].float()]).numpy()
    prior=score(images[0][cal])
    msp,margin,pred=np.stack([score(x[i]) for x,i in zip(images,ids)],axis=1)
    y=np.stack([a[i] for a,i in zip(labels,ids)])
    np.savez_compressed(out/(tag+".npz"),score=msp,margin=margin,pred=pred.astype(int),y=y,cal_score=prior[0],cal_margin=prior[1],id=ids,cal_id=cal)
    info=dict(removed=[len(x)-len(i) for x,i in zip(images,good)],accuracy=(pred==y).mean(1).tolist(),
              mean_msp=msp.mean(1).tolist(),torch=torch.__version__,numpy=np.__version__)
    print(info)
    (out/(tag+".json")).write_text(json.dumps(info,indent=2))
if __name__=="__main__":main("--mobile" in sys.argv)
