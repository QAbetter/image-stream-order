"""Generate the two-panel comparison from per-order audit estimates."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent
data=pd.read_csv(out/"uncertainty.csv")
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10})
fig,axs=plt.subplots(2,2,figsize=(10.8,6.3))
fig.subplots_adjust(left=.095,right=.97,wspace=.24,top=.773,bottom=.16,hspace=.34)
ink="#132e42"
fig.text(.052,.925,"灰度图像上的排名反转，在 ResNet-20 上没有重现",fontsize=17,color=ink,weight="bold")
fig.text(.052,.871,"固定区块成员和全流混排参照  /  每块 50 张图像  /  均值与 95% 逐点顺序模拟区间",color="#516879")
styles=[("balanced","#006c72","o","每轮平衡"),("free","#bd520d","s","自由重排")]
fig.legend([Line2D([0],[0],marker=m,color=c) for _,c,m,_ in styles],[v[3] for v in styles],loc="upper right",bbox_to_anchor=(.98,.903),frameon=False,ncol=2)
for j,(domain,title) in enumerate([("gray","MNIST 与 Fashion-MNIST"),("rgb","CIFAR-10 与 CIFAR-10.1  ·  ResNet-20")]):
    axs[0,j].set_title(title,color=ink,fontsize=12,weight="bold",loc="left",pad=10)
    for i,metric in enumerate(["Scan-Lag4","Scan-delta"]):
        ax=axs[i,j]
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors="#506779",pad=5)
        ax.axhline(0,lw=1,color="#7f96a1")
        ax.grid(axis="y",color="#e0e8eb",lw=.7)
        ax.set_axisbelow(True)
        for kind,color,symbol,_ in styles:
            df=data[(data.comparison==metric)&(data.source==domain)&(data.layout==kind)]
            ticks=df.metric.astype(int)
            ax.errorbar(ticks+(-.09 if kind=="balanced" else .09),100*df.estimate,yerr=100*(df.hi-df.estimate),color=color,marker=symbol,capsize=3,lw=1.6,ms=5)
        ax.set_xticks(ticks)
        if i:ax.set_xlabel("每段区块数",color=ink)
        if not j:ax.set_ylabel(["局部偏差之差（百分点）\nScan 减 Lag-4","每百张错误接纳之差\nScan 分段减混排"][i],color=ink)
fig.text(.052,.043,"上排低于零表示 Scan 的局部偏差较小。下排高于零表示分段时接纳了更多错误预测。自由重排允许同条件相邻。",fontsize=9,color="#516879")
fig.savefig(out/"schedule.png",dpi=150)


