import glob, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, ConnectionPatch
G="/private/tmp/claude-501/s/171676297761/scratchpad/deck/gallery/"; OUT="/private/tmp/claude-501/s/171676297761/scratchpad/deck/"
OR="#eb6834"; YE="#ffd400"; CY="#00e5ff"
INP=[("full","Normal dose"),("quarter","Quarter dose"),("ct_mamba","CT-Mamba"),("ctformer","CTformer"),("corediff","CoreDiff"),("ct_mamba_control","Ours (final)")]
def W(x): return np.clip(x.astype(np.float32),-160,240)
def dice(a,b): 
    s=a.sum()+b.sum(); return 2*(a&b).sum()/s if s else 1.0
files=sorted(glob.glob(G+"*.npz"))
summary=[]
for f in files:
    n=os.path.basename(f)[:-4]; d=np.load(f); gt=d["gt"]
    ys,xs=np.nonzero(gt); cy,cx=int(ys.mean()),int(xs.mean())
    r=int(max(40,min(90,1.6*max(np.ptp(ys),np.ptp(xs))/2+25)))
    cy=min(max(cy,r),512-r); cx=min(max(cx,r),512-r)
    sl=(slice(cy-r,cy+r),slice(cx-r,cx+r))
    # A: denoised images (zoom) row + nnU-Net outline row
    fig,axs=plt.subplots(3,6,figsize=(22,11.5))
    for j,(k,t) in enumerate(INP):
        a=axs[0,j]; a.imshow(W(d[k]),cmap="gray"); a.add_patch(Circle((cx,cy),r,fill=False,ec=OR,lw=2.2)); a.axis("off")
        a.set_title(t,fontsize=16,weight="bold",color=OR if k=="ct_mamba_control" else "black")
        b=axs[1,j]; b.imshow(W(d[k])[sl],cmap="gray"); b.axis("off")
        fig.add_artist(ConnectionPatch((cx,cy+r),(r,0),"data","data",axesA=a,axesB=b,color=OR,lw=1.3,arrowstyle="-|>"))
        c=axs[2,j]; c.imshow(W(d[k])[sl],cmap="gray"); c.axis("off")
        c.contour(gt[sl],[0.5],colors=YE,linewidths=2)
        sg=d["seg_"+k]
        if sg[sl].any(): c.contour(sg[sl],[0.5],colors=CY,linewidths=2)
        dc=dice(sg,gt); c.set_title(f"slice Dice {dc:.2f}",fontsize=14,color=OR if k=="ct_mamba_control" else "black")
        summary.append((n,k,dc))
    axs[1,0].text(-0.06,0.5,"enlarged",transform=axs[1,0].transAxes,rotation=90,va="center",ha="right",fontsize=14)
    axs[2,0].text(-0.06,0.5,"tumour outlines",transform=axs[2,0].transAxes,rotation=90,va="center",ha="right",fontsize=14)
    fig.suptitle(f"LiTS locked test patient {n.rsplit('_',1)[0]}, slice {n.rsplit('_',1)[1]}.  Yellow = doctor's tumour outline,  cyan = frozen nnU-Net's outline on that image",fontsize=15)
    fig.tight_layout(rect=(0.01,0,1,0.95)); fig.savefig(OUT+f"gal_{n}.png",dpi=90); plt.close(fig)
import collections
agg=collections.defaultdict(list)
for n,k,dc in summary: agg[k].append(dc)
for k,_ in INP: print(k, np.round(agg[k],2), round(float(np.mean(agg[k])),3))
# LiTS simulation figure
d=np.load(G+"lits_022_0034.npz"); full=d["full"].astype(np.float32); q=d["quarter"].astype(np.float32)
fig,axs=plt.subplots(1,3,figsize=(17,6.8))
axs[0].imshow(W(full),cmap="gray"); axs[0].set_title("LiTS original (normal dose)\n+ doctor's tumour mask",fontsize=14,weight="bold")
axs[0].contour(d["gt"],[0.5],colors=YE,linewidths=1.5)
axs[1].imshow(W(q),cmap="gray"); axs[1].set_title("Our simulated quarter dose\n(radon -> Poisson + electronic noise -> FBP)",fontsize=14,weight="bold")
axs[2].imshow(np.clip(q-full,-120,120),cmap="gray"); axs[2].set_title("Added noise (simulated - original)\ncalibrated to ~48 HU in the liver",fontsize=14,weight="bold")
for a in axs: a.axis("off")
fig.tight_layout(rect=(0,0,1,0.97)); fig.savefig(OUT+"lits_sim.png",dpi=90); plt.close(fig)
# compact overview: 4 slices x 4 inputs
pick=["lits_026_0068","lits_028_0041","lits_011_0149","lits_022_0034"]
cols=[("full","Normal dose"),("quarter","Quarter dose"),("ct_mamba","CT-Mamba"),("ct_mamba_control","Ours")]
fig,axs=plt.subplots(4,4,figsize=(14,14.5))
for i,n in enumerate(pick):
    d=np.load(G+n+".npz"); gt=d["gt"]; ys,xs=np.nonzero(gt); cy,cx=int(ys.mean()),int(xs.mean()); r=60 if gt.sum()<3000 else 90
    cy=min(max(cy,r),512-r); cx=min(max(cx,r),512-r); sl=(slice(cy-r,cy+r),slice(cx-r,cx+r))
    for j,(k,t) in enumerate(cols):
        a=axs[i,j]; a.imshow(W(d[k])[sl],cmap="gray"); a.contour(gt[sl],[0.5],colors=YE,linewidths=1.8)
        if d["seg_"+k][sl].any(): a.contour(d["seg_"+k][sl],[0.5],colors=CY,linewidths=1.8)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{t}: Dice {dice(d['seg_'+k],gt):.2f}" ,fontsize=13,weight="bold" if k=="ct_mamba_control" else None,color=OR if k=="ct_mamba_control" else "black")
    axs[i,0].set_ylabel(n.replace("_"," ",1).replace("_"," slice "),fontsize=12)
fig.suptitle("4 test tumours (yellow = doctor, cyan = nnU-Net on that image; slice Dice)",fontsize=15)
fig.tight_layout(rect=(0,0,1,0.97)); fig.savefig(OUT+"gal_overview.png",dpi=90); plt.close(fig)
