import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, ConnectionPatch
from PIL import Image
RAW="/Users/vaideeshk/sem7/ldct-bench/docs/report/figures/raw/"
OUT="/private/tmp/claude-501/s/171676297761/scratchpad/deck/"
OR="#eb6834"
cols=[("1_full_dose","Normal dose (target)"),("2_quarter_dose","Quarter dose (input)"),("5_ct_mamba","CT-Mamba (base paper)"),
      ("4_refiner_2d","2D refiner (failed)"),("3_final_model","Ours (final)")]
roi={"0430":(250,160,70),"0460":(250,180,70),"0490":(250,170,70)}
for k,(cy,cx,r) in roi.items():
    fig,axs=plt.subplots(2,5,figsize=(20,8.6),gridspec_kw={"height_ratios":[1,1]})
    for j,(f,t) in enumerate(cols):
        im=np.asarray(Image.open(f"{RAW}L506_{k}_{f}.png").convert("L"))
        a=axs[0,j]; a.imshow(im,cmap="gray"); a.add_patch(Circle((cx,cy),r,fill=False,ec=OR,lw=2.5)); a.axis("off")
        a.set_title(t,fontsize=15,weight="bold",color=OR if "Ours" in t else "black")
        b=axs[1,j]; b.imshow(im[cy-r:cy+r,cx-r:cx+r],cmap="gray"); b.axis("off")
        b.add_patch(Circle((r,r),r-1,fill=False,ec=OR,lw=2.5))
        fig.add_artist(ConnectionPatch((cx,cy+r),(r,0),"data","data",axesA=a,axesB=b,color=OR,lw=1.5,arrowstyle="-|>"))
    fig.suptitle(f"Mayo patient L506 (test patient), slice {k}: circled region enlarged below. Window -160..240 HU",fontsize=14)
    fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig(f"{OUT}zoom_L506_{k}.png",dpi=110); plt.close(fig)
# dataset: Mayo pair
fig,axs=plt.subplots(1,2,figsize=(11,5.6))
for a,(f,t) in zip(axs,[("1_full_dose","Normal dose (full radiation)"),("2_quarter_dose","Quarter dose (25 % radiation)")]):
    a.imshow(np.asarray(Image.open(f"{RAW}L506_0460_{f}.png").convert("L")),cmap="gray"); a.set_title(t,fontsize=14,weight="bold"); a.axis("off")
fig.suptitle("Mayo 2016 dataset: the SAME scan at normal and quarter dose (paired data)",fontsize=13)
fig.tight_layout(); fig.savefig(OUT+"mayo_pair.png",dpi=110)
print("ok")
