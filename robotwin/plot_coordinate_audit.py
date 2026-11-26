"""Render the measured sampling centers and boundary-patch interpolation weights."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",type=Path,required=True)
    args=parser.parse_args()
    root=args.audit.resolve()
    os.environ.setdefault("MPLCONFIGDIR",str(root.parents[3]/"tmp/matplotlib-robotwin"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    value=json.loads((root/"teacher-audit.json").read_text())
    sample=json.loads((root/"probe-samples.json").read_text())[0]
    stem=Path(sample["teacher"]).stem+"_cam_head"
    student=Image.open(root/"images"/(stem+"_student.png"))
    square=Image.open(root/"images"/(stem+"_square.png"))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    ax=axes[0,0]
    ax.imshow(student,extent=(0,224,224,0))
    for x in range(0,225,14):
        ax.axvline(x,color="white",alpha=.3,linewidth=.6)
        ax.axhline(x,color="white",alpha=.3,linewidth=.6)
    ax.add_patch(Rectangle((0,28),224,168,fill=False,edgecolor="#22c55e",linewidth=2))
    ax.set(title="Actual student image: 16 x 16 patches",xlabel="Student pixels (224 px)",ylabel="Student pixels")
    ax.text(112,14,"28 px black padding",ha="center",va="center",color="white",fontsize=9)
    ax.text(112,210,"28 px black padding",ha="center",va="center",color="white",fontsize=9)
    ax=axes[0,1]
    ax.imshow(square,extent=(0,320,320,0))
    xx,yy=np.meshgrid((np.arange(16)+.5)*20,(np.arange(16)+.5)*20)
    current=np.asarray(value["offset_fields"]["True"]["coordinates"])
    rows=(2,5,8,11,13);columns=(0,5,10,15)
    for row in rows:
        for column in columns:
            ax.plot([xx[row,column],current[0,row,column]],[yy[row,column],current[1,row,column]],color="#f97316",linewidth=1)
    selection=np.ix_(rows,columns)
    ax.scatter(xx[selection],yy[selection],s=30,marker="+",color="#06b6d4",label="Student patch center")
    ax.scatter(current[0][selection],current[1][selection],s=17,facecolors="none",edgecolors="#f97316",label="Current teacher sample")
    ax.axhline(40,color="white",linestyle="--",linewidth=.8)
    ax.axhline(280,color="white",linestyle="--",linewidth=.8)
    ax.set(title="Current feature sampling expands toward edges",xlabel="Source-square pixels (320 px)",ylabel="Source-square pixels")
    ax.legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
    ax=axes[1,0]
    for key,label,color in (("True","Current: align_corners=True","#e58423"),("False","Candidate: align_corners=False","#119a8b")):
        offset=np.asarray(value["offset_fields"][key]["x"])[8]
        ax.plot(range(16),offset,"o-",color=color,label=label,markersize=4)
    ax.axhline(0,color="#94a3b8",linewidth=.8)
    ax.set(title="Horizontal sampling-center error",xlabel="Student patch column",ylabel="Source pixel offset",xticks=(0,3,7,11,15))
    ax.grid(alpha=.15)
    ax.legend(fontsize=9)
    ax=axes[1,1]
    rows=(4,5,6)
    for i,(key,label,color) in enumerate((("True","Current","#e58423"),("False","Candidate","#119a8b"))):
        weights=value["metrics"][key]["top_valid_row_teacher_weights"]
        x=np.arange(3)+(i-.5)*.34
        bars=ax.bar(x,[weights.get(str(r),0) for r in rows],width=.34,color=color,label=label)
        if i==0: bars[0].set_hatch("///")
    ax.set(title="Teacher support for first valid student row",xticks=range(3),xticklabels=("Row 4\ncrosses padding","Row 5\ninside RGB","Row 6\ninside RGB"),ylabel="Interpolation weight",ylim=(0,.95))
    ax.legend()
    ax.grid(axis="y",alpha=.15)
    ax.set_axisbelow(True)
    fig.suptitle("Teacher/student coordinate audit",fontsize=17,fontweight="bold")
    fig.text(.5,.012,"Same RGB, camera order and square geometry. Current 37-to-16 interpolation has a 5.676 px maximum horizontal offset.\nBoundary support describes local patch footprints; global attention can mix context in every feature. No policy training was performed.",ha="center",fontsize=9,color="#475569")
    fig.tight_layout(rect=(0,.065,1,.95),h_pad=3.2,w_pad=2)
    for suffix in ("png","svg"):
        fig.savefig(root/f"coordinate-audit.{suffix}",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
