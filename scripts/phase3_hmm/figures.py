"""Static scientific figures for the executed review. Values always come from the audited run."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

from .data import FEATURES, KEY, OUT, need
from .geography import spine_file

INK="#142e38"
PINE="#00695e"
MINT="#c7e7dd"
FIRE="#b74824"
GOLD="#d58c32"
BLUE="#345f9b"
MUTED="#516873"
GRID="#dae3e3"
LIGHT="#f1f5f4"
WHITE="#ffffff"
SEQ=LinearSegmentedColormap.from_list("sea",[LIGHT,"#9ed3c4",PINE,"#003c3c"])
DIVERGE=LinearSegmentedColormap.from_list("spread",["#215478","#82b2c8","#f6f6f0","#f1b269","#a53821"])


def style():
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,"axes.titlesize":12,
        "axes.titleweight":"bold","axes.titlepad":11,"axes.labelsize":10,"axes.labelpad":6,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,
        "xtick.labelsize":9.4,"ytick.labelsize":9.4,"axes.edgecolor":GRID,
        "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
        "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
        "axes.axisbelow":True,"figure.facecolor":WHITE,"axes.facecolor":WHITE,
        "figure.dpi":110,"savefig.dpi":240,"savefig.facecolor":WHITE,"legend.frameon":False,
        "legend.fontsize":9.8,"grid.color":GRID,"grid.linewidth":.8,"pdf.fonttype":42,
        "svg.fonttype":"none"})


def title(fig,heading,note,x=.055):
    fig.text(x,.963,heading,size=15.5,weight="bold",va="top",ha="left")
    fig.text(x,.963-.34/fig.get_figheight(),note,size=10,va="top",ha="left",color=MUTED)


def finish(fig,name,save=None):
    """Return a notebook-renderable figure, with optional vector and high-res exports."""
    if save is not None:
        save.mkdir(exist_ok=True,parents=True)
        fig.savefig(save/(name+".png"),dpi=215,bbox_inches="tight",pad_inches=.14)
        fig.savefig(save/(name+".svg"),bbox_inches="tight",pad_inches=.14,
                    metadata={"Date":None},format="svg")
    if mpl.get_backend().lower()!="agg":
        plt.show()
    plt.close(fig)


def split_chart(cohort,save=None):
    style()
    fig=plt.figure(figsize=(11,4.7))
    title(fig,"A fire stays together throughout the analysis",
          "Counts are for complete fire sequences. The 2026 sample is provisional.")
    ax=fig.add_axes((.202,.529,.77,.282))
    x=np.arange(len(cohort))
    vals=cohort.steps.to_numpy()
    colors=[PINE]*4+[FIRE]*3
    ax.bar(x,vals,color=colors,width=.66)
    for i,n in enumerate(vals):
        ax.text(i,n+180,f"{n:,}",ha="center",size=10,weight="bold",color=colors[i])
    ax.set(xlim=(-.5,len(x)-.5),ylim=(0,7350),xticks=[],yticks=[])
    ax.axhline(0,color=GRID)
    ax.text(-.58,2250,"12-hour steps",ha="right",va="center",weight="bold")
    ax=fig.add_axes((.202,.068,.77,.37))
    roles=np.array([[0,0,1,2,2,2,2],[0,0,0,1,2,2,2],[0,0,0,0,3,3,3]])
    ax.imshow(roles,cmap=ListedColormap([PINE,"#315b96",LIGHT,FIRE]),aspect="auto",
              extent=(-.5,6.5,2.5,-.5),interpolation="nearest")
    ax.set(yticks=[0,1,2],yticklabels=["Validate 2022","Validate 2023","Final evaluation"],
           xticks=x,xticklabels=[f"{y}{'*' if y==2026 else ''}  ·  {n} fires" for y,n in zip(cohort.index,cohort.fires)])
    ax.tick_params(axis="x",top=False,labeltop=True,labelbottom=False,pad=7,labelsize=9.2)
    ax.tick_params(axis="y",pad=10)
    for i in range(3):
        for j in x:
            val=roles[i,j]
            ax.text(j,i,["Fit","Validate","Unused","Holdout"][val],ha="center",va="center",
                    color=MUTED if val==2 else WHITE,weight="medium",size=9.6)
    for edge in np.arange(.5,7):
        ax.axvline(edge,color=WHITE,lw=2)
    for edge in (.5,1.5):
        ax.axhline(edge,color=WHITE,lw=2)
    finish(fig,"01_split",save)


def selection_chart(tab,folds,save=None):
    style()
    fig=plt.figure(figsize=(11.8,6.65))
    title(fig,"Which state counts held up in later seasons?",
          "Mean of the two forward folds, in nats per 12 h. Higher is better. Gaps mark configurations that failed the checks.")
    lines=[Line2D([],[],color=c,ls=l,marker=v,lw=2,label=t) for c,l,v,t in
           [(MUTED,"--","s","Fit seasons"),(PINE,"-","o","Later season"),(FIRE,"None","D","Best in family")]]
    fig.legend(handles=lines,ncol=3,loc="upper left",bbox_to_anchor=(.045,.852))
    grid=fig.add_gridspec(2,3,left=.074,bottom=.138,top=.713,right=.976,wspace=.12,hspace=.12,
                          height_ratios=(4.0,1.1))
    for col,(cov,label) in enumerate(zip(["tied","diag","full"],["Shared covariance","Diagonal","Full"])):
        t=tab[tab.covariance.eq(cov)].sort_values("k").reset_index(drop=True)
        x=np.arange(len(t))
        ax=fig.add_subplot(grid[0,col])
        ax.grid(axis="y")
        ax.set(xlim=(-.5,len(x)-.5),ylim=(-11.3,-4.65),yticks=[-11,-10,-9,-8,-7,-6,-5],xticks=[])
        ax.set_title(label,loc="left")
        if col==0:
            ax.set_ylabel("Log likelihood per step")
        else:
            ax.tick_params(labelleft=False)
        ax.plot(x,t.train,ls="--",lw=1.6,color=MUTED,marker="s",ms=4)
        ax.plot(x,t.validation,color=PINE,marker="o",ms=4.7,lw=2)
        top=t.validation.idxmax()
        v=t.loc[top,"validation"]
        ax.plot(top,v,marker="D",color=FIRE,ms=7,markeredgecolor=WHITE)
        ax.annotate(f"K = {t.loc[top,'k']}\n{v:.3f}",(top,v),xytext=(1,-27 if col==2 else -14),textcoords="offset points",
                    ha="center",va="top",size=9.5,color=FIRE,weight="bold")
        ax=fig.add_subplot(grid[1,col])
        arr=folds[folds.covariance.eq(cov)].pivot(index="year",columns="k",values="n_eligible")[t.k].to_numpy()
        ax.imshow(arr,cmap=SEQ,vmin=0,vmax=6,aspect="auto",interpolation="nearest")
        ax.set(xticks=x,xticklabels=t.k,yticks=[0,1],yticklabels=["2022","2023"] if col==0 else ["",""])
        ax.tick_params(axis="x",labelsize=8.3,pad=6)
        for y in (0,1):
            for i,val in enumerate(arr[y]):
                ax.text(i,y,str(val),ha="center",va="center",color=WHITE if val>=4 else INK,size=8.4)
        ax.axhline(.5,color=WHITE,lw=1.3)
        for edge in x+.5:
            ax.axvline(edge,color=WHITE,lw=.7)
    fig.text(.525,.051,"State count K    •    Cells show eligible starts out of six for each validation year",
             size=10,ha="center",color=MUTED)
    finish(fig,"02_selection",save)



def external_chart(ll,contrast,primary,save=None):
    style()
    fig=plt.figure(figsize=(11.85,5.5))
    title(fig,"The pooled score hides differences across seasons and fires",
          "Left, the same locked model with two weighting rules. Right, its gain over each preselected reference on holdout fires.")
    grid=fig.add_gridspec(1,2,left=.148,right=.965,bottom=.245,top=.736,wspace=.56,width_ratios=[1,1])
    ax=fig.add_subplot(grid[0,0])
    names=["train","holdout","2024","2025","2026","2024-25","no_cell_overlap"]
    t=ll[ll.model.eq(primary)].set_index("group").loc[names]
    y=np.arange(len(t))
    ax.grid(axis="x")
    ax.set_title("Log likelihood per 12 h",loc="left")
    ax.set(xlim=(-8.45,-5.36),yticks=y,xticks=[-8,-7.5,-7,-6.5,-6,-5.5],
           yticklabels=["Training","Holdout","2024","2025","2026*","2024–25","No shared cells"])
    ax.axhspan(.57,1.43,facecolor=LIGHT,zorder=-2)
    ax.hlines(y,t.ll_fire_balanced,t.ll_per_step,color="#adc2cb",lw=1.85)
    ax.scatter(t.ll_per_step,y,color=PINE,s=48,label="Each step equal",zorder=3)
    ax.scatter(t.ll_fire_balanced,y,color=BLUE,marker="D",s=34,label="Each fire equal",zorder=3)
    ax.invert_yaxis()
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.46,-.10),columnspacing=.9,handletextpad=.2)
    ax=fig.add_subplot(grid[0,1])
    t=contrast[(contrast.metric=="LL per step") & (contrast.group=="holdout")].sort_values("estimate")
    labels={"diag_8":"8 diagonal","tied_9":"9 shared","full_6":"6 full","no_memory":"No memory",
           "diag_1":"1 diagonal","tied_1":"1 full"}
    y=np.arange(len(t))
    ax.set_title("Paired gain in nats per 12 h",loc="left")
    ax.set(yticks=y,yticklabels=[labels[k] for k in t.reference],xticks=np.arange(5),xlim=(-.14,4.48),
           ylim=(-.52,len(t)-.48))
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.axvline(0,color=MUTED,lw=1.1)
    for i,r in enumerate(t.itertuples()):
        ax.plot([r.low,r.high],[i,i],lw=2.3,color=PINE)
        ax.plot(r.estimate,i,"o",ms=6.2,color=PINE)
        ax.text(r.high+.09,i,f"+{r.estimate:.2f}",ha="left",va="center",size=9.2,color=PINE,weight="bold")
    ax.text(.5,-.17,"95% paired intervals   ·   2,000 resamples",transform=ax.transAxes,ha="center",color=MUTED,size=9.7)
    fig.text(.055,.038,"* 2026 contains just 95 provisional intervals. Resampling keeps each fire intact and conditions on the fitted models.",
             size=9.5,color=MUTED)
    finish(fig,"03_holdout",save)


def profiles_chart(p,omitted,prep,save=None):
    style()
    fig=plt.figure(figsize=(12,7.15))
    title(fig,"State profiles in physical units",
          "Training medians, grouped by the most likely full path. State numbers increase with the fitted mean of log growth.")
    grid=fig.add_gridspec(1,2,left=.081,right=.973,bottom=.195,top=.779,width_ratios=(2.35,1),wspace=.075)
    ax=fig.add_subplot(grid[0,0])
    u=p[FEATURES].to_numpy()
    z=(np.log1p(u)-prep[-1].mean_)/prep[-1].scale_
    norm=Normalize(-2,2,clip=True)
    ax.imshow(z,cmap=DIVERGE,norm=norm,aspect="auto",interpolation="nearest")
    y=np.arange(len(p))
    ax.set(yticks=y,yticklabels=p.index,xticks=range(len(FEATURES)),
           xticklabels=["Area\nha","Shift\ncells","Hotspots\ncount","VPD\nkPa","Gust\nkm/h","Prior rain\nmm","Slope\n°"])
    ax.tick_params(labeltop=True,labelbottom=False,pad=7)
    for i in y:
        for j,val in enumerate(u[i]):
            col=DIVERGE(norm(z[i,j]))
            ink=WHITE if np.dot(col[:3],[.299,.587,.114])<.53 else INK
            digits=[1,2,1,2,1,1,2][j]
            lab=f"{val:,.{digits}f}"
            if j==2 and val==int(val):
                lab=str(int(val))
            ax.text(j,i,lab,color=ink,ha="center",va="center",size=9.8)
    for line in np.arange(len(p)-1)+.5:
        ax.axhline(line,color=WHITE,lw=1.5)
    for line in np.arange(len(FEATURES)-1)+.5:
        ax.axvline(line,color=WHITE,lw=1.5)
    cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=DIVERGE,norm=norm),cax=fig.add_axes((.116,.112,.49,.017)),
                    orientation="horizontal",ticks=[-2,-1,0,1,2])
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["≤ −2","−1","Mean","+1","≥ +2"])
    fig.text(.36,.041,"Colour shows logged median in training standard deviations",ha="center",size=9.3,color=MUTED)
    ax=fig.add_subplot(grid[0,1])
    ax.set_title("Label overlap",pad=16)
    ax.set(yticks=y,yticklabels=[],ylim=(len(y)-.5,-.5),xticks=[0,.25,.5,.75,1],xlim=(-.03,1.03))
    for i in y[::2]:
        ax.axhspan(i-.5,i+.5,color=LIGHT,zorder=-2)
    ax.grid(axis="x")
    r=p.restart_jaccard
    s=omitted.loc[p.index,"jaccard_omitted"]
    ax.hlines(y,np.minimum(r,s),np.maximum(r,s),lw=1.7,color="#afc3c6",zorder=2)
    ax.scatter(r,y,color=FIRE,label="Other starts",s=38,zorder=3)
    ax.scatter(s,y,color=PINE,marker="D",label="Omitted fires",s=30,zorder=3)
    ax.legend(loc="upper center",bbox_to_anchor=(.50,-.09),ncol=2,handletextpad=.26,columnspacing=.55,fontsize=9.2)
    fig.text(.842,.043,"Jaccard overlap from 0 to 1",ha="center",size=9.3,color=MUTED)
    finish(fig,"04_profiles",save)


def transitions_chart(A,cross,save=None):
    style()
    fig=plt.figure(figsize=(12.1,6.52))
    title(fig,"States can recur, and a smaller model can divide them differently",
          "Both panels use the training fires. Read each row across. Values smaller than 4% are shaded without a label.")
    grid=fig.add_gridspec(1,2,left=.069,right=.976,bottom=.185,top=.775,width_ratios=[12,8],wspace=.20)
    for idx,(data,caption) in enumerate(((A,"Next state after 12 hours"),(cross.div(cross.sum(axis=1),axis=0),
                               "Where the 8-state fit places each step"))):
        ax=fig.add_subplot(grid[0,idx])
        ax.imshow(data.to_numpy(),cmap=SEQ,vmin=0,vmax=1,aspect="auto",interpolation="nearest")
        ax.set_title(caption,loc="left")
        ax.set(yticks=range(len(data)),yticklabels=data.index,xticks=range(len(data.columns)),xticklabels=data.columns)
        ax.tick_params(labelsize=9.1,pad=6)
        for i in np.arange(len(data))+.5:
            ax.axhline(i,lw=.8,color=WHITE)
        for i in np.arange(len(data.columns))+.5:
            ax.axvline(i,lw=.8,color=WHITE)
        for (i,j),v in np.ndenumerate(data.to_numpy()):
            if v>=.04:
                lab=">99" if .995<=v<1 else f"{v*100:.0f}"
                ax.text(j,i,lab,ha="center",va="center",color=WHITE if v>.56 else INK,size=9.1)
    cb=fig.colorbar(mpl.cm.ScalarMappable(cmap=SEQ,norm=Normalize(0,1)),orientation="horizontal",
                   cax=fig.add_axes((.075,.083,.29,.019)),ticks=[0,.25,.5,.75,1])
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig.text(.426,.078,"Left, fitted transition probabilities. Right, shared Viterbi assignments.",size=9.5,color=MUTED)
    finish(fig,"05_transition",save)



def event_chart(event,save=None):
    """The map is reconstructed directly from cell arrivals in the selected trajectory."""
    style()
    ids=sorted(event.state_viterbi.unique())
    palette=["#5c658d","#4c9288","#325d9b","#cfad59","#b986bc","#d66137","#922c2f"]
    need(len(ids)==len(palette) and event.fire_id.nunique()==1,"Unexpected case study")
    colors=dict(zip(ids,palette))
    year=int(event.season.iloc[0])
    g=pd.read_parquet(spine_file(year),filters=[("fire_id","==",event.fire_id.iloc[0])],
                      columns=KEY+["grid_width","grid_height","label_new_cells"])
    frame=event.merge(g,on=KEY,how="left",validate="1:1").sort_values("step")
    w,h=int(frame.grid_width.iloc[0]),int(frame.grid_height.iloc[0])
    raster=np.full(w*h,np.nan)
    for row in frame.itertuples():
        raster[np.asarray(row.label_new_cells,dtype=int)]=ids.index(row.state_viterbi)
    need(np.isfinite(raster).sum()==frame.n_new_cells.sum(),"Bad case map")
    field=raster.reshape(h,w)
    rr,cc=np.nonzero(np.isfinite(field))
    fig=plt.figure(figsize=(12.3,6.95))
    title(fig,"The same fast-growth state returns twice in June",
          "NBAC-2023-677   /   31 half-days from 28 May to 12 June   /   Alberta local time   /   Training example")
    grid=fig.add_gridspec(4,2,left=.046,right=.98,bottom=.163,top=.786,width_ratios=[.97,1.51],
                          height_ratios=[1.35,1.1,1,1.35],wspace=.26,hspace=.19)
    ax=fig.add_subplot(grid[:3,0])
    ax.set_title("State when each cell was assigned",loc="left",fontsize=11.8)
    ax.set_facecolor(LIGHT)
    ax.imshow(field,cmap=ListedColormap(palette),vmin=-.5,vmax=len(ids)-.5,
              interpolation="nearest",origin="upper")
    xmin,xmax=int(cc.min())-13,int(cc.max())+13
    ymin,ymax=int(rr.min())-13,int(rr.max())+25
    ax.set(xlim=(xmin,xmax),ylim=(ymax,ymin),xticks=[],yticks=[])
    start=xmin+11
    ax.plot([start,start+5000/90],[ymax-11]*2,color=INK,lw=2.3,solid_capstyle="butt")
    ax.text(start,ymax-17,"5 km",ha="left",va="bottom",size=9)
    ax.annotate("",xy=(xmax-26,ymin+12),xytext=(xmax-26,ymin+34),
                arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.5))
    ax.text(xmax-26,ymin+37,"Grid N",ha="center",va="top",size=8.7)
    leg=fig.add_subplot(grid[3,0])
    leg.axis("off")
    for i,s in enumerate(ids):
        x=.03+(i%4)*.251
        y=.80-(i//4)*.30
        leg.scatter(x,y,s=79,marker="s",color=colors[s],transform=leg.transAxes,clip_on=False)
        leg.text(x+.044,y,s,size=10.1,va="center",transform=leg.transAxes)
    leg.text(0,.08,"A step with zero assigned area leaves no cells.",color=MUTED,size=9.0,transform=leg.transAxes)
    bars=[colors[s] for s in frame.state_viterbi]
    x=frame.step.to_numpy()
    xticks=np.array([0,6,12,18,24,30])
    days=frame.step_start_utc.dt.tz_convert("America/Edmonton").dt.strftime("%b %d").str.replace(" 0"," ")
    for i in range(4):
        a=fig.add_subplot(grid[i,1])
        a.set(xlim=(-.7,len(frame)-.3),xticks=xticks)
        a.grid(axis="y",lw=.65)
        a.tick_params(labelbottom=i==3,labelsize=9.1,pad=5)
        if i==0:
            a.set_title("Half-day observations and inferred state",loc="left",fontsize=11.8)
            a.bar(x,frame.delta_area_ha,width=.89,color=bars)
            a.set(ylabel="New area\n(ha)",ylim=(0,3860),yticks=[0,1500,3000],yticklabels=["0","1,500","3,000"])
            for t in (2,20,26):
                value=frame.delta_area_ha.iloc[t]
                a.text(t,value+120,f"{value:,.0f}",ha="center",va="bottom",weight="bold",color=bars[t],size=9.0)
        elif i==1:
            count=frame.hotspot_count
            a.plot(x,np.log1p(count),marker="o",lw=1.25,ms=3.7,color=BLUE)
            a.set(yticks=np.log1p([0,10,1000]),yticklabels=["0","10","1,000"],ylabel="Hotspots\n(log1p)",
                  ylim=(-.5,max(8,np.log1p(count.max())+.35)))
            a.axvspan(13.5,23.5,facecolor=LIGHT,zorder=-1)
            a.text(18.5,5.7,"S07",ha="center",size=9.1,weight="bold",color=PINE)
        elif i==2:
            a.plot(x,frame.vpd_max,color=PINE,lw=1.6,marker="o",ms=3.3)
            a.set(ylabel="VPD\n(kPa)",ylim=(0,max(3.35,frame.vpd_max.max()+.2)),yticks=[0,1.5,3])
        else:
            for j,s in enumerate(ids):
                a.scatter(x,np.full(len(x),j),s=95*frame["smoothed_"+s],color=colors[s],alpha=.90,linewidths=0)
            a.grid(visible=False)
            a.set(yticks=np.arange(len(ids)),yticklabels=ids,xticklabels=days.iloc[xticks].to_list(),
                  ylim=(-.7,len(ids)-.3))
            a.tick_params(axis="y",labelsize=8.2)
    fig.text(.046,.055,"Dot size shows smoothed probability for plotted states. Map colours follow the Viterbi path. Assigned area comes from interpolation.",
             color=MUTED,size=9.35)
    finish(fig,"06_fire_example",save)


def diagnostic_chart(pairs,tab,calibration,save=None):
    style()
    fig=plt.figure(figsize=(11.55,5.6))
    title(fig,"Ranking extreme growth and estimating its probability are different tests",
          "Holdout pairs only. The event is more than 875.61 ha assigned in the next half-day, within the same fire.")
    grid=fig.add_gridspec(1,2,left=.083,right=.967,bottom=.22,top=.725,wspace=.30)
    ax=fig.add_subplot(grid[0,0])
    bx=fig.add_subplot(grid[0,1])
    ax.set_title("Precision and recall",loc="left")
    bx.set_title("Observed frequency by probability bin",loc="left")
    for a,x,y in [(ax,"Recall","Precision"),(bx,"Mean predicted probability","Observed frequency")]:
        a.set(xlim=(-.015,1.015),ylim=(-.02,1.04),xlabel=x,ylabel=y)
        a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.grid()
    ax.axhline(pairs.extreme_next.mean(),color=MUTED,ls="--",lw=1)
    ax.text(.03,pairs.extreme_next.mean()+.04,"Holdout event rate",color=MUTED,fontsize=9.1)
    bx.plot([0,1],[0,1],color=MUTED,lw=1,ls="--")
    for model,label,color,marker in [("hmm","HMM",PINE,"o"),("logistic","Logistic",FIRE,"D")]:
        prec,rec,_=precision_recall_curve(pairs.extreme_next,pairs[model])
        ax.step(rec,prec,color=color,where="post",lw=1.5)
        r=tab[tab.model.eq(model)].iloc[0]
        ax.plot(r.recall,r.precision,marker=marker,ms=8,color=color,markeredgecolor=WHITE)
        obs=calibration[calibration.model.eq(model)&calibration.partition.eq("holdout")]
        bx.plot(obs.mean_probability,obs.event_rate,color=color,lw=1.25)
        bx.scatter(obs.mean_probability,obs.event_rate,s=14+1.2*np.sqrt(obs.pairs),
                   marker=marker,color=color,edgecolor=WHITE,linewidth=.6,zorder=3)
    lines=[Line2D([],[],lw=1.7,marker=m,color=c,label=l) for m,c,l in
           [("o",PINE,"HMM"),("D",FIRE,"Logistic")]]
    fig.legend(handles=lines,loc="lower left",bbox_to_anchor=(.059,.022),ncol=2,handletextpad=.55)
    fig.text(.373,.061,"Left markers use frozen cutoffs. Right markers grow with bin size.",size=9.45,color=MUTED)
    finish(fig,"07_diagnostic",save)


def footprint_chart(table,save=None):
    style()
    fig=plt.figure(figsize=(11.8,4.38))
    title(fig,"The fastest-growth state spans few half-days but most mapped area",
          "S12 is the state with the highest fitted mean log growth. These shares use the historical Viterbi path.")
    grid=fig.add_gridspec(1,2,left=.113,right=.96,top=.66,bottom=.275,wspace=.36)
    view=table[table.state.eq("S12")].set_index("partition")
    for i,(part,label) in enumerate([("train","Training  ·  2020–23"),("holdout","Holdout  ·  2024–26")]):
        ax=fig.add_subplot(grid[0,i])
        ax.set_title(label,loc="left",fontsize=11.8)
        row=view.loc[part]
        values=[row.path_steps_fraction,row.path_area_ha_fraction]
        y=np.array([1,0])
        ax.set(yticks=y,yticklabels=["Half-days","Area"],ylim=(-.45,1.45),
               xticks=[0,.25,.50,.75,1],xlim=(0,1))
        ax.tick_params(axis="y",pad=8)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.barh(y,1,color="#dbe6e6",height=.57)
        ax.barh(y,values,color=FIRE,height=.57)
        for cy,v in zip(y,values):
            inside=v>.24
            ax.text(v-.022 if inside else v+.023,cy,f"{v:.1%}",weight="bold",ha="right" if inside else "left",
                    va="center",color=WHITE if inside else FIRE,size=11)
    fig.legend(handles=[mpl.patches.Patch(color=FIRE,label="S12"),mpl.patches.Patch(color="#dbe6e6",label="All other states")],
               ncol=2,loc="lower left",bbox_to_anchor=(.043,.078),fontsize=9.8)
    fig.text(.355,.132,"Area sums all 90 m cell arrivals, including repeat locations across fires.",size=9.3,color=MUTED)
    fig.text(.055,.039,"Growth is an input to the state definition. These shares describe mapped exposure and cannot establish ecological impact.",
             size=9.35,color=MUTED)
    finish(fig,"08_footprint",save)

