"""Log-density evaluation and a separate secondary diagnostic with event-cluster resampling."""
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_score, recall_score, f1_score)

from .data import DEV, TEST, need
from .forecast import PREDICTORS


def subsets(frame):
    """Print every year, finalized-only years, and the independent geographic sensitivity."""
    yield "train", frame[frame.partition.eq("train")]
    yield "holdout", frame[frame.partition.eq("holdout")]
    for yr in DEV+TEST:
        yield str(yr), frame[frame.season.eq(yr)]
    hold=frame[frame.partition.eq("holdout")]
    yield "2024-25",hold[hold.season.le(2025)]
    yield "no_cell_overlap",hold[hold.spatially_disjoint.eq(True)]
    for method,group in hold.groupby("method",sort=True):
        yield "holdout / "+method,group


def boot_ratio(numerator,denominator,seed=2026,reps=2000):
    """Resample whole paired fires. Use a ratio of totals to retain step weighting."""
    num=np.asarray(numerator,dtype=float)
    den=np.asarray(denominator,dtype=float)
    need(len(num)==len(den) and len(num)>0 and (den>0).all(),"Invalid clusters")
    idx=np.random.default_rng(seed).integers(0,len(num),size=(reps,len(num)))
    res=num[idx].sum(axis=1)/den[idx].sum(axis=1)
    return dict(estimate=num.sum()/den.sum(),low=np.quantile(res,.025),high=np.quantile(res,.975),
                fires=len(num),steps=int(den.sum()))


def likelihood_summary(scores, names, primary):
    summary,contrast=[],[]
    for label,g in subsets(scores):
        if g.empty:
            continue
        for name in names:
            per_event=g[name]/g.steps
            summary.append(dict(group=label,model=name,fires=len(g),steps=g.steps.sum(),
                                log_likelihood=g[name].sum(),ll_per_step=g[name].sum()/g.steps.sum(),
                                ll_fire_balanced=per_event.mean(),median_fire=per_event.median()))
            if name!=primary and label in ("holdout","2024-25","no_cell_overlap"):
                diff=g[primary]-g[name]
                contrast.append(dict(group=label,metric="LL per step",reference=name,
                                     primary_wins=(diff>0).mean(),**boot_ratio(diff,g.steps)))
    return pd.DataFrame(summary), pd.DataFrame(contrast)


def diagnostic_summary(pairs,cuts):
    rows,contrast=[],[]
    for label,g in subsets(pairs):
        if g.empty:
            continue
        y=g.extreme_next.to_numpy(dtype=int)
        for name in PREDICTORS:
            p=g[name].to_numpy()
            yes=p>=cuts[name]
            rows.append(dict(group=label,model=name,fires=g.fire_id.nunique(),pairs=len(g),
                        events=y.sum(),rate=y.mean(),mean_probability=p.mean(),cut=cuts[name],
                        positives=yes.sum(),roc_auc=roc_auc_score(y,p) if np.unique(y).size>1 else np.nan,
                        average_precision=average_precision_score(y,p) if y.sum() else np.nan,
                        brier=brier_score_loss(y,p),precision=precision_score(y,yes,zero_division=0),
                        recall=recall_score(y,yes,zero_division=0),f1=f1_score(y,yes,zero_division=0)))
            if name!="hmm" and label in ("holdout","2024-25","no_cell_overlap"):
                delta=(g.hmm-y)**2-(g[name]-y)**2
                a=delta.groupby(g.fire_id).agg(["sum","size"])
                contrast.append(dict(group=label,metric="Brier",reference=name,
                                    primary_wins=(a["sum"]<0).mean(),**boot_ratio(a["sum"],a["size"])))
    return pd.DataFrame(rows),pd.DataFrame(contrast)


def occupancy(states):
    names=[col.removeprefix("smoothed_") for col in states if col.startswith("smoothed_")]
    rows=[]
    for label,g in subsets(states):
        if g.empty:
            continue
        for name in names:
            hits=g[g.state_viterbi==name]
            rows.append(dict(group=label,state=name,steps=len(hits),fraction=len(hits)/len(g),
                             fires=hits.fire_id.nunique(),posterior_mass=g["smoothed_"+name].sum(),
                             posterior_fraction=g["smoothed_"+name].mean(),
                             filtered_fraction=g["filtered_"+name].mean(),
                             avg_max_smoothed=hits.p_max_smoothed.mean(),
                             avg_max_filtered=hits.p_max_filtered.mean()))
    return pd.DataFrame(rows)


def reliability(pairs):
    results=[]
    for name in ("hmm","logistic"):
        for label,g in pairs.groupby("partition",sort=True):
            bins=pd.cut(g[name],bins=np.linspace(0,1,11),include_lowest=True,labels=False)
            tab=g.groupby(bins,observed=True).agg(pairs=("step","size"),fires=("fire_id","nunique"),
                   mean_probability=(name,"mean"),event_rate=("extreme_next","mean")).rename_axis("bin")
            results.append(tab.reset_index().assign(model=name,partition=label))
    return pd.concat(results,ignore_index=True)

