"""Chronological validation and the predeclared decision rule. No test inputs."""
import numpy as np
import pandas as pd

from .data import need
from .search import COV, FOLDS, K_GRID, MIN_STARTS, SEEDS

PAIR = ["covariance", "k"]
CELL = ["year"] + PAIR


def fold_summary(runs):
    """Return one row per candidate per fold. Rejected runs remain in the log."""
    result = []
    for keys, group in runs.groupby(CELL, sort=True):
        viable = group[group.eligible]
        selected = group[group.picked]
        need(len(selected) == int(len(viable) > 0), "Restart selection inconsistent")
        need(len(group) == len(SEEDS) and group.seed.nunique() == len(SEEDS), "Missing seeds")
        row = dict(zip(CELL, keys))
        row.update(parameters=int(group.parameters.iloc[0]), train_steps=group.train_steps.iloc[0],
                   validation_steps=group.val_steps.iloc[0], n_converged=group.converged.sum(),
                   n_supported=group.supported.sum(), n_eligible=len(viable),
                   n_capped=group.reached_cap.eq(True).sum(), errors=group.error.fillna("").ne("").sum(),
                   all_train_median=group.train_step.median(), all_validation_median=group.val_step.median(),
                   cv_seed_sd=viable.val_step.std() if len(viable) > 1 else np.nan,
                   ari=group.median_pairwise_ari.iloc[0])
        row["pass_fold"] = bool(row["n_converged"] >= MIN_STARTS and len(selected) == 1)
        if len(selected):
            r=selected.iloc[0]
            need(r.eligible and r.train_ll == viable.train_ll.max(), "Wrong training restart")
            for col in ["seed","train_ll","val_ll","train_step","val_step","bic","aic",
                        "min_mass","min_fires","iterations","min_variance","floor_fraction"]:
                row[col] = r[col]
        result.append(row)
    return pd.DataFrame(result)


def score_table(folds):
    out = []
    for (cov,k), g in folds.groupby(PAIR, sort=True):
        need(set(g.year) == set(FOLDS), "Incomplete years")
        a = dict(covariance=cov, k=k, parameters=int(g.parameters.iloc[0]),
                 converged=int(g.n_converged.sum()), valid_starts=int(g.n_eligible.sum()),
                 min_n_eligible=int(g.n_eligible.min()), passes=bool(g.pass_fold.all()),
                 median_ari=g.ari.dropna().median() if g.ari.notna().any() else np.nan,
                 all_train_median=g.all_train_median.mean(), all_validation_median=g.all_validation_median.mean())
        for r in g.itertuples():
            a[f"train_to_{r.year-1}"]=r.train_step
            a[f"validation_{r.year}"]=r.val_step
        for src,dest in [('train_step','train'), ('val_step','validation')]:
            a[dest]=g[src].mean() if a['passes'] else np.nan
        a['gap']=a['train'] - a['validation']
        out.append(a)
    table=pd.DataFrame(out)
    need(len(table)==len(K_GRID)*len(COV),"Missing candidates")
    return table.sort_values(['covariance','k']).reset_index(drop=True)


def fire_contrast(first, second):
    """Delete-one-fire SE for an equal-year mean of paired per-step LL differences."""
    a=first.merge(second,on=["year","fire_id","steps"],how="inner",validate="1:1",suffixes=("_a","_b"))
    need(len(a)==len(first)==len(second) and set(a.year)==set(FOLDS),"Unpaired predictions")
    var, delta = 0., 0.
    for _,g in a.groupby("year"):
        n = g.steps.to_numpy()
        d = (g.ll_a - g.ll_b).to_numpy()
        delta += d.sum()/n.sum()
        omitted = (d.sum()-d)/(n.sum()-n)
        var += (len(g)-1)/len(g) * ((omitted - omitted.mean())**2).sum()
    return delta/len(FOLDS), np.sqrt(var)/len(FOLDS)


def rank_candidates(summary, fire_ll):
    """Do not interpret the uncertainty rule as a statistical equivalence test."""
    ranked = summary.copy()
    eligible = ranked[ranked.passes].sort_values(["validation","parameters"],ascending=[False,True])
    need(len(eligible)>0,"No reliable configurations")
    leader = eligible.iloc[0]
    def scores(r):
        return fire_ll[(fire_ll.k == r.k) & (fire_ll.covariance == r.covariance)]
    ranked["shortlist"]=False
    for j,r in eligible.iterrows():
        loss,se=fire_contrast(scores(leader), scores(r))
        need(abs(loss-(leader.validation-r.validation)) < 1e-6, "Validation aggregation mismatch")
        ranked.loc[j,["ll_below_leader","paired_se"]]=[loss,se]
        ranked.loc[j,"shortlist"]=bool(loss<=se+1e-10)
    ranked["leader"] = ranked.index == leader.name
    return ranked.sort_values(["shortlist","parameters","validation","k"],ascending=[False,True,False,True])


def summarize(runs, fire_ll):
    folds=fold_summary(runs)
    return folds, rank_candidates(score_table(folds),fire_ll)

