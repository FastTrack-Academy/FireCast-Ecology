"""Lock the secondary next-interval diagnostic using historical development sequences."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from .data import (DEV, OUT, KEY, batch, digest, fit_preprocessor, need, read_years, separate)
from .freeze import threshold, verify
from .inference import filter_forward, next_risk
from .model import fit_model
from .search import FOLDS, OPTIONS

PREDICTORS = ("hmm","logistic","persistence","prevalence")


def outcomes(frame, cut):
    # shift is used only here, on the outcome side. No terminal row gets a target.
    nxt = frame.groupby("fire_id",sort=False).delta_area_ha.shift(-1)
    mask = nxt.notna().to_numpy()
    need(mask.sum()==len(frame)-frame.fire_id.nunique(),"Missing within-fire outcomes")
    return mask, nxt.to_numpy()[mask]>cut


def train_references(frame, seq, cut):
    need(set(frame.season)<=set(DEV),"Holdout cannot train a reference")
    valid, y = outcomes(frame,cut)
    logit = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-8)
    logit.fit(seq.X[valid],y)
    need(logit.n_iter_[0]<logit.max_iter, "Reference did not converge")
    return dict(coefficients=logit.coef_[0].tolist(), intercept=float(logit.intercept_[0]),
                prevalence=float(y.mean()), cut_ha=float(cut))


def predict_pairs(frame, seq, model, alpha, prep, reference):
    cut = reference["cut_ha"]
    risk = next_risk(model, alpha, prep, cut)
    logistic = expit(seq.X @ np.asarray(reference["coefficients"]) + reference["intercept"])
    persistence = (frame.delta_area_ha.to_numpy()>cut).astype(float)
    valid, y = outcomes(frame, cut)
    pairs = frame.loc[valid,KEY+["step_end_utc"]].copy()
    pairs["cut_ha"] = cut
    pairs["extreme_next"] = y
    pairs["hmm"] = risk[valid]
    pairs["logistic"] = logistic[valid]
    pairs["persistence"] = persistence[valid]
    pairs["prevalence"] = reference["prevalence"]
    need(pairs[list(PREDICTORS)].ge(0).all().all() and pairs[list(PREDICTORS)].le(1).all().all(),
         "Invalid diagnostic probabilities")
    return pairs.reset_index(drop=True)


def f1_cut(y,p):
    precision,recall,thresholds = precision_recall_curve(y,p)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(1.e-15,precision[:-1]+recall[:-1])
    # Most selective threshold among exact ties.
    return float(thresholds[np.flatnonzero(f1==f1.max())[-1]])


def fit_decisions(dev,out=OUT):
    out=Path(out)
    lock=verify(out)
    need(not (out/"forecast_lock.json").exists(),"Use another directory to repeat the run")
    need(set(dev.season)==set(DEV),"Wrong decision-training years")
    primary=lock["models"][lock["primary"]]
    folds=pd.read_csv(out/"validation_folds.csv")
    predictions=[]
    for year in FOLDS:
        train,valid=dev[dev.season<year],dev[dev.season==year]
        separate(train,valid)
        prep=fit_preprocessor(train)
        t,v=batch(train,prep),batch(valid,prep)
        r=folds[(folds.year==year)&(folds.k==primary["k"])&
                (folds.covariance==primary["covariance"])].iloc[0]
        model,_=fit_model(t,r.k,r.covariance,r.seed,**OPTIONS)
        alpha,logp=filter_forward(model,v)
        need(abs(logp.sum()-r.val_ll)<1e-4,"Development replay failed")
        ref=train_references(train,t,threshold(train))
        predictions.append(predict_pairs(valid,v,model,alpha,prep,ref))
    oof=pd.concat(predictions,ignore_index=True)
    oof.to_csv(out/"oof_decisions.csv",index=False)
    need(set(oof.season)==set(FOLDS) and not oof.duplicated(KEY).any(),"Bad decision folds")
    # Persistence is binary. Apply the F1 rule to the constant probability as well.
    cuts={m:f1_cut(oof.extreme_next,oof[m]) for m in ["hmm","logistic"]}
    cuts.update(persistence=0.5, prevalence=f1_cut(oof.extreme_next,oof.prevalence))
    prep=fit_preprocessor(dev)
    cut=json.loads((out/"train_threshold.json").read_text())["next_step_area_above_ha"]
    need(cut==threshold(dev),"Wrong training cut")
    ref=train_references(dev,batch(dev,prep),cut)
    result=dict(reference=ref,decision_thresholds=cuts,rule="event if score >= decision threshold",
                event="delta_area_ha(t+1) strictly greater than cut_ha",
                sha256={n:digest(out/n) for n in ["lock.json","oof_decisions.csv"]},
                code={n:digest(Path(__file__).with_name(n)) for n in ["forecast.py","inference.py"]})
    (out/"forecast_lock.json").write_text(json.dumps(result,indent=2))
    print("Decision thresholds",cuts,"\nEvent cut, ha",cut)
    return result


def verify_decisions(out=OUT,strict=True):
    lock=verify(out,strict=strict)
    result=json.loads((out/"forecast_lock.json").read_text())
    for n,h in result["sha256"].items():
        need(digest(out/n)==h,f"Changed: {n}")
    if strict:
        for n,h in result["code"].items():
            need(digest(Path(__file__).with_name(n))==h,"Prediction code changed")
    return lock,result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        fit_decisions(read_years(DEV),args.out)
        verify_decisions(args.out)

