"""Choose and lock a primary model plus interpretable references using development only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from .data import DEV, OUT, batch, fit_preprocessor, digest, need, read_years, scale_table
from .model import (GaussianHMM, diagnostics, fit_family, pack, parameters, unpack)
from .search import COV, SEEDS, EXTRA, OPTIONS, protocol
from .selection import summarize

STEMS = ["protocol.json","validation_restarts.csv","validation_fire_ll.csv","fold_preprocessing.csv",
         "validation_folds.csv","model_comparison.csv","preprocessing.csv","refit_restarts.csv",
         "default_baselines.csv","refit_summary.csv","train_threshold.json","sensitivity.csv"]


def defaults(train):
    """Plain reference models. Only converged one-state references are carried forward."""
    rows=[]
    with threadpool_limits(1):
        for cov in COV:
            for k in [1,2]:
                model=GaussianHMM(n_components=k,covariance_type=cov,random_state=11)
                model.fit(train.X, lengths=train.lengths)
                stats=diagnostics(model,train,tuned=False)
                rows.append(dict(covariance=cov,k=k,parameters=parameters(k,cov),seed=11,**stats))
    return pd.DataFrame(rows)


def refit(train, k, cov):
    rows, model, _, ari = fit_family(train, None, k, cov, SEEDS+EXTRA, **OPTIONS)
    successes=sum(r["converged"] for r in rows)
    meta=dict(k=int(k), covariance=cov, ari=ari, n_converged=int(successes),
              n_eligible=sum(r["eligible"] for r in rows), passes=bool(model and successes>=6))
    if model is not None:
        best=next(r for r in rows if r["picked"])
        meta.update(seed=best["seed"],train_step=best["train_step"],bic=best["bic"],
                    min_mass=best["min_mass"],min_fires=best["min_fires"])
    return meta, rows, model


def initial_configs(table):
    """Primary, pure validation leader, one comparator per structure, and simple references."""
    eligible=table[table.passes].sort_values(["validation","parameters"],ascending=[False,True])
    simple=table[table.shortlist].iloc[0]
    names=[(simple.covariance,int(simple.k))]
    for cov in COV:
        sub=eligible[eligible.covariance.eq(cov)]
        if len(sub):
            names.append((cov,int(sub.iloc[0].k)))
    # A separately disclosed comparator under a stronger support rule. Never
    # re-select the primary from this reference or the secondary experiments.
    robust=eligible[eligible.min_n_eligible.ge(3)]
    if len(robust):
        names.append((robust.iloc[0].covariance,int(robust.iloc[0].k)))
    return list(dict.fromkeys(names + [("diag",1),("tied",1)]))


def threshold(dev):
    # Exclude the first row of each fire, since it cannot be a within-fire next step.
    return float(dev.loc[dev.step.gt(0),"delta_area_ha"].quantile(.90))


def freeze(dev, out=OUT, jobs=4):
    """Create a signed-by-digest snapshot before any external test data are loaded."""
    out=Path(out)
    need(set(dev.season)==set(DEV),"Unexpected refit years")
    need(not (out/"lock.json").exists(), "Use a separate folder for replication")
    plan=json.loads((out/"protocol.json").read_text())
    need(plan==protocol(),"Search code, data or package versions have changed")
    runs=pd.read_csv(out/"validation_restarts.csv")
    by_fire=pd.read_csv(out/"validation_fire_ll.csv")
    folds, table=summarize(runs,by_fire)
    folds.to_csv(out/"validation_folds.csv",index=False)
    table.to_csv(out/"model_comparison.csv",index=False)
    prep=fit_preprocessor(dev)
    train=batch(dev,prep)
    scale_table(dev,prep).to_csv(out/"preprocessing.csv",index=False)
    defaults(train).to_csv(out/"default_baselines.csv",index=False)
    candidates=initial_configs(table)
    print("Refitting",candidates,flush=True)
    results={}
    def attempt(configs):
        with parallel_config(backend="loky",inner_max_num_threads=1):
            trials=Parallel(n_jobs=jobs)(delayed(refit)(train,k,cov) for cov,k in configs)
        results.update(zip(configs,trials))
        for meta, _, _ in trials:
            print(meta,flush=True)
    attempt(candidates)
    # Predeclared fallback in case the simplest finalist fails the refit safeguards.
    order=table[table.passes].sort_values(["shortlist","parameters","validation"],
                                          ascending=[False,True,False])
    primary=None
    for r in order.itertuples():
        key=(r.covariance,r.k)
        if key not in results:
            attempt([key])
        if results[key][0]["passes"]:
            primary=key
            break
    need(primary is not None,"No model passed refit reliability checks")
    restarted=[a for _,rows,_ in results.values() for a in rows]
    pd.DataFrame(restarted).to_csv(out/"refit_restarts.csv",index=False)
    pd.DataFrame([r[0] for r in results.values()]).to_csv(out/"refit_summary.csv",index=False)
    labels={}
    files=list(STEMS)
    for key,(meta,_,model) in results.items():
        if not meta["passes"]:
            continue
        name=f"{key[0]}_{key[1]}"
        target=f"model_{name}.npz"
        # Native start, transition and covariance indices all use the same order.
        # S01 is the smallest fitted mean log new area. No holdout sorting.
        order=np.argsort(model.means_[:,0],kind="stable")
        np.savez_compressed(out/target,**pack(model),state_order=order,
                            imputation=prep[0].statistics_,center=prep[-1].mean_,scale=prep[-1].scale_,
                            features=np.array(prep.feature_names_in_,dtype=str),
                            trace=np.array(model.monitor_.history))
        with np.load(out/target,allow_pickle=False) as arrays:
            reloaded=unpack(arrays)
        need(abs(reloaded.score(train.X,train.lengths)-meta["train_step"]*len(train.X))<1e-5,
             "Model reload changed likelihood")
        labels[name]=dict(path=target,seed=int(meta["seed"]),covariance=key[0],k=int(key[1]),
                          primary=bool(primary==key))
        files.append(target)
    policy={"next_step_area_above_ha":threshold(dev),
            "definition":"strictly above the training 90th percentile of noninitial delta_area_ha",
            "reference":"within-fire persistence, constant training prevalence and fixed logistic regression",
            "features":"same transformed step through t only",
            "operating_point":"highest training F1 on expanding out-of-fold predictions for each probabilistic model",
            "cv_thresholds":"locally estimated within each training fold, no target labels cross a fire boundary",
            "uncertainty":"paired whole-fire bootstrap, 2000 draws, seed 2026",
            "spatial_check":"report a sensitivity subset excluding whole test fires sharing any 90 m arrival cell with training"}
    (out/"train_threshold.json").write_text(json.dumps(policy,indent=2))
    lock={"primary":f"{primary[0]}_{primary[1]}","models":labels,
          "development_years":list(DEV),"future_years":[2024,2025,2026],
          "file_sha256":{n:digest(out/n) for n in files},
          "comparison":"best validation in each covariance family, highest validation with >=3 eligible per fold, "
                       "one-state references and primary with transition rows replaced by training state frequencies",
          "selection_code":{n:digest(Path(__file__).with_name(n)) for n in ("freeze.py","selection.py","sensitivity.py")}}
    (out/"lock.json").write_text(json.dumps(lock,indent=2))
    print("Frozen primary",lock["primary"],flush=True)
    return lock


def verify(out=OUT, strict=True):
    out=Path(out)
    lock=json.loads((out/"lock.json").read_text())
    for name,expected in lock["file_sha256"].items():
        need(digest(out/name)==expected, f"Frozen file has changed: {name}")
    plan=json.loads((out/"protocol.json").read_text())
    now=protocol()
    need(plan["data_sha256"]==now["data_sha256"],"Release data changed")
    if strict:
        need(now==plan,"Environment or model code differs from the original run")
        for name,expected in lock["selection_code"].items():
            need(digest(Path(__file__).with_name(name))==expected,"Selection code changed")
    need([n for n,m in lock["models"].items() if m["primary"]]==[lock["primary"]],"Primary mismatch")
    return lock


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    freeze(read_years(DEV),args.out,args.jobs)
    verify(args.out)
