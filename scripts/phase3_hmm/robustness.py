"""Post-selection stress tests on training years only. No model can be re-selected here."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .data import DEV, OUT, KEY, SOURCE, batch, fit_preprocessor, need, read_years
from .freeze import verify
from .inference import load_model
from .model import fit_family
from .search import OPTIONS, SEEDS


def groups(dev,blocks=10):
    """Spread large fires within each training season across folds without splitting any fire."""
    sizes=dev.groupby(["season","fire_id"]).size().rename("steps").reset_index()
    sizes=sizes.sort_values(["season","steps","fire_id"],ascending=[True,False,True])
    pos=sizes.groupby("season").cumcount()
    # Alternate direction to reduce imbalance in lengths.
    sizes["block"]=np.where((pos//blocks)%2==0,pos%blocks,blocks-1-pos%blocks)
    return sizes


def assignment(ref,alt,k):
    c=np.zeros((k,k),dtype=int)
    np.add.at(c,(ref,alt),1)
    denom=c.sum(axis=1)[:,None]+c.sum(axis=0)[None,:]-c
    jac=np.divide(c,denom,out=np.zeros_like(c,dtype=float),where=denom>0)
    rows,cols=linear_sum_assignment(jac,maximize=True)
    return rows[np.argsort(cols)]


def perturb(dev,reference,info,block,omit):
    """Align labels on the common training observations. Compare only on omitted trajectories."""
    mask=dev.fire_id.isin(omit).to_numpy()
    retained,omitted=dev[~mask],dev[mask]
    k=info["k"]
    with threadpool_limits(1):
        prep=fit_preprocessor(retained)
        train,valid=batch(retained,prep),batch(omitted,prep)
        records,model,_,_=fit_family(train,None,k,info["covariance"],SEEDS[:3],**OPTIONS)
        need(model is not None,"All perturbation starts failed")
        mapping=assignment(reference[~mask],model.predict(train.X,lengths=train.lengths),k)
        path=mapping[model.predict(valid.X,lengths=valid.lengths)]
        rows=pd.DataFrame({"block":block,"state": [f"S{i+1:02d}" for i in range(k)],
             "intersection":[np.sum((path==j)&(reference[mask]==j)) for j in range(k)],
             "union":[np.sum((path==j)|(reference[mask]==j)) for j in range(k)]})
        summary=dict(block=block,omitted_fires=len(omit),omitted_steps=len(valid.X),
                     ari=adjusted_rand_score(reference[mask],path),agreement=np.mean(reference[mask]==path),
                     chosen_seed=next(r["seed"] for r in records if r["picked"]),
                     eligible=sum(r["eligible"] for r in records))
    return rows,summary


def assess(dev,out=OUT,jobs=4):
    need(set(dev.season)==set(DEV),"Development only")
    lock=verify(out)
    info=lock["models"][lock["primary"]]
    prep=fit_preprocessor(dev)
    m,order=load_model(out,info,prep)
    seq=batch(dev,prep)
    reference=np.argsort(order)[m.predict(seq.X,lengths=seq.lengths)]
    sizes=groups(dev)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        trials=Parallel(n_jobs=jobs)(delayed(perturb)(dev,reference,info,int(block),g.fire_id.to_list())
                for block,g in sizes.groupby("block"))
    counts=pd.concat([r[0] for r in trials])
    pooled=counts.groupby("state")[["union","intersection"]].sum()
    pooled["jaccard_omitted"]=pooled.intersection/pooled.union
    results=pd.DataFrame([r[1] for r in trials])
    need(results.omitted_steps.sum()==len(dev) and results.omitted_fires.sum()==dev.fire_id.nunique(),
         "Did not cover development")
    sizes.to_csv(out/"training_omissions.csv",index=False)
    results.to_csv(out/"training_stability.csv",index=False)
    counts.to_csv(out/"training_stability_counts.csv",index=False)
    pooled.to_csv(out/"state_omissions.csv")
    # A measurement perturbation keeping every fitted parameter identical.
    old=pd.read_parquet(SOURCE,columns=KEY+["precip_prev_7d"],filters=[("season","in",list(DEV))])
    alt=dev.drop(columns="precip_prev_7d").merge(old,on=KEY,validate="1:1",how="left")
    need(alt[KEY].equals(dev[KEY]) and alt.precip_prev_7d.notna().all(),"Old input mismatch")
    x=batch(alt,prep)
    path=np.argsort(order)[m.predict(x.X,lengths=x.lengths)]
    results_old=dev[KEY].assign(precip_changed=~np.isclose(alt.precip_prev_7d,dev.precip_prev_7d,atol=1e-6,rtol=0),
                                 viterbi_changed=path!=reference).groupby("season").agg(
                      rows=("step","size"),changed_precip=("precip_changed","sum"),
                      changed_label=("viterbi_changed","sum"))
    results_old.to_csv(out/"weather_sensitivity.csv")
    print(results.round(3).to_string(index=False))
    print(pooled.round(3).to_string())
    print(results_old.sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        assess(read_years(DEV),args.out,args.jobs)

