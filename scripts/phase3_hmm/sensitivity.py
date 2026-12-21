"""Secondary checks after the initial grid. Never consume 2024–26 observations."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from joblib import Parallel, delayed, parallel_config

from .data import DEV, OUT, read_years
from .model import fit_family
from .search import FOLDS, make_folds, OPTIONS, SEEDS

# Extra starts are partitioned into three experiments with the same budget as
# the initial grid. Include both untried intermediate K and harder upper bounds.
REPEATS = [tuple(range(base,base+6)) for base in (401,501,601)]
CHECKS = [("diag",k) for k in (3,5,6,7,8,9,10,11,12,13,14,15,16,18,20,24)] + [("tied",9),("full",6)]


def one(job):
    year,train,valid,cov,k,block,seeds,floor=job
    specs=dict(OPTIONS,floor=floor)
    runs, _, _, ari=fit_family(train,valid,k,cov,seeds,**specs)
    win=next((r for r in runs if r["picked"]),None)
    return dict(year=year,covariance=cov,k=k,block=block,floor=floor,ari=ari,
                train=win["train_step"] if win else np.nan,
                score=win["val_step"] if win else np.nan,
                seed=win["seed"] if win else np.nan,
                n_ok=sum(r["eligible"] for r in runs),
                n_converged=sum(r["converged"] for r in runs),
                typical_score=np.median([r["val_step"] for r in runs if r["converged"]])
                    if any(r["converged"] for r in runs) else np.nan)


def sensitivity(dev,out=OUT,jobs=4):
    tests=[]
    for year,train,valid,_ in make_folds(dev):
        for cov,k in CHECKS:
            for b,seeds in enumerate(REPEATS,1):
                tests.append((year,train,valid,cov,k,b,seeds,OPTIONS["floor"]))
        for floor in [.01,.09]:
            for cov,k in [("tied",9),("full",6),("diag",8),("diag",12)]:
                tests.append((year,train,valid,cov,k,0,SEEDS,floor))
    tests.sort(key=lambda j:len(j[1].X)*j[4]*(1 if j[3]=="diag" else 2),reverse=True)
    data=[]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        for i,result in enumerate(Parallel(n_jobs=jobs,return_as="generator_unordered",batch_size=1)(
                delayed(one)(test) for test in tests)):
            data.append(result)
            if i%10==0:
                print(f"{i+1}/{len(tests)}",flush=True)
    df=pd.DataFrame(data).sort_values(["floor","year","covariance","k","block"])
    df.to_csv(Path(out)/"sensitivity.csv",index=False)
    return df


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    sensitivity(read_years(DEV),jobs=args.jobs)
