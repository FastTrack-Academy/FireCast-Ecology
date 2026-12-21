"""Expanding annual validation, with an auditable record for each restart."""
import argparse
import json
from importlib.metadata import version
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .data import (DEV, OUT, SOURCE, WEATHER, FEATURES, batch, digest, fit_preprocessor,
                   need, read_years, scale_table, separate)
from .model import fit_family, parameters

FOLDS = (2022, 2023)
K_GRID = (*range(1, 13), 14, 16, 18, 20)
COV = ("tied", "diag", "full")
SEEDS = (11, 29, 47, 71, 101, 137)
EXTRA = (167, 191, 211, 239, 271, 307)
OPTIONS = dict(floor=0.04, cap=240, tol_per_step=1e-5)
MIN_STARTS = 3
# Selection is declared before evaluation. A paired, fire-cluster uncertainty
# band favours simpler models when the difference in validation LL is small.
RULE = ("In both forward folds require >=3 converged restarts, >=1 with training support. "
        "Choose the supported restart with highest training likelihood. Rank by mean "
        "of the two validation LL/interval scores. Shortlist within one paired cluster "
        "SE of the best, choose fewest free parameters, then higher validation LL. "
        "On development refit require >=1 supported and >=6 converged of 12 starts. "
        "Use training LL to choose the final restart. No outer score affects selection.")


def protocol():
    return dict(development=list(DEV), validation=list(FOLDS), k=list(K_GRID), covariance=list(COV),
                seeds=list(SEEDS), extra_refit_seeds=list(EXTRA), options=OPTIONS,
                features=FEATURES, min_converged=MIN_STARTS, rule=RULE,
                data_sha256={p.name:digest(p) for p in [SOURCE, WEATHER]},
                code_sha256={p.name:digest(p) for p in [Path(__file__).with_name(n)
                            for n in ("data.py", "model.py", "search.py")]},
                versions={p:version(p) for p in ["numpy","pandas","scikit-learn","scipy","hmmlearn",
                                                "threadpoolctl","joblib","pyarrow"]})


def make_folds(dev):
    need(set(dev.season) == set(DEV), "Only development seasons enter the search")
    for year in FOLDS:
        train, valid = dev[dev.season < year], dev[dev.season == year]
        separate(train, valid)
        prep = fit_preprocessor(train)
        yield year, batch(train, prep), batch(valid, prep), scale_table(train, prep)


def _evaluate(year, train, valid, k, cov):
    records, model, ll, ari = fit_family(train, valid, k, cov, SEEDS, **OPTIONS)
    scores = []
    if model is not None:
        scores = [dict(year=year, k=k, covariance=cov, fire_id=fid, steps=int(n), ll=float(value))
                  for fid, n, value in zip(valid.ids, valid.lengths, ll)]
    for r in records:
        r.update(year=year, train_steps=len(train.X), val_steps=len(valid.X),
                 train_fires=len(train.ids), val_fires=len(valid.ids), median_pairwise_ari=ari)
        r.update({k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in r.items()})
    return dict(records=records, scores=scores)


def run_grid(dev, out=OUT, jobs=4, resume=True):
    """Cache each completed cell, keyed by input, protocol and implementation hashes."""
    out=Path(out)
    need(not (out/'lock.json').exists(), "Use a separate output directory for reruns")
    out.mkdir(exist_ok=True, parents=True)
    manifest = json.dumps(protocol(), sort_keys=True, indent=2)
    (out/'protocol.json').write_text(manifest, encoding='utf-8')
    cache=out/'.cache'/sha256(manifest.encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    records, scores, todo, scalers = [], [], [], []
    for year, t, v, stats in make_folds(dev):
        scalers.append(stats.assign(validation=year))
        for k in K_GRID:
            for cov in COV:
                file=cache/f'{year}_{cov}_{k}.json'
                if resume and file.exists():
                    result=json.loads(file.read_text())
                    records.extend(result['records'])
                    scores.extend(result['scores'])
                else:
                    todo.append((year,t,v,k,cov))
    pd.concat(scalers).to_csv(out/'fold_preprocessing.csv',index=False)
    tic=time.perf_counter()
    print(f"{len(todo)} families pending with {len(SEEDS)} starts each",flush=True)
    # Submit different sizes together to avoid an idle queue at the end.
    todo.sort(key=lambda a: a[3] * len(a[1].X) * (1 if a[4]=='diag' else 2), reverse=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        work = Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(
                delayed(_evaluate)(*item) for item in todo)
        for i,result in enumerate(work):
            records.extend(result['records'])
            scores.extend(result['scores'])
            first=result['records'][0]
            file=cache/"{year}_{covariance}_{k}.json".format(**first)
            file.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False))
            file.with_suffix('.tmp').replace(file)
            if i%4==0 or i==len(todo)-1:
                print(f"{i+1}/{len(todo)} complete, {time.perf_counter()-tic:.0f} s",flush=True)
    results=pd.DataFrame(records).sort_values(['year','covariance','k','seed']).reset_index(drop=True)
    need(len(results)==len(FOLDS)*len(K_GRID)*len(COV)*len(SEEDS),"Incomplete search")
    by_fire=pd.DataFrame(scores).sort_values(['year','covariance','k','fire_id']).reset_index(drop=True)
    results.to_csv(out/'validation_restarts.csv',index=False)
    by_fire.to_csv(out/'validation_fire_ll.csv',index=False)
    return results,by_fire


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    run_grid(read_years(DEV),args.out,args.jobs)
