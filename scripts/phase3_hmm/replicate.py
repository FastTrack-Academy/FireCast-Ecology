"""Reproduce development from scratch in a separate directory. The holdout stays closed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import DEV, OUT, need, read_years
from .forecast import fit_decisions, verify_decisions
from .freeze import freeze, verify
from .robustness import assess
from .search import run_grid
from .sensitivity import sensitivity
from .stability import stability


def confirm(out):
    """Check the new estimates against the released development run without refitting on test."""
    expected,original=verify_decisions(OUT)
    new,repeated=verify_decisions(out)
    need(new["primary"]==expected["primary"] and new["models"]==expected["models"],"Model choice changed")
    for meta in new["models"].values():
        with np.load(out/meta["path"],allow_pickle=False) as a, np.load(OUT/meta["path"],allow_pickle=False) as b:
            need(set(a.files)==set(b.files),"Model schema changed")
            for k in a.files:
                if a[k].dtype.kind in "UOS":
                    np.testing.assert_array_equal(a[k],b[k])
                else:
                    np.testing.assert_allclose(a[k],b[k],atol=1e-7,rtol=1e-8)
    for field in ["reference","decision_thresholds"]:
        for k,v in original[field].items():
            np.testing.assert_allclose(v,repeated[field][k],atol=1e-7,rtol=1e-8)
    for name in ("validation_restarts", "validation_fire_ll", "model_comparison", "sensitivity",
                 "refit_restarts","state_profiles","state_restarts","training_stability","state_omissions"):
        pd.testing.assert_frame_equal(pd.read_csv(OUT/(name+".csv")),pd.read_csv(out/(name+".csv")),
                                      check_exact=False,rtol=1e-7,atol=1e-6)
    print("Reproduced all fitted models, validation scores, restart checks and decision rules.")


def replicate(out,jobs=4):
    out=Path(out).resolve()
    need(out!=OUT.resolve(),"Preserve the release directory")
    need(not (out/"lock.json").exists(),"Specify a fresh output folder, or use --check")
    need(1<=jobs<=12,"Choose between 1 and 12 worker processes")
    dev=read_years(DEV)
    with threadpool_limits(1):
        run_grid(dev,out,jobs=jobs)
        sensitivity(dev,out,jobs=jobs)
        freeze(dev,out,jobs=jobs)
        verify(out)
        fit_decisions(dev,out)
        stability(dev,out,jobs=jobs)
        assess(dev,out,jobs=jobs)
        confirm(out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    if args.check:
        confirm(args.out)
    else:
        replicate(args.out,args.jobs)

