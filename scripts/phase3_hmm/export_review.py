"""Write separate estimator inputs, a fire split manifest and paper-ready figures."""
import argparse
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import DEV, TEST, KEY, OUT, FEATURES, batch, fit_preprocessor, read_years, separate, physical, need, digest
from .evaluate import verify_release
from .forecast import verify_decisions
from .inference import load_model
from .search import FOLDS


def save_arrays(frame,seq,part,path):
    """Arrays use the final training transform. Do not reuse for earlier validation folds."""
    np.savez_compressed(path, X=seq.X, lengths=seq.lengths, sequence_ids=seq.ids,
                       features=np.asarray(FEATURES,dtype=str), partition=np.array(part),
                       season=frame.season.to_numpy(dtype=int), fire_id=frame.fire_id.to_numpy(dtype=str),
                       step=frame.step.to_numpy(dtype=int), missing_before_fill=physical(frame).isna().to_numpy(),
                       step_start_utc=frame.step_start_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(dtype=str))
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(a["X"],seq.X)
        np.testing.assert_array_equal(a["fire_id"],np.repeat(a["sequence_ids"],a["lengths"]))
        np.testing.assert_array_equal(a["step"],frame.step)
        np.testing.assert_array_equal(a["features"],np.asarray(FEATURES))
        need(all(a[n].dtype.kind!="O" for n in a.files),"Unsafe object arrays")
    manifest=frame.groupby(["season","fire_id"],sort=False,as_index=False).agg(
        steps=("step","size"),first_utc=("step_start_utc","min"),end_utc_exclusive=("step_end_utc","max"),
        provisional=("provisional","first"),method=("method","first"))
    manifest["partition"]=part
    for year in FOLDS:
        manifest[f"fold_{year}"]=np.select([manifest.season.lt(year),manifest.season.eq(year)],
                                          ["fit","validate"],default="unused")
    manifest["file"]=path.name
    manifest["row_start"]=seq.starts
    manifest["row_stop_exclusive"]=seq.starts+seq.lengths
    np.testing.assert_array_equal(manifest.fire_id,seq.ids)
    return manifest


def charts(dev,states,prep,primary,out):
    os.environ.setdefault("MPLBACKEND","Agg")
    os.environ.setdefault("MPLCONFIGDIR",str((out/".cache/mpl").resolve()))
    from . import figures
    def read(name,**kwargs):
        return pd.read_csv(out/(name+".csv"),**kwargs)
    folder=out/"figures"
    cohort=states.groupby("season").agg(fires=("fire_id","nunique"),steps=("step","size"))
    event=dev[dev.fire_id=="NBAC-2023-677"].merge(
        states[KEY+["state_viterbi"]+[c for c in states if c.startswith("smoothed_")]],on=KEY,validate="1:1")
    pairs=pd.read_parquet(out/"diagnostic_pairs.parquet")
    figures.split_chart(cohort,folder)
    figures.selection_chart(read("model_comparison"),read("validation_folds"),folder)
    figures.external_chart(read("likelihood"),read("contrasts"),primary,folder)
    figures.profiles_chart(read("state_profiles",index_col=0),read("state_omissions",index_col=0),prep,folder)
    figures.transitions_chart(read("transitions",index_col=0),read("crosswalk_12_to_8_counts",index_col=0),folder)
    figures.event_chart(event,folder)
    scores=read("diagnostic_scores")
    figures.diagnostic_chart(pairs[pairs.partition.eq("holdout")],scores[scores.group.eq("holdout")],
                             read("calibration"),folder)
    figures.footprint_chart(read("area_by_state"),folder)


def export(out=OUT,render=True):
    release=verify_release(out)
    lock,_=verify_decisions(out)
    dev,hold=read_years(DEV),read_years(TEST)
    separate(dev,hold)
    prep=fit_preprocessor(dev)
    primary=lock["primary"]
    m,_=load_model(out,lock["models"][primary],prep)
    manifest=[]
    ll=pd.read_csv(out/"likelihood.csv").query("model==@primary").set_index("group")
    for part,frame in [("train",dev),("holdout",hold)]:
        seq=batch(frame,prep)
        path=out/f"{part}_inputs.npz"
        manifest.append(save_arrays(frame,seq,part,path))
        with np.load(path,allow_pickle=False) as a:
            score=m.score(a["X"],lengths=a["lengths"])
        need(abs(score-ll.loc[part,"log_likelihood"])<1.e-6,"Serialized input score mismatch")
        print(part,len(frame),len(seq.ids),round(score,5))
    joined=pd.concat(manifest,ignore_index=True)
    need(joined.fire_id.is_unique,"Fire crosses split")
    need(joined.steps.sum()==release["state_rows"],"Missing rows")
    joined.to_csv(out/"split_manifest.csv",index=False)
    if render:
        charts(dev,pd.read_parquet(out/"states_12h.parquet"),prep,primary,out)
    names=["evaluation.json","train_inputs.npz","holdout_inputs.npz","split_manifest.csv",
           "area_by_state.csv","area_by_fire_state.csv","pixel_growth_state.parquet",
           "state_omissions.csv","training_omissions.csv","training_stability.csv",
           "training_stability_counts.csv","weather_sensitivity.csv"]
    code=["export_review.py","footprint.py","robustness.py","figures.py"]
    d={"artifacts":{n:digest(out/n) for n in names},
       "postprocessing":{n:digest(Path(__file__).with_name(n)) for n in code}}
    (out/"supplement.json").write_text(json.dumps(d,indent=2))


def verify_supplement(out=OUT):
    d=json.loads((out/"supplement.json").read_text())
    for name,val in d["artifacts"].items():
        need(digest(out/name)==val,"Supplement changed: "+name)
    for name,val in d["postprocessing"].items():
        need(digest(Path(__file__).with_name(name))==val,"Supplement code changed: "+name)
    print("Verified supplementary exports")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if not args.verify:
        export()
    verify_supplement()

