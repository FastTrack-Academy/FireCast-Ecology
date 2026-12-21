"""Score the locked models and fixed controls. There is no test-driven selection here."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import (DEV, TEST, OUT, KEY, batch, digest, fit_preprocessor, need, physical, read_years, separate)
from .forecast import verify_decisions, predict_pairs
from .geography import overlap_annual, sample_link, input_hashes
from .inference import load_model, memoryless, sequence_frame
from .metrics import likelihood_summary, diagnostic_summary, occupancy, reliability
from .model import per_fire

CODE=("metrics.py","geography.py","stability.py","evaluate.py")
REPORTS=("state_restarts.csv","state_profiles.csv","transitions.csv","state_pairs.csv","state_means_z.csv",
         "state_sd_z.csv","crosswalk_12_to_8_counts.csv","spatial_overlap.csv","ll_by_fire.csv",
         "likelihood.csv","diagnostic_scores.csv","contrasts.csv","occupancy.csv","calibration.csv",
         "input_drift.csv","states_12h.parquet","diagnostic_pairs.parquet","pixel_state_keys.parquet")


def attach_overlap(frame, spatial):
    out=frame.merge(spatial[["season","fire_id","spatially_disjoint"]],how="left",
                    on=["season","fire_id"],validate="m:1")
    need(out.spatially_disjoint.isna().eq(out.partition.eq("train")).all(),"Bad spatial membership")
    out["spatially_disjoint"]=out.spatially_disjoint.astype("boolean")
    return out


def input_summary(frame,part,seq):
    raw=physical(frame)
    groups=[(part,np.arange(len(frame)))]+list(frame.groupby("season").indices.items())
    tables=[]
    for label,idx in groups:
        z=seq.X[idx]
        g=raw.iloc[idx]
        tables.append(pd.DataFrame(dict(group=str(label),feature=g.columns,rows=len(g),
                     missing=g.isna().sum().to_numpy(),zero=g.eq(0).sum().to_numpy(),
                     median=g.median().to_numpy(),z_mean=z.mean(axis=0),z_sd=z.std(axis=0),
                     abs_z_gt_3=(np.abs(z)>3).mean(axis=0))))
    return pd.concat(tables,ignore_index=True)


def evaluate(out=OUT):
    out=Path(out)
    lock,dec=verify_decisions(out)
    need(not (out/"evaluation.json").exists(),"Evaluation already released. Verify or rerun separately.")
    dev=read_years(DEV)
    prep=fit_preprocessor(dev)
    train=batch(dev,prep)
    models={name:load_model(out,label,prep)[0] for name,label in lock["models"].items()}
    primary=lock["primary"]
    m,order=load_model(out,lock["models"][primary],prep)
    models["no_memory"]=memoryless(m,train)
    for name in REPORTS[:6]:
        need((out/name).is_file(), "Run the development stability checks first")
    # First external release. Everything including the next-step rule is already fixed.
    test=read_years(TEST)
    separate(dev,test)
    future=batch(test,prep)
    spatial=overlap_annual(dev,test)
    spatial.to_csv(out/"spatial_overlap.csv",index=False)
    print("Spatial disjoint holdout fires",spatial.spatially_disjoint.sum(),"/",len(spatial),flush=True)
    fire_scores,states,pairs,drift=[],[],[],[]
    for part,frame,seq in (("train",dev,train),("holdout",test,future)):
        drift.append(input_summary(frame,part,seq))
        st,alpha=sequence_frame(frame,part,m,order,seq)
        metadata=st[["season","fire_id","partition","method"]].drop_duplicates().reset_index(drop=True)
        need(np.array_equal(metadata.fire_id,seq.ids),"Multiple methods within one fire")
        metadata["steps"]=seq.lengths
        for name,model in models.items():
            ll=per_fire(model,seq)
            need(np.isfinite(ll).all() and abs(ll.sum()-model.score(seq.X,lengths=seq.lengths))<1e-5,
                 "Invalid score or sequence boundary")
            metadata[name]=ll
        need(np.allclose(metadata[primary],np.add.reduceat(st.ll_increment.to_numpy(),seq.starts),
                         rtol=1e-9,atol=1e-7),"Filtered LL mismatch by fire")
        p=predict_pairs(frame,seq,m,alpha,prep,dec["reference"])
        p=p.merge(metadata[["season","fire_id","partition","method"]],on=["season","fire_id"],
                  how="left",validate="m:1")
        states.append(st)
        pairs.append(p)
        fire_scores.append(metadata)
    concat=lambda parts: attach_overlap(pd.concat(parts,ignore_index=True),spatial)
    scores,states,pairs=map(concat,[fire_scores,states,pairs])
    need(not states.duplicated(KEY).any() and not pairs.duplicated(KEY).any(),"Duplicate keys after scoring")
    ll,c1=likelihood_summary(scores,list(models),primary)
    metrics,c2=diagnostic_summary(pairs,dec["decision_thresholds"])
    sample=sample_link(states)
    for df,file in ((scores,"ll_by_fire"),(ll,"likelihood"),(metrics,"diagnostic_scores"),
                    (pd.concat([c1,c2]),"contrasts"),(occupancy(states),"occupancy"),
                    (reliability(pairs),"calibration"),(pd.concat(drift),"input_drift")):
        df.to_csv(out/(file+".csv"),index=False)
    for df,file in [(states,"states_12h"),(pairs,"diagnostic_pairs"),(sample,"pixel_state_keys")]:
        df.to_parquet(out/(file+".parquet"),index=False)
    release=dict(primary=primary,sha256={f:digest(out/f) for f in (*REPORTS,"forecast_lock.json")
                    if (out/f).is_file()},code={n:digest(Path(__file__).with_name(n)) for n in CODE},
                 spatial_inputs=input_hashes(),training_steps=len(dev),holdout_steps=len(test),
                 training_fires=len(train.ids),holdout_fires=len(future.ids),
                 state_rows=len(states),pixel_rows=len(sample),diagnostic_rows=len(pairs),
                 paired_draws=2000,resample_seed=2026)
    (out/"evaluation.json").write_text(json.dumps(release,indent=2))
    print(ll[ll.group.isin(["train","holdout"])].round(4).to_string(index=False))
    print(metrics[metrics.group=="holdout"].round(4).to_string(index=False))
    return release


def verify_release(out=OUT, strict=True, spatial=True):
    lock,_=verify_decisions(out,strict=strict)
    result=json.loads((out/"evaluation.json").read_text())
    need(result["primary"]==lock["primary"],"Wrong release")
    for n,h in result["sha256"].items():
        need(digest(out/n)==h,"Evaluation file changed: "+n)
    if spatial:
        need(input_hashes()==result["spatial_inputs"],"Updated spatial inputs")
    if strict:
        for name,h in result["code"].items():
            need(digest(Path(__file__).with_name(name))==h,"Evaluation code changed: "+name)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(1):
        if not args.verify:
            evaluate(args.out)
        verify_release(args.out)
        print("Verified release")

