"""Training-only state interpretation, restart alignment and cross-resolution checks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .data import DEV, OUT, batch, fit_preprocessor, need, physical, read_years, FEATURES
from .freeze import verify
from .inference import load_model, sequence_frame, next_risk
from .model import fit_model
from .search import OPTIONS


def align(reference, other, k):
    """One-to-one assignment maximizing the sum of per-state Jaccard overlaps."""
    shared=np.zeros((k,k),dtype=float)
    np.add.at(shared,(reference,other),1)
    union=shared.sum(axis=1)[:,None]+shared.sum(axis=0)[None,:]-shared
    jaccard=np.divide(shared,union,out=np.zeros_like(shared),where=union>0)
    rows,cols=linear_sum_assignment(jaccard, maximize=True)
    return jaccard[rows,cols]


def refit_alignment(record, seq, ref):
    with threadpool_limits(limits=1):
        m,_=fit_model(seq,record["k"],record["covariance"],record["seed"],**OPTIONS)
        ll=m.score(seq.X,lengths=seq.lengths)
        need(abs(ll-record["train_ll"])<1e-4,"Training replay changed")
        path=m.predict(seq.X,lengths=seq.lengths)
        overlaps=align(ref,path,m.n_components)
        ari=adjusted_rand_score(ref,path)
        return [{"seed":record["seed"],"state":f"S{i+1:02d}","jaccard":v,"ari":ari}
                  for i,v in enumerate(overlaps)]


def profile(dev, m, order, seq, st, cut, prep):
    ids=[f"S{j+1:02d}" for j in range(len(order))]
    s=st.state_viterbi
    raw=physical(dev).assign(state=s,fire=dev.fire_id)
    g=raw.groupby("state",sort=True)
    median=g[FEATURES].median().reindex(ids)
    A=m.transmat_[order][:,order]
    change=A.copy()
    np.fill_diagonal(change,0)
    change=change/change.sum(axis=1,keepdims=True)
    gamma=st[[f"smoothed_{v}" for v in ids]].to_numpy()
    mass=np.add.reduceat(gamma,seq.starts,axis=0)
    risk=next_risk(m,np.eye(len(ids))[order],prep,cut)
    result=median.assign(
        steps=g.size(), fraction=g.size()/len(dev), fires=g.fire.nunique(),
        expected_steps=mass.sum(axis=0), largest_fire_share=mass.max(axis=0)/mass.sum(axis=0),
        area_p10=g.area.quantile(.1),area_p90=g.area.quantile(.9),
        no_area=raw.area.eq(0).groupby(s).mean(), no_detection=raw.hotspots.eq(0).groupby(s).mean(),
        p_stay=np.diag(A), mean_run_hours=12/(1-np.diag(A)), next_extreme=risk,
        next_on_exit=np.array(ids)[change.argmax(axis=1)],most_likely_exit_share=change.max(axis=1),
        max_filtered=st.p_max_filtered.groupby(s).mean(),max_smoothed=st.p_max_smoothed.groupby(s).mean(),
        n_first=dev.step.eq(0).groupby(s).sum(),
        fallback=dev.terrain_source.eq("grid_fallback").groupby(s).mean(),
        median_onset_step=g.apply(lambda h: dev.loc[h.index,"step"].median())
    )
    result.index.name="state"
    return result,pd.DataFrame(A,index=pd.Index(ids,name="from"), columns=ids)


def neighbouring_states(m,order):
    """Compare Gaussian emissions and next-state distributions on the same coarse partition."""
    pairs=[]
    mus=m.means_[order]
    sig=m.covars_[order]
    A=m.transmat_[order][:,order]
    for i in range(len(order)):
        for j in range(i+1,len(order)):
            delta=mus[i]-mus[j]
            avg=(sig[i]+sig[j])/2
            bdist=(delta @ np.linalg.solve(avg,delta)/8 + .5*np.linalg.slogdet(avg)[1]
                   - .25*(np.linalg.slogdet(sig[i])[1]+np.linalg.slogdet(sig[j])[1]))
            merged=np.delete(A,[i,j],axis=1)
            coarse=np.column_stack([merged,A[:,i]+A[:,j]])
            pairs.append(dict(first=f"S{i+1:02d}",second=f"S{j+1:02d}",
                              bhattacharyya_distance=bdist,
                              next_js_distance=jensenshannon(coarse[i],coarse[j],base=2)))
    return pd.DataFrame(pairs).sort_values("bhattacharyya_distance").reset_index(drop=True)


def stability(dev,out=OUT,jobs=4):
    need(set(dev.season)==set(DEV),"Training states only")
    lock=verify(out)
    primary=lock["models"][lock["primary"]]
    prep=fit_preprocessor(dev)
    seq=batch(dev,prep)
    m,order=load_model(out,primary,prep)
    states,_=sequence_frame(dev,"train",m,order,seq)
    ref=states.state_viterbi.str[1:].astype(int).to_numpy()-1
    table=pd.read_csv(out/"refit_restarts.csv")
    other=table[table.k.eq(m.n_components)&table.covariance.eq(m.covariance_type)&table.eligible&~table.picked]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        sets=Parallel(n_jobs=jobs)(delayed(refit_alignment)(r,seq,ref) for r in other.to_dict("records"))
    overlaps=pd.DataFrame([r for group in sets for r in group])
    overlaps.to_csv(out/"state_restarts.csv",index=False)
    from .freeze import threshold
    stats,A=profile(dev,m,order,seq,states,threshold(dev),prep)
    stats["restart_jaccard"]=overlaps.groupby("state").jaccard.median()
    stats["restart_jaccard_p10"]=overlaps.groupby("state").jaccard.quantile(.1)
    stats.to_csv(out/"state_profiles.csv")
    A.to_csv(out/"transitions.csv")
    neighbouring_states(m,order).to_csv(out/"state_pairs.csv",index=False)
    pd.DataFrame(m.means_[order],columns=FEATURES,index=stats.index).to_csv(out/"state_means_z.csv")
    pd.DataFrame(np.sqrt(np.diagonal(m.covars_[order],axis1=-2,axis2=-1)),
                 columns=FEATURES,index=stats.index).to_csv(out/"state_sd_z.csv")
    if "diag_8" in lock["models"] and lock["primary"]!="diag_8":
        simpler,alt=load_model(out,lock["models"]["diag_8"],prep)
        path=simpler.predict(seq.X,lengths=seq.lengths)
        other_ids=pd.Series([f"E{j+1:02d}" for j in np.argsort(alt)[path]],name="eight_state")
        cross=pd.crosstab(states.state_viterbi,other_ids)
        cross.to_csv(out/"crosswalk_12_to_8_counts.csv")
    print(stats[["steps","fires","largest_fire_share","restart_jaccard","p_stay","next_extreme"]].round(3))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    with threadpool_limits(1):
        stability(read_years(DEV),args.out,args.jobs)

