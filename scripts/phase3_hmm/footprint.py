"""Retrospective allocation of arrivals to whole-fire states. No ecology outcomes are read."""
import numpy as np
import pandas as pd

from .data import DEV, TEST, OUT, KEY, need, read_years
from .evaluate import verify_release


def allocation(states,steps):
    """Long table of probability-weighted and hard allocations using the exact 90 m cell counts."""
    data=states.merge(steps[KEY+["n_new_cells"]],on=KEY,how="outer",validate="1:1",indicator=True)
    need(data._merge.eq("both").all(),"State/arrival join is incomplete")
    names=[col[len("smoothed_"):] for col in states if col.startswith("smoothed_")]
    p=data[["smoothed_"+k for k in names]].to_numpy()
    need(np.allclose(p.sum(axis=1),1,atol=1e-7),"Incomplete posterior mass")
    keys=["partition","season","fire_id","provisional"]
    rows=[]
    for j,state in enumerate(names):
        assigned=(data.state_viterbi==state).astype(int)
        counts=data[keys].assign(state=state,path_steps=assigned,
            path_area_ha=assigned*data.n_new_cells*.81,expected_steps=p[:,j],
            expected_area_ha=p[:,j]*data.n_new_cells*.81)
        rows.append(counts.groupby(keys+["state"],as_index=False).sum())
    fire=pd.concat(rows,ignore_index=True)
    totals=fire.groupby(keys).agg(hard=("path_area_ha","sum"),soft=("expected_area_ha","sum"))
    need(np.allclose(totals.hard,totals.soft),"Allocation lost area")
    need(np.isclose(fire.path_area_ha.sum(),steps.n_new_cells.sum()*.81),"Incorrect total area")
    need(np.isclose(fire.expected_steps.sum(),len(states)),"Incorrect step allocation")
    table=fire.groupby(["partition","state"],as_index=False)[["path_steps","path_area_ha",
           "expected_steps","expected_area_ha"]].sum()
    for name in ("expected_steps","expected_area_ha","path_steps","path_area_ha"):
        table[name+"_fraction"]=table[name]/table.groupby("partition")[name].transform("sum")
        fire[name+"_fraction"]=fire[name]/fire.groupby(keys)[name].transform("sum")
    return fire.sort_values(keys+["state"]).reset_index(drop=True),table


def attach_probabilities(sample,states):
    """Keep fields for the top training growth state distinct from next-interval event risk."""
    highest=sorted(s[len("smoothed_"):] for s in states if s.startswith("smoothed_"))[-1]
    columns=["smoothed_"+highest,"filtered_"+highest]
    lookup=sample[KEY+["row","col","partition","state_viterbi","state_filtered"]].merge(
        states[KEY+["partition"]+columns],on=KEY+["partition"],how="left",validate="m:1")
    need(lookup[columns].notna().all().all() and len(lookup)==len(sample),"Unmatched sample")
    return lookup


def main():
    verify_release()
    states=pd.read_parquet(OUT/"states_12h.parquet")
    steps=pd.concat([read_years(DEV),read_years(TEST)],ignore_index=True)
    fire,summary=allocation(states,steps)
    fire.to_csv(OUT/"area_by_fire_state.csv",index=False)
    summary.to_csv(OUT/"area_by_state.csv",index=False)
    linked=attach_probabilities(pd.read_parquet(OUT/"pixel_state_keys.parquet"),states)
    linked.to_parquet(OUT/"pixel_growth_state.parquet",index=False)
    print(summary[summary.state.isin(["S07","S08","S11","S12"])].round(4).to_string(index=False))
    print(f"{len(fire)} fire-state records and {len(linked)} linked sample rows")


if __name__=="__main__":
    main()

