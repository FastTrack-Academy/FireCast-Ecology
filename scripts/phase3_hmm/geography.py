"""Spatial audit only. No coordinates, ecological attributes or outcomes are fit."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, KEY, DEV, TEST, digest, need

SPINE=ROOT/"data/spine/alberta-12h-2020-2026"
PIXELS=ROOT/"data/processed/alberta_90m_pixel_sample_2020_2026.parquet"
COLS=KEY+["grid_crs","cell_size_m","grid_west_m","grid_north_m",
          "grid_width","grid_height","label_new_cells"]


def spine_file(year):
    return SPINE/f"alberta-{year}-12h.parquet"


def locations(frame):
    """Yield unique global cell codes per fire from zero-based, row-major indices."""
    for season,annual in frame.groupby("season",sort=True):
        grids=pd.read_parquet(spine_file(season),columns=COLS)
        rows=annual[KEY+["n_new_cells"]].merge(grids,how="outer",on=KEY,validate="1:1",indicator=True)
        need(rows._merge.eq("both").all(),"Bad grid key join")
        need(rows.grid_crs.eq("ESRI:102001").all() and rows.cell_size_m.eq(90).all(),"Unexpected grid")
        need(rows.grid_west_m.mod(90).eq(0).all() and rows.grid_north_m.mod(90).eq(0).all(),"Grid offsets")
        need(rows.label_new_cells.map(len).eq(rows.n_new_cells).all(),"Arrival counts do not agree")
        for fid,group in rows.groupby("fire_id",sort=False):
            georef=group[["grid_west_m","grid_north_m","grid_width","grid_height"]].drop_duplicates()
            need(len(georef)==1,"Grid changed within a fire")
            west,north,width,height=map(int,georef.iloc[0])
            indices=np.concatenate(group.label_new_cells.to_list()).astype(np.int64)
            need((indices>=0).all() and (indices<width*height).all(),"Invalid arrival cell")
            row,col=np.divmod(indices,width)
            east=west//90+col
            need((np.abs(east)<500000).all(),"Easting overflow")
            cells=np.unique((north//90-row)*1_000_000+east)
            need(len(cells)==len(indices),"A cell arrived twice in one fire")
            yield int(season),fid,cells


def overlap_annual(train,test):
    """Exclude any fire with at least one exact cell in the dev footprint for a sensitivity score."""
    need(set(train.season)==set(DEV) and set(test.season)==set(TEST),"Bad spatial partition")
    all_train=np.unique(np.concatenate([v for _,_,v in locations(train)]))
    result=[]
    for season,fid,cells in locations(test):
        pos=np.searchsorted(all_train,cells)
        shared=int((all_train[np.minimum(pos,len(all_train)-1)]==cells).sum())
        result.append(dict(season=season,fire_id=fid,arrival_cells=len(cells),
                           overlap_train_cells=shared,overlap_fraction=shared/max(1,len(cells)),
                           spatially_disjoint=shared==0))
    return pd.DataFrame(result)


def sample_link(states):
    """A key-only bridge for future retrospective research. No ecological outcome is read."""
    coords=pd.read_parquet(PIXELS,columns=KEY+["row","col"])
    need(not coords.duplicated(["fire_id","row","col"]).any(),"Repeated sampled cell")
    cols=KEY+["partition","state_viterbi","state_filtered","p_max_filtered","p_max_smoothed"]
    lookup=coords.merge(states[cols],how="left",on=KEY,validate="m:1",indicator=True)
    need(lookup._merge.eq("both").all(),"A pixel has no matching state")
    need(lookup.partition.eq("train").eq(lookup.season.isin(DEV)).all(),"Bad partition label")
    return lookup.drop(columns="_merge")


def input_hashes():
    return {f.name:digest(f) for f in [PIXELS]+[spine_file(y) for y in DEV+TEST]}

