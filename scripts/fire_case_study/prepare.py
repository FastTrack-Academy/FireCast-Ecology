"""Compute the figures' evidence from the full BDC grids. Uses the project environment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from shapely.geometry import shape
from shapely import make_valid, union_all
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUT = ROOT / 'docs/fire-case-study'
OUT.mkdir(exist_ok=True)
CACHE = OUT / '.cache'
CACHE.mkdir(exist_ok=True)
FID = 'NBAC-2023-677'
KEY = ['fire_id','season','step']
t = pd.read_parquet(DATA/'processed/alberta_12h_hmm_ready_2020_2026.parquet')
w = pd.read_parquet(ROOT/'docs/phase12-audit/weather_hour_ending.parquet')
t = t.drop(columns=w.columns.difference(KEY)).merge(w,on=KEY,validate='1:1',how='left').sort_values(KEY)
g = t[t.fire_id==FID].reset_index(drop=True).copy()
s = pd.read_parquet(DATA/'spine/alberta-12h-2020-2026/alberta-2023-12h.parquet',filters=[('fire_id','=',FID)]).sort_values('step')
assert g.step.tolist()==s.step.tolist()==list(range(31))
dims = int(s.grid_height.iloc[0]),int(s.grid_width.iloc[0])
arr = np.full(dims,-1,dtype='int16')
for r in s.itertuples():
    assert np.all(arr.flat[r.label_new_cells]<0)
    arr.flat[r.label_new_cells]=r.step
z = {}
for name in ['terrain','landcover','landsat','biodiversity']:
    with np.load(DATA/f'interim/{name}_grids/{FID}.npz') as pack:
        for k,v in pack.items():
            assert v.shape==dims
            z[k]=v
mask = arr>=0
assert mask.sum()==23057 and np.isfinite(z['dnbr'][mask]).all()
assert (z['caribou_mask'][mask]==z['sara_crithab_mask'][mask]).all()
np.testing.assert_allclose(np.bincount(arr[mask])*.81,g.delta_area_ha)
local = g.step_start_utc.dt.tz_convert('America/Edmonton')
g['start_mdt']=local.map(lambda x:x.isoformat())
g['end_mdt']=g.step_end_utc.dt.tz_convert('America/Edmonton').map(lambda x:x.isoformat())
g['label']=[d.strftime('%b ')+str(d.day)+(' · 06–18' if d.hour==6 else ' · 18–06') for d in local]
for i in range(len(g)):
    m=arr==i
    y=z['recovery_ratio_y2'][m]
    g.loc[i,'range_ha']=.81*z['caribou_mask'][m].sum()
    g.loc[i,'eligible_y2_cells']=np.isfinite(y).sum()
    if m.any():
        g.loc[i,'new_cell_elevation_m']=np.mean(z['dem'][m])
        g.loc[i,'new_cell_slope_deg']=np.mean(z['slope_deg'][m])
        g.loc[i,'conifer_pct']=100*np.mean(z['landcover'][m]==1)
        g.loc[i,'severity_ge_044_pct']=100*np.mean(z['dnbr'][m]>=.44)
        g.loc[i,'median_recovery_y2_pct']=100*np.nanmedian(y)
cols=KEY+['step_start_utc','start_mdt','end_mdt','label','delta_area_ha','area_ha','hotspot_count','temperature_2m_max','vpd_max','wind_gusts_10m_max','precipitation_sum','precip_prev_7d','new_cell_elevation_m','new_cell_slope_deg','range_ha','conifer_pct','severity_ge_044_pct','eligible_y2_cells','median_recovery_y2_pct']
g[cols].to_csv(OUT/'event-intervals.csv',index=False,encoding='utf-8-sig',float_format='%.5f')
print(g.loc[[2,20,26],cols].T.to_string())

# Keep only the pre-2024 development years for this exploratory diagnostic.
records=[]
for fid, part in t[t.season<=2023].groupby('fire_id'):
    n=len(part)
    if n<12: continue
    high=(part.delta_area_ha>part.delta_area_ha.quantile(.75)).to_numpy()
    h=int(high.sum())
    pairs=high[:-1] & high[1:]
    records.append(dict(fire_id=fid,steps=n,threshold_ha=part.delta_area_ha.quantile(.75),
        above=h,eligible_starts=int(high[:-1].sum()),both=int(pairs.sum()),
        shuffled_starts=h*(n-1)/n,shuffled_both=h*(h-1)/n,
        sequence=''.join('1' if a else '0' for a in high)))
d=pd.DataFrame(records)
d.to_csv(OUT/'sequence-check.csv',index=False)
print(d.sum(numeric_only=True))
for n in [12,20,30]:
    sub=d[d.steps>=n]
    mat=sub[['both','eligible_starts','shuffled_both','shuffled_starts']].to_numpy()
    def rates(m):
        obs=m[...,0]/m[...,1]
        base=m[...,2]/m[...,3]
        return np.stack([obs,base,obs-base],axis=-1)
    draws=np.random.default_rng(2026).integers(len(sub),size=(10000,len(sub)))
    print(n,len(sub),rates(mat.sum(0)),np.percentile(rates(mat[draws].sum(1)),[2.5,97.5],axis=0))
print('selected sequence',d[d.fire_id==FID])
print('cell metrics',np.mean(z['dnbr'][mask]>=.44), np.isfinite(z['recovery_ratio_y2'][mask]).sum(),
      z['caribou_mask'][mask].sum(),np.nanmedian(z['recovery_ratio_y2'][mask]))
# An overview of Alberta from the same source polygons used for natural regions.
regions=json.loads((DATA/'raw/biodiversity_gis/alberta_natural_subregions.geojson').read_bytes())
polys=[make_valid(shape(a['geometry']).simplify(.012)) for a in regions['features']]
geom=union_all(polys).simplify(.035)
outline=max(geom.geoms,key=lambda a:a.area) if hasattr(geom,'geoms') else geom
proj=Transformer.from_crs(4326,'ESRI:102001',always_xy=True)
px,py=proj.transform(*outline.exterior.xy)
center=[s.grid_west_m.iloc[0]+dims[1]*45,s.grid_north_m.iloc[0]-dims[0]*45]
print('locator',min(px),max(px),min(py),max(py),center)
# Smooth DEM only for display tint. Data summaries use the unmodified grid.
np.savez_compressed(CACHE/'maps.npz',arrival=arr,dem=z['dem'],shade=z['hillshade'],
             elev=gaussian_filter(z['dem'],1.1),cover=z['landcover'],caribou=z['caribou_mask'],
             severity=z['dnbr'],rec=z['recovery_ratio_y2'],line=np.array([px,py]),center=center)

