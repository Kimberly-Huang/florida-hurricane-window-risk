"""Reproduce Task1 counts from its exact HURDAT2 release without changing Task1."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent


def mann_kendall(values):
    x = np.asarray(values)
    n = len(x)
    S = sum(np.sign(x[i+1:] - x[i]).sum() for i in range(n-1))
    _, t = np.unique(x, return_counts=True)
    variance = (n*(n-1)*(2*n+5) - np.sum(t*(t-1)*(2*t+5)))/18
    z = (S-np.sign(S))/np.sqrt(variance) if S else 0
    return float(2*norm.sf(abs(z)))


def audit():
    path = ROOT/'data/raw/hurdat2-1851-2025-092326.txt'
    rows = []
    for line in path.read_text().splitlines():
        p = [s.strip() for s in line.split(',')]
        if p[0].startswith('AL'):
            sid, name = p[:2]
            continue
        rows.append(dict(storm_id=sid,name=name,datetime=pd.to_datetime(p[0]+p[1],format='%Y%m%d%H%M'),
            record_id=p[2],status=p[3],lat=float(p[4][:-1])*(1 if p[4][-1]=='N' else -1),
            lon=float(p[5][:-1])*(-1 if p[5][-1]=='W' else 1),wind_kt=int(p[6])))
    df = pd.DataFrame(rows)
    md = df.datetime.dt.month*100+df.datetime.dt.day
    window = md.between(1026,1110)
    pts = df[window & df.lat.between(8,32) & df.lon.between(-98,-60)
             & df.status.isin(['TD','TS','HU','SD','SS'])].copy()
    pts['year'] = pts.datetime.dt.year
    s = pts.groupby(['year','storm_id']).wind_kt.max().reset_index()
    actual = s.groupby('year').agg(n_storms=('storm_id','size'),
        n_hurricanes=('wind_kt',lambda x:(x>=64).sum()),n_major=('wind_kt',lambda x:(x>=96).sum()))
    actual = actual.reindex(range(1851,2026),fill_value=0)
    expected = pd.read_csv(ROOT.parent/'Task1/storm_year_table.csv').set_index('year')
    pd.testing.assert_frame_equal(actual, expected,check_dtype=False)
    expected_storms=pd.read_csv(ROOT.parent/'Task1/task1_storm_list.csv')
    assert set(s.storm_id)==set(expected_storms.storm_id)
    assert (s.set_index('storm_id').wind_kt.sort_index()==expected_storms.set_index('storm_id').max_wind_kt.sort_index()).all()
    land = df[window & df.record_id.eq('L') & df.lat.between(24.4,30.75)&df.lon.between(-87.6,-79.9)].copy()
    land.to_csv(ROOT/'outputs/task1_florida_box_landfalls.csv',index=False)
    trends=[]
    for start in [1851,1966,1982]:
        d=actual.loc[start:]
        m=sm.GLM(d.n_storms,sm.add_constant((d.index-start)/10),family=sm.families.Poisson()).fit()
        trends.append(dict(start=start,end=2025,years=len(d),storms=int(d.n_storms.sum()),
            mk_p=mann_kendall(d.n_storms),poisson_p=float(m.pvalues.iloc[1]),
            poisson_change_per_decade_pct=float(np.expm1(m.params.iloc[1])*100),
            pearson_dispersion=float(m.pearson_chi2/m.df_resid)))
    pd.DataFrame(trends).to_csv(ROOT/'outputs/task1_trend_audit.csv',index=False)
    summary=dict(raw_url='https://www.nhc.noaa.gov/data/hurdat/'+path.name,
        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        track_points=len(pts),storms=len(s),csv_counts_reproduced=True,
        regional_hurricanes=int((s.wind_kt>=64).sum()),regional_major=int((s.wind_kt>=96).sum()),
        regional_cat4plus=int((s.wind_kt>=113).sum()),
        florida_box_landfall_records=len(land),florida_box_unique_storms=land.storm_id.nunique(),
        florida_box_cat4plus_records=int((land.wind_kt>=113).sum()),
        caveat='Florida box is an approximate geographical filter, not a fully audited coastline definition.',trends=trends)
    (ROOT/'outputs/task1_audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    audit()
