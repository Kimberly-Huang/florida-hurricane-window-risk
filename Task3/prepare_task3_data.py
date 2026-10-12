"""Build observed 2026 inputs and exact-window storm exposure tables.

Uses the same September/region definitions as Task2. No future-window weather.
Atmospheric features stay missing because the R1 stream stopped in March 2026.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw'
OUT = ROOT / 'outputs'
REGIONS = {'gulf': (20,30,262,279), 'caribbean': (10,22,272,300), 'florida': (24,30,276,282)}
SOURCES = {
    'oisst_2026_september.ascii': 'https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.day.mean.2026.nc.ascii?sst%5B243:1:272%5D%5B400:1:479%5D%5B1048:1:1199%5D',
    'oisst_2026_metadata.das': 'https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.day.mean.2026.nc.das',
    'nino34_20261012.txt': 'https://psl.noaa.gov/data/correlation/nina34.anom.data',
    'r1_2026_daily_inventory.dds': 'https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.dailyavgs/pressure/uwnd.2026.nc.dds',
    'r1_monthly_inventory.dds': 'https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/Monthlies/pressure/uwnd.mon.mean.nc.dds',
    'noaa_data_notices.html': 'https://psl.noaa.gov/data/notices/',
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    records=[]
    for name, url in SOURCES.items():
        p=RAW/name
        if not p.exists():
            if name not in ['oisst_2026_september.ascii','oisst_2026_metadata.das','nino34_20261012.txt']:
                records.append(dict(file=None,url=url,status='optional metadata not cached; see data_access_audit.json for access outcomes'))
                continue
            part=p.with_suffix(p.suffix+'.part')
            subprocess.run(['curl','-sS','--fail','--max-time','120','--retry','2','-o',str(part),url],check=True)
            part.replace(p)
        records.append(dict(file=str(p.relative_to(ROOT)),url=url,bytes=p.stat().st_size,
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (ROOT/'data/source_manifest.json').write_text(json.dumps(dict(
        accessed_utc=datetime.now(timezone.utc).isoformat(),issue_date='2026-10-12',sources=records),indent=2))


def current_weather():
    text=(RAW/'oisst_2026_september.ascii').read_text()
    def coordinate(name):
        m=re.search(r'sst\.'+name+r'\[\d+\]\s*\n([^\n]+)',text)
        assert m, name
        return np.fromstring(m.group(1),sep=',')
    lat,lon,times=(coordinate(k) for k in ('lat','lon','time'))
    dates=pd.Timestamp('1800-01-01')+pd.to_timedelta(times,unit='D')
    assert list(dates)==list(pd.date_range('2026-09-01','2026-09-30'))
    assert 'days since 1800-01-01' in (RAW/'oisst_2026_metadata.das').read_text()
    grid=np.full((30,len(lat),len(lon)),np.nan)
    seen=set()
    for row in text.splitlines():
        match=re.match(r'\[(\d+)\]\[(\d+)\],\s*(.*)',row)
        if not match:
            continue
        i,j=int(match[1]),int(match[2])
        values=np.fromstring(match[3],sep=',')
        assert len(values)==len(lon) and (i,j) not in seen
        seen.add((i,j)); grid[i,j]=values
    assert len(seen)==30*80
    grid[grid < -1e10]=np.nan
    assert np.nanmin(grid)>-3 and np.nanmax(grid)<45
    historical=pd.read_csv(ROOT.parent/'Task2/data/weather_features_september.csv',index_col='year')
    current=pd.Series(np.nan,index=historical.columns,name=2026)
    for region,(south,north,west,east) in REGIONS.items():
        a=(lat>=south)&(lat<=north); b=(lon>=west)&(lon<=east)
        block=grid[:,a][:,:,b]; weights=np.cos(np.deg2rad(lat[a]))[None,:,None]
        daily=np.nansum(block*weights,axis=(1,2))/np.sum(np.isfinite(block)*weights,axis=(1,2))
        assert len(daily)==30 and np.isfinite(daily).all()
        current[f'sst_{region}_c']=daily.mean()
    lines=(RAW/'nino34_20261012.txt').read_text().splitlines()
    nino={int(s[0]):float(s[9]) for line in lines if len(s:=line.split())==13 and s[0].isdigit()}
    assert nino[2026]>-90
    current['nino34_c']=nino[2026]
    # A source revision must be reviewed rather than silently mixed with Task2.
    for year in historical.index:
        assert np.isclose(nino[year],historical.loc[year,'nino34_c']), f'ENSO revision in {year}'
    current.to_frame().T.rename_axis('year').to_csv(ROOT/'data/current_weather_observed.csv')
    status=pd.DataFrame({'observed_value':current,'status':np.where(current.notna(),'observed September 2026','missing; R1 discontinued; marginalize')})
    status['historical_min']=historical.min(); status['historical_max']=historical.max()
    status['outside_historical_range']=current.notna()&((current<historical.min())|(current>historical.max()))
    status.to_csv(ROOT/'outputs/current_input_audit.csv',index_label='variable')
    return current


def storm_tables():
    path=ROOT.parent/'Task2/data/raw/hurdat2-1851-2025-092326.txt'
    rows=[]
    for line in path.read_text().splitlines():
        p=[s.strip() for s in line.split(',')]
        if p[0].startswith('AL'):
            sid,name=p[:2]; continue
        rows.append(dict(storm_id=sid,name=name,datetime=pd.to_datetime(p[0]+p[1],format='%Y%m%d%H%M',utc=True),
            record_id=p[2],status=p[3],lat=float(p[4][:-1])*(1 if p[4][-1]=='N' else -1),
            lon=float(p[5][:-1])*(-1 if p[5][-1]=='W' else 1),wind_kt=int(p[6])))
    df=pd.DataFrame(rows); df['year']=df.datetime.dt.year
    md=df.datetime.dt.month*100+df.datetime.dt.day
    win=md.between(1026,1110)
    regional=df[win&df.lat.between(8,32)&df.lon.between(-98,-60)&df.status.isin(['TD','TS','HU','SD','SS'])]
    storms=regional.groupby(['year','storm_id','name']).wind_kt.max().rename('regional_window_max_wind_kt').reset_index()
    land=df[win&df.record_id.eq('L')&df.status.eq('HU')&df.wind_kt.ge(113)&
            df.lat.between(24.4,30.75)&df.lon.between(-87.6,-79.9)]
    # An enlarged rectangle also has zero candidates: the current zero finding
    # does not hinge on the exact edges of the Task1 Florida box.
    expanded=df[win&df.record_id.eq('L')&df.wind_kt.ge(113)&df.lat.between(24,32)&df.lon.between(-88,-79)]
    assert len(expanded)==0, 'Audit strong-landfall geography before fitting.'
    assert len(land)==0
    storms['florida_cat4plus_landfall']=storms.storm_id.isin(land.storm_id).astype(int)
    storms.to_csv(ROOT/'data/regional_storm_exposures.csv',index=False)
    counts=storms.groupby('year').agg(n_storms=('storm_id','size'),n_target_storms=('florida_cat4plus_landfall','sum'))
    counts=counts.reindex(range(1851,2026),fill_value=0)
    counts['target_event']=(counts.n_target_storms>0).astype(int)
    reference=pd.read_csv(ROOT.parent/'Task1/storm_year_table.csv',index_col='year')
    assert np.array_equal(counts.n_storms,reference.n_storms)
    counts.to_csv(ROOT/'data/annual_event_counts.csv')
    pd.DataFrame([dict(start_year=s,end_year=2025,years=2026-s,
        regional_storms=int(counts.loc[s:].n_storms.sum()),target_storms=int(counts.loc[s:].n_target_storms.sum()))
        for s in [1851,1966,1982]]).to_csv(ROOT/'outputs/event_calibration_audit.csv',index=False)
    return counts


if __name__=='__main__':
    download()
    print(current_weather().to_string())
    print(storm_tables().tail())
