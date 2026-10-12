"""Download NOAA subsets and build annual September precursor features.

Run from any directory: PYTHONPATH=.deps python3 Task2/build_weather_data.py
Only downloads public NOAA data. Original Task1 files are never modified.
"""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
RAW.mkdir(parents=True, exist_ok=True)
YEARS = range(1982, 2026)
# Environmental subregions, NOT definitions of Florida landfall.
REGIONS = {
    'gulf': (20, 30, 262, 279),
    'caribbean': (10, 22, 272, 300),
    'florida': (24, 30, 276, 282),
}
BASE = 'https://psl.noaa.gov/thredds/ncss/grid/Datasets/'


def ncss(dataset, variable, start, end, level=None, stride=1):
    params = dict(var=variable, north=30, south=10, west=262, east=300,
                  disableProjSubset='on', horizStride=1, time_start=start,
                  time_end=end, timeStride=stride, accept='netcdf')
    if level is not None:
        params['vertCoord'] = level
    return BASE + dataset + '?' + urlencode(params)


def jobs():
    result = []
    for year in YEARS:
        result.append((f'oisst_september_{year}.nc', ncss(
            f'noaa.oisst.v2.highres/sst.day.mean.{year}.nc', 'sst',
            f'{year}-09-01T00:00:00Z', f'{year}-09-30T00:00:00Z')))
    for var, level, folder in [('uwnd', 200, 'pressure'), ('uwnd', 850, 'pressure'),
                               ('vwnd', 200, 'pressure'), ('vwnd', 850, 'pressure'),
                               ('rhum', 600, 'pressure'), ('slp', None, 'surface')]:
        name = f'ncep_{var}_{level or "surface"}_september.nc'
        result.append((name, ncss(f'ncep.reanalysis/Monthlies/{folder}/{var}.mon.mean.nc',
            var, '1982-09-01T00:00:00Z', '2025-09-01T00:00:00Z', level, 12)))
    result.append(('nino34_anomaly.txt', 'https://psl.noaa.gov/data/correlation/nina34.anom.data'))
    return result


def download(job):
    name, url = job
    path = RAW / name
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.part')
        subprocess.run(['curl', '-sS', '--fail', '--retry', '2', '--connect-timeout', '20',
                        '--max-time', '180', '-o', str(temp), url], check=True)
        temp.replace(path)
        print('Downloaded', name, flush=True)
    return dict(file=str(path.relative_to(ROOT)), url=url, bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def area_mean(field, region):
    south, north, west, east = REGIONS[region]
    f = field.where((field.lat >= south) & (field.lat <= north) &
                    (field.lon >= west) & (field.lon <= east), drop=True)
    # SST ignores land fill values. Atmospheric boxes include land and ocean.
    return f.weighted(np.cos(np.deg2rad(f.lat))).mean(('lat', 'lon'))


def open_field(name, variable):
    with xr.open_dataset(RAW / name) as ds:
        da = ds[variable].squeeze(drop=True).load()
    return da.sel(time=da.time.dt.month == 9)


def build():
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(download, jobs()))
    (ROOT / 'data' / 'source_manifest.json').write_text(json.dumps(dict(
        accessed_utc=datetime.now(timezone.utc).isoformat(), sources=manifest), indent=2))
    weather = pd.DataFrame(index=pd.Index(YEARS, name='year'))
    for year in YEARS:
        sst = open_field(f'oisst_september_{year}.nc', 'sst')
        assert sst.sizes['time'] == 30 and (sst.time.dt.year == year).all()
        assert float(sst.min()) > -3 and float(sst.max()) < 45
        for region in REGIONS:
            weather.loc[year, f'sst_{region}_c'] = float(area_mean(sst, region).mean('time'))
    u200 = open_field('ncep_uwnd_200_september.nc', 'uwnd')
    u850 = open_field('ncep_uwnd_850_september.nc', 'uwnd')
    v200 = open_field('ncep_vwnd_200_september.nc', 'vwnd')
    v850 = open_field('ncep_vwnd_850_september.nc', 'vwnd')
    rh = open_field('ncep_rhum_600_september.nc', 'rhum')
    slp = open_field('ncep_slp_surface_september.nc', 'slp')
    if slp.attrs['units'].lower() in ['pascals', 'pa']:
        slp_hpa = slp / 100
    elif slp.attrs['units'].lower() in ['millibars', 'millibar', 'hpa', 'mb']:
        slp_hpa = slp
    else:
        raise ValueError(f'Unrecognized pressure units: {slp.attrs}')
    # Magnitude of MONTHLY-MEAN vector difference at each grid cell, then area mean.
    # This is a background-shear proxy, NOT the mean of daily shear magnitudes.
    shear = np.hypot(u200 - u850, v200 - v850)
    for var, field in [('shear', shear), ('rh600', rh), ('slp', slp_hpa)]:
        unit = dict(shear='ms', rh600='pct', slp='hpa')[var]
        assert list(field.time.dt.year.values) == list(YEARS)
        for region in REGIONS:
            weather[f'{var}_{region}_{unit}'] = area_mean(field, region).values
    lines = (RAW / 'nino34_anomaly.txt').read_text().splitlines()
    nino = {}
    for line in lines:
        bits = line.split()
        if len(bits) == 13 and bits[0].isdigit():
            value = float(bits[9])
            if value > -90:
                nino[int(bits[0])] = value
    weather['nino34_c'] = pd.Series(nino)
    assert weather.shape == (44, 13)
    assert np.isfinite(weather.to_numpy()).all(), 'Missing/nonfinite data; do not silently impute.'
    assert weather.filter(like='rh600').min().min() >= 0
    assert weather.filter(like='rh600').max().max() <= 100
    assert weather.filter(like='slp').min().min() > 950
    assert weather.filter(like='slp').max().max() < 1050
    weather.to_csv(ROOT / 'data' / 'weather_features_september.csv')
    # Outcome counts are for later checks only; NEVER enter PCA.
    counts_path = ROOT.parent / 'Task1' / 'storm_year_table.csv'
    if counts_path.exists():
        counts = pd.read_csv(counts_path).set_index('year')
        weather.join(counts, validate='one_to_one').to_csv(ROOT / 'data' / 'weather_with_task1_counts.csv')
    else:
        print('Task1 count table absent; weather matrix is complete, optional outcome join skipped.')
    dictionary = []
    for col in weather:
        region = next((r for r in REGIONS if f'_{r}_' in col), 'equatorial_pacific')
        dictionary.append(dict(variable=col, region=region,
            bounds_lat_lon=REGIONS.get(region, '5S–5N, 170W–120W'),
            period='September, same year; before Oct 10 issue date',
            source='NOAA OISST' if col.startswith('sst') else
                   'NOAA PSL Niño3.4 (actual version and baseline in raw text)' if col=='nino34_c'
                   else 'NCEP/NCAR Reanalysis 1 monthly means'))
    (ROOT / 'data' / 'variable_dictionary.json').write_text(json.dumps(dictionary, indent=2))
    print(weather.round(3).to_string(), flush=True)
    print('Saved 44 years × 13 observed precursor variables. No 2026 values fitted.')


if __name__ == '__main__':
    build()
