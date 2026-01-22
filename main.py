# %%
import os
import time
import datetime
import requests
from pathlib import Path
from urllib.parse import urljoin
import logging
import pandas as pd
import pickle
import numpy as np
import re
from spacepy import pycdf
import matplotlib.pyplot as plt
from src import download_and_clean_utils as utils

PROJECT_DIR = os.getcwd()
SAVE_DIR = Path(os.path.join(PROJECT_DIR, "ace_data"))
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Project Directory: {PROJECT_DIR}")
print(f"ACE Data Directory: {SAVE_DIR}")

# %%
# reference: SWMF IMF.dat: https://nomads.ncep.noaa.gov/pub/data/nccf/com/swmf/prod/
# '''SW parameters: https://services.swpc.noaa.gov/text/ace-swepam.txt'''

MAX_RETENTION_MINUTES = 60 * 24 * 7

time_UTC_now = datetime.datetime.now(datetime.timezone.utc)
sw_url = "https://services.swpc.noaa.gov/text/ace-swepam.txt"
IMF_url = "https://services.swpc.noaa.gov/text/ace-magnetometer.txt"
ace_orbit_url = "https://spdf.gsfc.nasa.gov/pub/data/ace/orbit/level_2_cdaweb/def_or/1997/ac_or_def_19970826_v01.cdf"
solar_radio_flux_url = "https://services.swpc.noaa.gov/text/solar_radio_flux.txt"

# %%
sw_filename = SAVE_DIR / 'sw_raw' / 'solarwind/' / f"sw_data.txt"
IMF_filename = SAVE_DIR / 'sw_raw' / 'IMF/' / f"IMF_data.txt"
solar_radio_flux_filename = SAVE_DIR / 'sw_raw/' / 'solar_radio_flux/' / f"solar_radio_flux.txt"


sw_filename.parent.mkdir(parents=True, exist_ok=True)
IMF_filename.parent.mkdir(parents=True, exist_ok=True)
solar_radio_flux_filename.parent.mkdir(parents=True, exist_ok=True)
os.makedirs(SAVE_DIR / 'ace_input/', exist_ok=True)
os.makedirs(SAVE_DIR / 'sw_raw' / 'ACE_orbit/', exist_ok=True)

sw_filename.touch(exist_ok=True)
IMF_filename.touch(exist_ok=True)
solar_radio_flux_filename.touch(exist_ok=True)

# %%
ACE_orbit_filename = SAVE_DIR / 'sw_raw' / 'ACE_orbit/' / f"ACE_orbit.cdf"
ACE_orbit_df = SAVE_DIR / 'sw_raw' / 'ACE_orbit' / f"ACE_orbit.pkl"

utils.download_input(ace_orbit_url, ACE_orbit_filename)

ace_df = utils.clean_ace_orbit(ACE_orbit_filename)
if not ACE_orbit_df.exists():
    ace_df.to_pickle(ACE_orbit_df)
else:
    ace_df_existing = pd.read_pickle(ACE_orbit_df)
    ace_df_existing = pd.concat([ace_df_existing, ace_df], axis=0)
    ace_df_existing = ace_df_existing.drop_duplicates(keep='first')
    ace_df_existing.to_pickle(ACE_orbit_df)


# %%
F107_df = SAVE_DIR / 'sw_raw' / 'solar_radio_flux/' / f"f107_df.pkl"

utils.download_input(solar_radio_flux_url, solar_radio_flux_filename)

solar_radio_flux_df = utils.clean_solar_radio_flux(solar_radio_flux_filename)

if not F107_df.exists():
    solar_radio_flux_df.to_pickle(F107_df)
else:
    f107_df_existing = pd.read_pickle(F107_df)
    intersection_index = f107_df_existing.index.intersection(solar_radio_flux_df.index)
    f107_df_existing = pd.concat([f107_df_existing.drop(intersection_index), solar_radio_flux_df], axis=0)
    f107_df_existing.to_pickle(F107_df)


# %%
Input_df = SAVE_DIR / 'ace_input' / f"input.pkl"
Input_parquet = SAVE_DIR / 'ace_input' / f"input.parquet.gzip"

utils.download_input(sw_url, sw_filename)
utils.download_input(IMF_url, IMF_filename)


# %%

SW_df_raw = utils.clean_sw(sw_filename).sort_index(ascending=True)

# Missing data imputation using rolling median 15-min window -----
window = "15T"
SW_df_imputed = SW_df_raw.copy()
num_cols = SW_df_imputed.select_dtypes(include=[np.number]).columns
for col in num_cols:
    rolling_med = SW_df_imputed[col].rolling(window=window, center=True,
                                             min_periods=1).median()
    SW_df_imputed[col] = SW_df_imputed[col].fillna(rolling_med)
# -----------------------------------------------------------------
Np = utils.limit_growth(SW_df_imputed['Proton Density, n/cc'], 1.3)
T = utils.limit_growth(SW_df_imputed['Temperature, K'], 1.3)
Ux = utils.limit_change(SW_df_imputed['Vx Velocity, km/s, GSE'], [-50,30], Np, [-10,20])
SW_df = pd.DataFrame({
    'Proton Density, n/cc': Np,
    'Vx Velocity, km/s, GSE': Ux,
    'Temperature, K': T},
    index=SW_df_imputed.index
)

IMF_df = utils.clean_IMF(IMF_filename)
f107_df_existing = pd.read_pickle(F107_df)
f107_tomorrow = pd.Series(index=[f107_df_existing.index[-1]+datetime.timedelta(days=1)], data=np.nan, name=f107_df_existing.name)
f107_df_existing = pd.concat([f107_df_existing, f107_tomorrow], axis=0)
f107_df_existing = f107_df_existing.ffill()
ace_df_existing = pd.read_pickle(ACE_orbit_df)


Input_raw = SW_df.join(IMF_df, how='inner').join(f107_df_existing.resample('1T').asfreq().ffill(), how='left').dropna()
Input_raw = Input_raw.sort_index(ascending=True)

Input = utils.ballistic_propagation(ace_df_existing.iloc[-1], Input_raw).astype(np.float32)

input_columns = ['Bx, nT (GSE, GSM)', 
                'By, nT (GSM)', 
                'Bz, nT (GSM)',
                'Vx Velocity, km/s, GSE', 
                'Proton Density, n/cc', 
                'Temperature, K',
                'f10.7_index']

Input = Input[input_columns]


# %%
if not Input_df.exists():
    Input.to_pickle(Input_df)
    Input.to_parquet(Input_parquet, compression='gzip')
else:
    Input_existing = pd.read_pickle(Input_df)
    intersection_index = Input_existing.index.intersection(Input.index)
    Input_existing = pd.concat([Input_existing.drop(intersection_index), Input], axis=0)

    latest_dt = Input_existing.index[-1]
    start_dt = Input_existing.index[0]

    if (latest_dt - start_dt) > datetime.timedelta(minutes=MAX_RETENTION_MINUTES):
        Input_existing = Input_existing.sort_index().drop_duplicates().loc[(latest_dt-datetime.timedelta(minutes=MAX_RETENTION_MINUTES)):latest_dt]

    Input_existing.to_pickle(Input_df)
    Input_existing.to_parquet(Input_parquet, compression='gzip')

# %%