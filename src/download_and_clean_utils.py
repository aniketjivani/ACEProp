
# %%
"""
Download ACE data, perform data cleaning operation (remove unnecessary headers, data imputation etc.) and ballistic propagation.
"""
import requests
import logging
import pandas as pd
import numpy as np
import re
from spacepy import pycdf
from dateutil import parser
from datetime import datetime, timezone
from collections.abc import Iterable


# %%
def limit_change(a, change, a2=None, change2=None):
    """
    Limits the change in the time series `a` so that each element `a[i+1]` is within
    [a[i] - change[0], a[i] + change[1]]. If `change` is a scalar, it is treated as 
    [-abs(change), abs(change)].

    If `a2` and `change2` are provided, the change is further limited by `change2`
    if `a2` is not increasing.

    Parameters:
    - a: 1D NumPy array representing a time series.
    - change: Scalar or 2-element array specifying the allowed change range.
    - a2: (Optional) 1D NumPy array of the same size as `a` for additional constraints.
    - change2: (Optional) Scalar or 2-element array specifying additional constraints.

    Returns:
    - b: 1D NumPy array with changes limited according to the specified constraints.
    """
    a = np.asarray(a)
    
    if a.ndim != 1 or len(a) < 2:
        raise ValueError("Input `a` must be a one-dimensional array with at least two elements.")
    
    if np.isscalar(change):
        changes = np.array([-abs(change), abs(change)])
    elif len(change) == 2:
        changes = np.array([min(change), max(change)])
    else:
        raise ValueError("`change` should be a scalar or a 2-element array.")
    
    if a2 is not None:
        a2 = np.asarray(a2)
        if a2.shape != a.shape:
            raise ValueError("`a2` must have the same shape as `a`.")
        
        if np.isscalar(change2):
            changes2 = np.array([-abs(change2), abs(change2)])
        elif len(change2) == 2:
            changes2 = np.array([min(change2), max(change2)])
        else:
            raise ValueError("`change2` should be a scalar or a 2-element array.")
    
    # Apply the change constraints
    b = a.copy()
    for i in range(1, len(a)):
        if np.isnan(b[i-1]) or np.isnan(b[i]):  # Skip constraints if previous value is NA
            continue
        b[i] = np.clip(b[i], b[i-1] + changes[0], b[i-1] + changes[1])
    
    # If a2 is provided, further limit change based on a2 condition
    if a2 is not None:
        for i in range(1, len(a)):
            if np.isnan(a2[i-1]) or np.isnan(a2[i]) or np.isnan(b[i-1]) or np.isnan(b[i]):
                continue  # Skip if NA is present
            if a2[i] < a2[i-1] * 1.01:  # If a2 is not growing
                b[i] = np.clip(b[i], b[i-1] + changes2[0], b[i-1] + changes2[1])
    return b

def limit_growth(a, factor):
    """
    Limits the growth of a time series `a` so that each consecutive value 
    `a[i+1]` is within the range `[a[i] / factor, a[i] * factor]`, 
    ensuring that `a[i]` and `a[i+1]` have the same sign.

    Parameters:
    - a: 1D NumPy array representing a time series.
    - factor: A number greater than 1, used to limit growth.

    Returns:
    - b: 1D NumPy array with growth limits applied.
    """
    a = np.asarray(a)
    
    if a.ndim != 1 or len(a) < 2:
        raise ValueError("Input `a` must be a one-dimensional array with at least two elements.")
    
    if factor <= 1:
        raise ValueError("`factor` must be greater than 1.")

    # Copy the array to store the modified values
    b = a.copy()

    # Apply growth constraints
    for i in range(1, len(a)):
        if np.isnan(b[i-1]) or np.isnan(b[i]):  # Skip constraints if previous value is NA
            continue
        if b[i-1] > 0 and b[i] > 0:
            b[i] = np.clip(b[i], b[i-1] / factor, b[i-1] * factor)
        elif b[i-1] < 0 and b[i] < 0:
            b[i] = np.clip(b[i], b[i-1] * factor, b[i-1] / factor)
    return b



# %%
def download_input(url, filename):
    try:
        response = requests.get(url, stream=True, timeout=10)
        if response.status_code == 200:
            with open(filename, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
        return True
    except requests.RequestException as e:
        logging.error(f"Request failed: {e}")
        return False

def compute_f107(row):
    if np.isnan(row["Penticton_2000"]):
        if len(row.dropna()) == 0:
            return np.nan
        else:
            return np.nanmean(row)
    else:
        return row["Penticton_2000"]

def clean_solar_radio_flux(solar_radio_flux_filename):
    # Step 1: Load the raw file
    with open(solar_radio_flux_filename, "r") as file:
        lines = file.readlines()

    # Step 2: Find the start of the data section (header line)
    start_index = None
    for i, line in enumerate(lines):
        if re.match(r"\s*Freq", line):  # Handles spaces before "Freq"
            start_index = i
            break

    if start_index is None:
        raise ValueError("Header not found in solar flux file.")
    ## remove headers
    cleanlines = lines[start_index:]
    ## remove empty lines
    cleanlines = [line.strip() for line in cleanlines if line.strip()]
    dates = []
    data_rows = []
    for line in cleanlines:
        if re.match(r"^\d{4} [A-Za-z]{3} \d{1,2}$", line):
            dates.append(line)
        if re.match(r"^2800\b", line):
            data_rows.append(line)
    # Convert data list into structured format
    data_rows = [re.split(r'\s+', line.strip()) for line in data_rows]
    # Define column names based on extracted structure
    columns = ["Freq_MHZ", "Learmonth_0500", "SanVito_1200", "SagHill_1700",
               "Penticton_1700", "Penticton_2000", "Palehua_2300", "Penticton_2300"]
    F107_df = pd.DataFrame(data_rows, columns=columns)
    ## set up the date.
    F107_df.insert(0, "Date", dates)
    F107_df.index = pd.to_datetime(F107_df["Date"], format="%Y %b %d")
    # select the target columns and convert numeric columns to proper types
    numeric_cols = ["Penticton_1700", "Penticton_2000", "Penticton_2300"]
    F107_df = F107_df[numeric_cols]
    F107_df= F107_df.apply(pd.to_numeric, errors="coerce")
    F107_df = F107_df.replace(-1., np.nan)
    F107_df['f10.7_index'] = F107_df.apply(compute_f107, axis=1)
    F107_df = F107_df['f10.7_index'].ffill()
    next_date = F107_df.index[-1] + pd.Timedelta(days=1)
    # day_after_next_date = F107_df.index[-1] + pd.Timedelta(days=2)
    last_value = F107_df.iloc[-1]
    F107_df[next_date] = last_value
    # F107_df[day_after_next_date] = last_value
    return F107_df

def clean_sw(sw_filename):
    # Column names based on the file structure
    column_names = [
        "Year", "Month", "Day", "HHMM", "Modified_Julian_Day", "Seconds_of_Day", "Status",
        'Proton Density, n/cc', 'Vx Velocity, km/s, GSE', 'Temperature, K'
    ]

    # Read the file, skipping comment lines (lines starting with '#')
    df = pd.read_csv(
        sw_filename,
        delim_whitespace=True,
        comment="#",
        names=column_names,
        skiprows=2
    )
    df["Datetime"] = pd.to_datetime(
        df["Year"].astype(str) + "-" +
        df["Month"].astype(str) + "-" +
        df["Day"].astype(str) + " " +
        df["HHMM"].astype(str).str.zfill(4).str[:2] + ":" +
        df["HHMM"].astype(str).str.zfill(4).str[2:],
        format="%Y-%m-%d %H:%M"
    )
    df.index = df["Datetime"]
    # Drop unnecessary columns
    df.drop(columns=["Year", "Month", "Day", "HHMM", "Modified_Julian_Day", "Seconds_of_Day", "Datetime", 'Status'], inplace=True)
    df = df.replace(-9999.9, np.nan)
    df = df.replace(-1.00e+05, np.nan)
    #     df.interpolate(method='time', inplace=True)
    df['Vx Velocity, km/s, GSE'] = df['Vx Velocity, km/s, GSE'] * -1
    return df


def clean_IMF(IMF_filename):
    # Column names based on the file structure
    column_names = [
        "Year", "Month", "Day", "HHMM", "Modified_Julian_Day", "Seconds_of_Day", "Status",
        'Bx, nT (GSE, GSM)', 'By, nT (GSM)', 'Bz, nT (GSM)', 'Bt, nT (GSM)', 'Latitude', 'Longitude'
    ]

    # Read the file, skipping comment lines (lines starting with '#')
    df = pd.read_csv(
        IMF_filename,
        delim_whitespace=True,
        comment="#",
        names=column_names,
        skiprows=2
    )
    df["Datetime"] = pd.to_datetime(
        df["Year"].astype(str) + "-" +
        df["Month"].astype(str) + "-" +
        df["Day"].astype(str) + " " +
        df["HHMM"].astype(str).str.zfill(4).str[:2] + ":" +
        df["HHMM"].astype(str).str.zfill(4).str[2:],
        format="%Y-%m-%d %H:%M"
    )
    df.index = df["Datetime"]
    # Drop unnecessary columns
    df.drop(columns=["Year", "Month", "Day", "HHMM", "Modified_Julian_Day", "Seconds_of_Day", "Datetime",
                     'Status',  'Bt, nT (GSM)', 'Latitude', 'Longitude'], inplace=True)
    df = df.replace(-999.9, np.nan)
#     df.interpolate(method='time', inplace=True)
    return df


def clean_ace_orbit(ACE_orbit_filename):
    data = pycdf.CDF(str(ACE_orbit_filename))
    return pd.DataFrame([data['GSE_POS'][:][-1]], columns=data['label_GSE_POS'][:], index = [data['Epoch'][:][-1]])

def ballistic_propagation(orbit, raw_data):
    Input = raw_data.copy()
    ## Now let's do ballistic progapagation as (x_ACE - 14 RE) / U. 14RE is approximately 90000 km
    travel_time = np.round((orbit['X_GSE'].item() - 90000) / 
                         Input['Vx Velocity, km/s, GSE'].to_numpy() * (-1)).astype("timedelta64[s]")
    # Gabor's serial solution
    # ; Take shock waves into account                                                             
    # for i=1,nPoint-1 do begin
    #                                 ; Set time=-1 for previous entries with longer arrival time                             
    #      index = where(NewTime(0:i-1) gt NewTime(i))
    #      if index(0) ge 0 then NewTime(index) = -1
    # endfor
    ## raw propagation time
    arrivals = Input.index + travel_time
    # Initialize a boolean mask with all True: i.e., initialize to keep all entries.
    valid_mask = pd.Series(True, index=Input.index)
    # Iterate through the timestamps
    for i in range(1, len(arrivals)):
        # Check for any prior timestamps with a longer arrival time
        previous_indices = Input.index[:i][arrivals[:i] > arrivals[i]]
        valid_mask.loc[previous_indices] = False  # Mark them as invalid
    ## filter out the slow solar wind.
    Input = Input.loc[valid_mask]
    ## now set the index to the propgated time, and round the propagted time to the nearest minute.
    Input['propagated_time'] = arrivals[valid_mask].round('T')
    # Keep only the fastest solar wind at each unique arrival time
    Input = Input.sort_values(by=["propagated_time", "Vx Velocity, km/s, GSE"], ascending=[True, True])
    Input = Input.drop_duplicates(subset=["propagated_time"], keep="first")
    Input.index = Input['propagated_time']
    Input = Input.drop(columns = ['propagated_time'])
    return Input


# %% Dst

def parse_html(html_text, year=None, month=None):
    """
    Parses the HTML content to extract relevant information.

    Parameters
    ----------
    html_text : str
        The HTML content to parse.
    year : int, optional
        The year to consider while parsing the HTML content. If not provided, all years are considered.
    month : int, optional
        The month to consider while parsing the HTML content. If not provided, all months are considered.

    Returns
    -------
    dict
        A dictionary containing the parsed information.
    """
    times = []
    data = []
    # remove all of the HTML before the table
    html_data = html_text[html_text.find("Hourly Equatorial Dst Values") :]
    # remove all of the HTML after the table
    html_data = html_data[: html_data.find("<!-- vvvvv S yyyymm_part3.html vvvvv -->")]
    html_lines = html_data.split("\n")
    data_strs = html_lines[5:]
    # loop over days
    for day_str in data_strs:
        # the first element of hourly_data is the day, the rest are the hourly Dst values
        hourly_data = re.findall(r'[-+]?\d+', day_str)
        ## if the data is not complete for a whole day (which is typically the case for real time data):
        if len(hourly_data[1:]) != 24:
            ## if the data is not completely missing for a whole day:
            if len(hourly_data[1:]) != 3:
                for idx, dst_value in enumerate(hourly_data[1:]):
                    ## The kyoto website uses a 4 digit format.
                    remainder = len(dst_value) % 4
                    ## if the remainder is not zero, it can be either the regular case '-23' or 
                    ## the ill case '-159999'. index by 0:remainder gives the correct -23 or -15
                    if remainder > 0:
                        times.append(
                            time_double(
                                year + "-" + month + "-" + hourly_data[0] + "/" + str(idx) + ":30"
                            )
                        )
                        data.append(float(dst_value[0:remainder]))
                    ## if the remainder is zero, it can be either the regular case '-1599999' or 
                    ## the ill case '9999...9999' with the number of nine being the multiple of 4.
                    ## we further test if the first four digits are 9999. If not, we simply index by 
                    ## [0:4], which gives -159 in the regular case. Else, we ignore missing data.
                    elif dst_value[0:4] != '9999':
                        times.append(
                            time_double(
                                year + "-" + month + "-" + hourly_data[0] + "/" + str(idx) + ":30"
                            )
                        )
                        data.append(float(dst_value[0:4]))
        ## if the data is complete for a whole day.
        else:
            for idx, dst_value in enumerate(hourly_data[1:]):
                times.append(
                    time_double(
                        year + "-" + month + "-" + hourly_data[0] + "/" + str(idx) + ":30"
                    )
                )
                data.append(float(dst_value))

    return (times, data)


# %%

"""
Transform strings to datetime decimals. 
Source: PySPEDAS: https://github.com/spedas/pyspedas/blob/2a7f68848b77bb69c14842f91654c01fa11c1e12/pyspedas/tplot_tools/time_double.py
"""


def time_float_one(s_time=None):
    """
    Transform one datetime from string to decimal.

    Parameters
    ----------
    s_time : str, optional
        Input string representing a datetime. If not provided, the current time is used.

    Returns
    -------
    float_time : float
        The decimal representation of the input datetime, or the current local datetime if no input is provided.

    Examples
    --------
    >>> from pyspedas import time_float_one
    >>> time_float_one('2023-03-25 12:00:00')
    1679745600.0

    """
    if s_time is None:
        s_time = str(datetime.now())

    if isinstance(s_time, (int, float, np.integer, np.float64)):
        return float(s_time)

    try:
        in_datetime = parser.isoparse(s_time)
    except ValueError:
        in_datetime = parser.parse(s_time)

    float_time = in_datetime.replace(tzinfo=timezone.utc).timestamp()

    return float_time


def time_float(str_time=None):
    """
    Transform a list of datetimes from string to decimal.

    Parameters
    ----------
    str_time : str or list of str, optional
        The input datetime(s) as a string or a list of strings. If not provided the current time is used.

    Returns
    -------
    time_list : list of float or float
        The decimal representation of the input datetime(s) as a list of floats. If the input is a single
        datetime string, the list will contain only one element. The current local datetime is used if no input is provided.

    Examples
    --------
    >>> from pyspedas import time_float
    >>> time_float(['2023-03-25 12:00:00', '2023-03-26 12:00:00'])
    [1679745600.0, 1679832000.0]

    >>> time_float('2023-03-25 12:00:00')
    1679745600.0

    >>> time_float()
    # Returns the current timestamp as a list containing one float.

    Note
    ----
    This function is to time_double.pro in IDL SPEDAS.
    """

    if str_time is None:
        return time_float_one()

    if isinstance(str_time, str):
        return time_float_one(str_time)

    time_list = list()
    if isinstance(str_time, Iterable):
        for t in str_time:
            time_list.append(time_float_one(t))
        return time_list
    else:
        return time_float_one(str_time)


def time_double(str_time=None):
    """
    Transform a list of datetimes from string to decimal.

    Parameters
    ----------
    str_time : str or list of str, optional
        The input datetime(s) as a string or a list of strings. If not provided the current time is used.

    Returns
    -------
    time_list : list of float or float
        The decimal representation of the input datetime(s) as a list of floats. If the input is a single
        datetime string, the list will contain only one element. The current local datetime is used if no input is provided.

    Examples
    --------
    >>> from pyspedas import time_double
    >>> time_double(['2023-03-25 12:00:00', '2023-03-26 12:00:00'])
    [1679745600.0, 1679832000.0]

    >>> time_double('2023-03-25 12:00:00')
    1679745600.0

    >>> time_double()
    # Returns the current timestamp as a list containing one float.

    Note
    ----
    This function is an alilas of time_float. This function is to time_double.pro in IDL SPEDAS.

    """
    return time_float(str_time)