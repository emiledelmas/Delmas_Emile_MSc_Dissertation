import os
import requests
import pandas as pd
from datetime import datetime
from io import BytesIO
from io import StringIO
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time
import glob

# --- CONFIGURATION ---

# Vehicle type mapping:
# TII Data -> CSV Columns -> SUMO Vehicle Types
# CAR columns -> qPKW -> PKW (passenger vehicles)
# HGV_RIG + HGV_ART -> qLKW -> Trucks (combined heavy goods vehicles)

# List of sensors, directions, and their mapping to SUMO sources
SENSORS = [
    {"name": "NRA_000000001508_Southbound-1", "spid": "130DE8EB2080", "dir": 1},
    {"name": "NRA_000000001508_Southbound-2", "spid": "130DE8EB2080", "dir": 2},
    {"name": "NRA_000000001508_Southbound-3", "spid": "130DE8EB2080", "dir": 3},
    {"name": "NRA_000000001508_Southbound-4", "spid": "130DE8EB2080", "dir": 4},
    {"name": "NRA_000000020047_Eastbound-3", "spid": "3EEB774F90FA", "dir": 3},
    {"name": "NRA_000000020047_Eastbound-2", "spid": "3EEB774F90FA", "dir": 2},
    {"name": "NRA_000000020047_Eastbound-1", "spid": "3EEB774F90FA", "dir": 1},
    {"name": "NRA_000000020047_Eastbound-Bus-Lane", "spid": "3EEB774F90FA", "dir": 8},
    {"name": "NRA_000000001070_Eastbound-1", "spid": "ABEB430EAE98", "dir": 1},
    {"name": "NRA_000000001070_Eastbound-2", "spid": "ABEB430EAE98", "dir": 2},
    {"name": "NRA_000000001070_Eastbound-3", "spid": "ABEB430EAE98", "dir": 3},
    {"name": "NRA_000000001070_Eastbound-4", "spid": "ABEB430EAE98", "dir": 4},
    {"name": "NRA_000000001509_Northbound-off-slip-1", "spid": "BE5B05AF1821", "dir": 5},
    {"name": "NRA_000000001509_Northbound-off-slip-2", "spid": "BE5B05AF1821", "dir": 6},
    {"name": "NRA_000000001509_Northbound-1", "spid": "BE5B05AF1821", "dir": 7},
    {"name": "NRA_000000001509_Northbound-2", "spid": "BE5B05AF1821", "dir": 8},
    {"name": "NRA_000000001509_Northbound-3", "spid": "BE5B05AF1821", "dir": 9},
    {"name": "N4-W1", "spid": "3EEB774F90FA", "dir": 2},
    {"name": "N4-W2", "spid": "3EEB774F90FA", "dir": 3},
    {"name": "N4-W3", "spid": "3EEB774F90FA", "dir": 4},
    {"name": "N7-W1", "spid": "ABEB430EAE98", "dir": 8},
    {"name": "N7-W2", "spid": "ABEB430EAE98", "dir": 7},
    {"name": "N7-W3", "spid": "ABEB430EAE98", "dir": 6},
]

# Dates for baseline (YYYY-MM-DD)
# DATES = [
#     "2023-02-14", "2023-05-10", "2023-08-15", "2023-11-08",
#     "2024-02-13", "2024-05-14", "2024-08-13", "2024-11-12"
# ]
DATES = [
    # "2023-02-14"
    "2025-02-26"
]

# Output CSV file
OUTPUT_CSV = "M50_Flows_eval_unseen_weekday.csv"

# Directory to store downloaded files (optional)
DOWNLOAD_DIR = "tii_xls_downloads_eval_unseen_weekday"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# --- FUNCTIONS ---

def selenium_download_xls(url, download_dir, expected_filename, timeout=60, max_retries=10, user_agent=None):
    chrome_options = Options()
    if user_agent:
        chrome_options.add_argument(f"user-agent={user_agent}")
    # Use a fresh profile for debugging
    chrome_options.add_argument("--user-data-dir=/tmp/selenium-chrome")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    prefs = {
        "download.default_directory": os.path.abspath(download_dir),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "safebrowsing.enabled": True
    }
    chrome_options.add_experimental_option("prefs", prefs)
    driver = webdriver.Chrome(options=chrome_options)

    retry_count = 0
    while retry_count < max_retries:
        print(f"Opening URL (attempt {retry_count + 1}/{max_retries}): {url}")
        driver.get(url)
        time.sleep(2)
        print("Current URL in browser:", driver.current_url)

        # Check if the page shows "This resource is temporarily unavailable."
        page_source = driver.page_source.lower()
        if "this resource is temporarily unavailable" in page_source or "temporarily unavailable" in page_source:
            print(f"Resource temporarily unavailable detected, refreshing page... (attempt {retry_count + 1})")
            retry_count += 1
            if retry_count < max_retries:
                time.sleep(3)  # Wait a bit before refreshing
                driver.refresh()
                time.sleep(2)
                continue
            else:
                print(f"Max retries ({max_retries}) reached, giving up on this URL")
                driver.quit()
                raise RuntimeError(f"Resource temporarily unavailable after {max_retries} retries")

        # If no error message, proceed with download
        break

    # Wait for the file to appear
    file_path = os.path.join(download_dir, expected_filename)
    waited = 0
    downloaded_file = None
    while waited < timeout:
        # Look for any .xls file in the download dir
        xls_files = glob.glob(os.path.join(download_dir, "*.xls"))
        for f in xls_files:
            if os.path.basename(f) == expected_filename:
                downloaded_file = f
                break
            if os.path.basename(f) == "tfdayreport.xls":
                # Rename to expected filename
                os.rename(f, file_path)
                downloaded_file = file_path
                break
        if downloaded_file:
            break
        time.sleep(1)
        waited += 1
    driver.quit()
    if not downloaded_file or not os.path.exists(file_path):
        raise RuntimeError(f"File {expected_filename} was not downloaded in {timeout} seconds.")

def parse_xls(file_path):
    # Read the HTML file as text
    with open(file_path, "r", encoding="utf-8") as f:
        html = f.read()
    # Parse tables from HTML string using StringIO
    df_list = pd.read_html(StringIO(html), header=0, flavor='lxml')
    # Find the main data table (the one with 'Time' and 'CAR' or 'HGV_RIG')
    main_df = None
    for df in df_list:
        cols = [str(c) for c in df.columns]
        if 'Time' in cols and ('CAR' in cols or 'HGV_RIG' in cols):
            main_df = df
            break
    if main_df is None:
        print(f"No suitable data table found in {file_path}")
        return pd.DataFrame()
    # The first column is time
    time_col = 'Time'
    # Identify vehicle count columns (skip percent columns, which end with .1)
    vehicle_cols = []
    hgv_rig_col = None
    hgv_art_col = None
    for col in main_df.columns:
        if isinstance(col, str) and (col.endswith('.1') or col == time_col or col == 'Average Daily Flow'):
            continue  # skip percent columns, time, and total columns
        if col == 'HGV_RIG':
            hgv_rig_col = col
            continue
        if col == 'HGV_ART':
            hgv_art_col = col
            continue
        vehicle_cols.append(col)
    records = []
    for _, row in main_df.iterrows():
        time_val = row[time_col]
        # Sum all vehicle columns except HGV_RIG and HGV_ART for 'car'
        car = sum(pd.to_numeric(row[col], errors='coerce') if col in row and pd.notnull(row[col]) else 0 for col in vehicle_cols)
        # Keep HGV_RIG and HGV_ART separate
        hgv_rig = pd.to_numeric(row[hgv_rig_col], errors='coerce') if hgv_rig_col and hgv_rig_col in row and pd.notnull(row[hgv_rig_col]) else 0
        hgv_art = pd.to_numeric(row[hgv_art_col], errors='coerce') if hgv_art_col and hgv_art_col in row and pd.notnull(row[hgv_art_col]) else 0
        records.append({"time": time_val, "lane": 1, "car": car, "hgv_rig": hgv_rig, "hgv_art": hgv_art})
    return pd.DataFrame(records)

def average_over_days(dfs):
    # Print columns and check for empty DataFrames
    for i, df in enumerate(dfs):
        print(f"DataFrame {i} columns: {df.columns.tolist()}, shape: {df.shape}")
        if df.empty or not set(['time', 'lane']).issubset(df.columns):
            print(f"DEBUG: DataFrame {i} is empty or missing required columns!")
            print(f"Columns: {df.columns.tolist()}")
            print(f"Shape: {df.shape}")
            print(f"Head:\n{df.head()}")
    # Merge all dataframes on time and lane, then average
    merged = pd.concat(dfs)
    avg = merged.groupby(["time", "lane"]).mean().reset_index()
    return avg

def convert_time_to_seconds(time_str):
    """Convert time string to seconds since midnight"""
    time_str = str(time_str).strip()

    try:
        if ":" in time_str:
            # Format: HH:MM
            parts = time_str.split(":")
            hour = int(parts[0])
            minute = int(parts[1])

            # Skip 24:00 entries - these are likely daily totals, not 5-minute intervals
            if hour >= 24:
                return None

            time_seconds = hour * 3600 + minute * 60
        elif "-" in time_str:
            # Format: HH-MM
            parts = time_str.split("-")
            hour = int(parts[0])
            minute = int(parts[1])

            # Skip 24:00 or end-of-day entries - these are daily totals
            if hour >= 24 or (hour == 0 and minute == 24) or minute >= 60:
                return None

            time_seconds = hour * 3600 + minute * 60
        else:
            # Assume it's a number representing hours or seconds
            time_val = float(time_str)
            if time_val < 24:
                # Assume it's hours, convert to seconds
                time_seconds = time_val * 3600
            else:
                # Skip values >= 24 hours (likely invalid or daily totals)
                return None
    except (ValueError, IndexError) as e:
        print(f"Warning: Could not parse time '{time_str}', using None. Error: {e}")
        return None

    return int(time_seconds)

def validate_traffic_volume(qPKW, qLKW, time_seconds, sensor_name):
    """Validate traffic volumes to catch anomalies"""
    # Maximum reasonable traffic per 5-minute interval per lane
    MAX_CARS_PER_5MIN = 150  # ~1800 cars/hour per lane is very high but possible
    MAX_TRUCKS_PER_5MIN = 50  # Much lower for trucks

    if qPKW > MAX_CARS_PER_5MIN * 4:  # Allow up to 4 lanes worth
        print(f"WARNING: Suspicious high car volume for {sensor_name} at {time_seconds}s: {qPKW} cars/5min")
        return False

    if qLKW > MAX_TRUCKS_PER_5MIN * 4:
        print(f"WARNING: Suspicious high truck volume for {sensor_name} at {time_seconds}s: {qLKW} trucks/5min")
        return False

    return True

def generate_flow_csv_data(sensor_name, avg_df):
    """Generate flow data in the format expected by DFROUTER"""
    # Replace NaN with 0
    avg_df = avg_df.fillna(0)

    flow_records = []

    # Process each time interval
    for _, row in avg_df.iterrows():
        time_seconds = convert_time_to_seconds(row["time"])

        # Skip invalid time entries (like 24:00)
        if time_seconds is None:
            print(f"Skipping invalid time entry for {sensor_name}: {row['time']}")
            continue

        # Convert to integers and combine HGV types
        qPKW = int(round(row["car"]))  # Passenger cars -> PKW type
        qLKW = int(round(row["hgv_rig"] + row["hgv_art"]))  # Combined heavy vehicles -> Trucks type
        vPKW = 0  # Speed data not available, set to 0
        vLKW = 0  # Speed data not available, set to 0

        # Validate traffic volumes
        if not validate_traffic_volume(qPKW, qLKW, time_seconds, sensor_name):
            print(f"Skipping suspicious data point for {sensor_name} at {time_seconds}s")
            continue

        flow_records.append({
            "Detector": sensor_name,
            "Time": time_seconds,
            "qPKW": qPKW,
            "qLKW": qLKW,
            "vPKW": vPKW,
            "vLKW": vLKW
        })

    return flow_records

def main():
    # Remove old output if exists
    if os.path.exists(OUTPUT_CSV):
        os.remove(OUTPUT_CSV)

    # Set your sgid here (must be valid for your session)
    SGID = "XzOA8m4lr27P0HaO3_srSB"  # <-- Fill this in manually from your browser session
    DIM1BIN = "-1"
    # Set a user agent to mimic a regular browser and avoid being flagged
    USER_AGENT = "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/119.0"

    all_flow_records = []

    for sensor in SENSORS:
        all_days = []
        for date in DATES:
            fname = f"{sensor['name']}_{date}.xls"
            fpath = os.path.join(DOWNLOAD_DIR, fname)
            url = f"https://trafficdata.tii.ie/tfdayreport.asp?spid={sensor['spid']}&reportdate={date}&enddate={date}&dir={sensor['dir']}&dim1bin={DIM1BIN}&intval=2&excel=1"
            if SGID:
                url += f"&sgid={SGID}"
            if not os.path.exists(fpath):
                print(f"Downloading {sensor['name']} for {date} with Selenium...")
                print(f"Download URL (Selenium): {url}")
                selenium_download_xls(url, DOWNLOAD_DIR, fname, timeout=60, max_retries=10, user_agent=USER_AGENT)
            else:
                print(f"File {fname} already exists, skipping download.")
            print(f"Parsing {fname}...")
            day_df = parse_xls(fpath)
            print(f"Parsed {fname}: columns={day_df.columns.tolist()}, shape={day_df.shape}")
            if day_df.empty or not set(['time', 'lane', 'car', 'hgv_rig', 'hgv_art']).issubset(day_df.columns):
                print(f"DEBUG: {fname} produced an empty or malformed DataFrame!")
                print(f"Columns: {day_df.columns.tolist()}")
                print(f"Shape: {day_df.shape}")
                print(f"Head:\n{day_df.head()}")
            all_days.append(day_df)

        print(f"Averaging for {sensor['name']}...")
        avg_df = average_over_days(all_days)
        print(f"Generating flow data for {sensor['name']}...")
        sensor_flow_records = generate_flow_csv_data(sensor['name'], avg_df)
        all_flow_records.extend(sensor_flow_records)

    # Create DataFrame and write to CSV
    flow_df = pd.DataFrame(all_flow_records)

    # Sort by Detector and Time for cleaner output
    flow_df = flow_df.sort_values(['Detector', 'Time'])

    # Write to CSV with semicolon separator (matching M50_Flows.csv format)
    flow_df.to_csv(OUTPUT_CSV, sep=';', index=False)

    print(f"Done! Flow CSV file written to {OUTPUT_CSV}")
    print(f"Generated {len(flow_df)} flow records for {len(SENSORS)} sensors")
    print(f"Time range: {flow_df['Time'].min()} to {flow_df['Time'].max()} seconds")
    print(f"Total vehicles: PKW={flow_df['qPKW'].sum()}, Trucks={flow_df['qLKW'].sum()}")
    print()
    print("Next steps:")
    print("1. Copy the generated CSV to the ITS workspace directory")
    print("2. Update GenerateFlows.sh to use the new CSV file")
    print("3. Run GenerateFlows.sh to generate the SUMO XML files")

if __name__ == "__main__":
    main()