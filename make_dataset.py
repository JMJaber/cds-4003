"""
Builds flights_raw.csv.gz (compressed), the raw dataset for the CDS-4003 project.
Written with the help of an AI assistant (Claude).

Project rules: 1) at least 200,000 rows  2) at least 20 columns  3) quality issues
Source: https://www.kaggle.com/datasets/usdot/flight-delays
Usage:  python make_dataset.py path/to/flights.csv
"""
import sys

import numpy as np
import pandas as pd

N_ROWS = 300_000
MIN_COLUMNS = 20
SEED = 42

rng = np.random.default_rng(SEED)
source = sys.argv[1] if len(sys.argv) > 1 else "flights.csv"

# Sample real flights
flights = pd.read_csv(source, low_memory=False)
df = flights.sample(n=N_ROWS, random_state=SEED).reset_index(drop=True)
print("Sampled:", df.shape)

# Flight date in mixed formats
dates = pd.to_datetime(dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY"]))
df["FLIGHT_DATE"] = dates.dt.strftime("%Y-%m-%d")
mixed = rng.random(N_ROWS) < 0.15
df.loc[mixed, "FLIGHT_DATE"] = dates[mixed].dt.strftime("%d/%m/%Y")

# Quality issues added on purpose
def pick(share):
    return rng.choice(N_ROWS, size=int(N_ROWS * share), replace=False)

# Missing values
for col, share in {"AIRLINE": 0.03, "DISTANCE": 0.05, "SCHEDULED_TIME": 0.04,
                   "DAY_OF_WEEK": 0.02, "SCHEDULED_DEPARTURE": 0.02}.items():
    df.loc[pick(share), col] = np.nan

# Inconsistent airline labels
names = {"AA": "American Airlines", "DL": "Delta", "UA": "United", "WN": "Southwest"}
rows = pick(0.06)
style = rng.integers(0, 3, size=len(rows))
for r, s in zip(rows, style):
    code = df.at[r, "AIRLINE"]
    if pd.isna(code):
        continue
    if s == 0:
        df.at[r, "AIRLINE"] = code.lower()
    elif s == 1:
        df.at[r, "AIRLINE"] = f" {code} "
    elif code in names:
        df.at[r, "AIRLINE"] = names[code]

# Numbers stored as text
df["DISTANCE"] = df["DISTANCE"].astype("object")
rows = pick(0.04)
df.loc[rows, "DISTANCE"] = df.loc[rows, "DISTANCE"].map(
    lambda v: v if pd.isna(v) else f"{int(v)} miles")

# Impossible values
rows = pick(0.005)
df.loc[rows, "SCHEDULED_TIME"] = -df.loc[rows, "SCHEDULED_TIME"]
df.loc[pick(0.003), "SCHEDULED_TIME"] = 9999
df.loc[pick(0.003), "DISTANCE"] = -45

# Duplicate rows
dupes = df.iloc[pick(0.02)]
df = pd.concat([df, dupes], ignore_index=True)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

# Check the project rules and save
assert len(df) >= 200_000, "rule 1 failed: not enough rows"
assert df.shape[1] >= MIN_COLUMNS, "rule 2 failed: not enough columns"
assert df.isna().sum().sum() > 0, "rule 3 failed: no missing values"
assert df.duplicated().sum() > 0, "rule 3 failed: no duplicates"

df.to_csv("flights_raw.csv.gz", index=False, compression="gzip")
print("Saved flights_raw.csv.gz:", df.shape)
print("Missing cells:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
