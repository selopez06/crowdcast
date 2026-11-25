"""
CrowdCast: train the PLACEHOLDER model for the Flask app.

Run from the project folder with the venv active:  python train_model.py
It rebuilds model.joblib (and its helper files) the same way every time.

Data: crowdcast_real_shows.csv mixes 43 real Pollstar rows with 150 synthetic rows
(the data_source column says which is which). Scores from this model are NOT
real-world findings: most rows are synthetic, and the real rows are big hit shows.
"""

import pandas as pd  # pandas loads and handles tables of data
from sklearn.impute import SimpleImputer  # fills blank values with a simple stand-in (we use the median)
from sklearn.ensemble import GradientBoostingRegressor  # our model: small trees in a row, each fixing earlier mistakes
from sklearn.pipeline import Pipeline  # chains steps so they always run together, in order
from sklearn.metrics import mean_absolute_error, r2_score  # the two scoring tools (MAE and R²)
import joblib  # saves and loads Python objects (like a trained pipeline) to and from a file
import json  # reads and writes simple text files of lists and dictionaries

# ---------------------------------------------------------------------------
# Settings: the decisions already made, kept in one place so they're easy to find
# ---------------------------------------------------------------------------
DATA_FILE = "crowdcast_real_shows.csv"  # one row per show, real + synthetic

FEATURES = [  # the 8 inputs, in a fixed order; the app must send them in this same order
    "artist_listeners",  # how popular the artist is
    "venue_capacity",  # how many people the room holds
    "ticket_price",  # price per ticket in dollars
    "is_weekend",  # 1 = Friday or Saturday, 0 = other days
    "metro_population",  # size of the city's metro area
    "metro_college_students",  # college students in the metro area
    "market_tickets_sold",  # how many concert tickets the market buys overall (some blanks)
    "listeners_per_seat",  # artist_listeners / venue_capacity; we calculate this below
]
TARGET = "pct_sold"  # what we predict: share of tickets sold (0 to 1)
NEVER_FEATURES = ["tickets_sold", "num_shows", "date", "artist", "venue", "city"]  # leakage or labels

# ---------------------------------------------------------------------------
# Step 1: load the data and apply the decisions
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_FILE)  # read the CSV into a DataFrame (a table)
print("Loaded:", df.shape[0], "rows")  # shape[0] = number of rows
print(df["data_source"].value_counts().to_string(), "\n")  # how many real vs synthetic rows

# Drop rows with no artist_listeners. We do NOT fill these: they are all small artists,
# so filling with the median (a big-artist number) would be very wrong.
before = len(df)  # row count before dropping, so we can report how many went
df = df.dropna(subset=["artist_listeners"])  # keep only rows where artist_listeners is filled in
print("Dropped", before - len(df), "rows with blank artist_listeners")  # should be 11 (all real rows)

# Our own feature: how big the artist's fan base is compared to the room size
df["listeners_per_seat"] = df["artist_listeners"] / df["venue_capacity"]  # divides row by row

# Cap the target at 1.0: anything over 100% (standing room, extra seats) counts as sold out
over = (df[TARGET] > 1.0).sum()  # count rows above 100% before capping
df[TARGET] = df[TARGET].clip(upper=1.0)  # .clip(upper=1.0) turns any value above 1.0 into 1.0
print("Capped", over, "rows above 100% sold down to 1.0")

X = df[FEATURES]  # X = the 8 feature columns, in the fixed order
y = df[TARGET]  # y = the answers the model learns from
assert not set(NEVER_FEATURES) & set(X.columns), "a banned column got into X"  # leakage guard

print("\nRows left by source:")  # report what we will train on
print(df["data_source"].value_counts().to_string())
print("X shape:", X.shape, " y shape:", y.shape)  # (rows, 8) and (rows,)
print("Blanks left per feature:")  # only market_tickets_sold should have any (the imputer fills them)
print(X.isna().sum().to_string())

# ---------------------------------------------------------------------------
# Step 2: build the pipeline (imputer, then model). Nothing is learned yet.
# ---------------------------------------------------------------------------
pipeline = Pipeline([  # a list of (name, step) pairs; data flows through them top to bottom
    ("imputer", SimpleImputer(strategy="median")),  # blank -> that column's median, learned from training rows
    ("model", GradientBoostingRegressor(random_state=42)),  # 100 small trees; seed makes results repeatable
])
print("\nPipeline built:")  # \n = start with a blank line
print(pipeline)  # shows each step and its settings

# ---------------------------------------------------------------------------
# Step 3: train on ALL remaining rows, then a quick score
# ---------------------------------------------------------------------------
pipeline.fit(X, y)  # imputer learns the medians and fills blanks, then the model learns from every row
pred = pipeline.predict(X)  # predict the same rows it just studied

# WARNING: this is a TRAINING score (graded on rows the model studied), so it is optimistic.
# It only proves the pipeline runs. Honest scores come from the later cross-validation experiment.
print("\nTRAINING score (optimistic; mostly synthetic data, not a real-world result):")
print(f"  All rows:  MAE {mean_absolute_error(y, pred) * 100:.1f} pts, R² {r2_score(y, pred):.3f}")  # * 100 = percentage points
is_real = df["data_source"] != "synthetic"  # True for real Pollstar rows, False for synthetic ones
for label, mask in [("Real rows", is_real), ("Synthetic", ~is_real)]:  # ~ flips True/False
    print(f"  {label}: MAE {mean_absolute_error(y[mask], pred[mask]) * 100:.1f} pts  ({mask.sum()} rows)")  # score each group
print("  Predictions above 100%:", (pred > 1).sum(), " highest:", round(pred.max(), 3))  # boosting can overshoot 1.0

# ---------------------------------------------------------------------------
# Step 4: save the trained pipeline and the feature order for the Flask app
# ---------------------------------------------------------------------------
MODEL_FILE = "model.joblib"  # the whole pipeline: imputer medians + 100 trained trees
FEATURES_FILE = "model_features.json"  # the 8 feature names, in the order the model expects

joblib.dump(pipeline, MODEL_FILE)  # "dump" = write the trained object to a file on disk
with open(FEATURES_FILE, "w") as f:  # open the file for writing ("w"); closes itself when the block ends
    json.dump(FEATURES, f, indent=2)  # write the list as readable JSON text, one name per line

# Prove the save worked: load it back as if we were the app, and compare predictions
loaded = joblib.load(MODEL_FILE)  # read the pipeline back from disk
with open(FEATURES_FILE) as f:  # open the features file for reading (the default)
    loaded_features = json.load(f)  # turn the JSON text back into a Python list
assert loaded_features == FEATURES, "feature order changed on save"  # same names, same order
assert (loaded.predict(X[loaded_features]) == pred).all(), "loaded model predicts differently"  # every prediction matches
print(f"\nSaved {MODEL_FILE} and {FEATURES_FILE}; reloaded copy gives identical predictions")

# ---------------------------------------------------------------------------
# Step 5: cities.csv, the lookup table of Southeast cities for the app
# ---------------------------------------------------------------------------
CITIES_FILE = "cities.csv"  # one row per city
CITY_COLUMNS = ["city", "state", "metro_population", "metro_college_students", "market_tickets_sold"]

raw = pd.read_csv(DATA_FILE)  # fresh copy: Step 1 dropped some shows, but their city facts are still good
southeast = raw[raw["region"] == "Southeast"]  # keep only rows whose region is Southeast
cities = southeast[CITY_COLUMNS].drop_duplicates()  # many shows per city -> one row per city
assert not cities.duplicated(subset=["city", "state"]).any(), "a city has conflicting numbers"  # one row per city/state
cities = cities.sort_values(["state", "city"])  # tidy order: by state, then city name
cities.to_csv(CITIES_FILE, index=False)  # save; index=False skips pandas' row numbers

print(f"\nSaved {CITIES_FILE}: {len(cities)} Southeast cities")
blank = cities.loc[cities["market_tickets_sold"].isna(), "city"].tolist()  # cities missing market size
print("  Blank market_tickets_sold (the model's imputer fills these):", ", ".join(blank))
