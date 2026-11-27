"""
CrowdCast: train and compare models, then save the best one for the Flask app.

Run from the project folder with the venv active:  python train_model.py
It rebuilds model.joblib, model_features.json, model_report.json and cities.csv the same way every time.

Data: crowdcast_real_shows.csv = real Pollstar 2024 concerts + synthetic small-venue rows
(the data_source column says which is which). Rules from CLAUDE.md:
  - synthetic rows are NEVER in the test set; we score on real rows only
  - same split for every model (80/20, random_state=42), here split BY ARTIST so no artist
    is in both training and testing (otherwise the model just remembers Kenny Chesney)
Real rows are top-selling shows at mostly big venues, so scores are NOT a general real-world result.
"""

import json  # reads and writes simple text files of lists and dictionaries
import numpy as np
import pandas as pd  # pandas loads and handles tables of data
import joblib  # saves and loads Python objects (like a trained pipeline) to and from a file
from sklearn.impute import SimpleImputer  # fills blank values with a simple stand-in (we use the median)
from sklearn.preprocessing import StandardScaler  # rescales features so linear regression weights come out right
from sklearn.linear_model import LinearRegression  # the straight-line baseline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline  # chains steps so they always run together, in order
from sklearn.model_selection import GroupShuffleSplit, GroupKFold  # splits that keep each artist on one side
from sklearn.inspection import permutation_importance  # "how much worse does it get if we scramble this feature?"
from sklearn.metrics import mean_absolute_error, r2_score  # the two scoring tools (MAE and R²)

# ---------------------------------------------------------------------------
# Settings: the decisions already made, kept in one place so they're easy to find
# ---------------------------------------------------------------------------
DATA_FILE = "crowdcast_real_shows.csv"  # one row per show, real + synthetic
FEATURES = [  # the 9 inputs, in a fixed order; the app must send them in this same order
    "artist_listeners",  # how popular the artist is
    "venue_capacity",  # how many people the room holds
    "ticket_price",  # average price per ticket in dollars
    "is_weekend",  # 1 = Friday or Saturday, 0 = other days
    "metro_population",  # size of the city's metro area
    "metro_college_students",  # college students in the metro area
    # market_tickets_sold was removed Nov 27: blank for half the real rows and for 3 app cities (Gainesville,
    # Tallahassee, Athens). The imputer filled those with a big-city median, which pushed those college towns to
    # the top of every ranking. CV MAE without it: 9.91 pts vs 9.71 with it (within the normal ±1 fold spread).
    "listeners_per_seat",  # artist_listeners / venue_capacity; we calculate this below
    "local_fans",  # artist_listeners x the metro's share of the US population: fans who live nearby (answer key rule 1)
    "local_fans_per_seat",  # local_fans / venue_capacity
]
US_POPULATION = 340_000_000  # about the 2024 US population; turns metro_population into a share of the country
# Monotonic constraints, one per feature in the order above: +1 = "more of this can only raise pct_sold",
# -1 = "can only lower it", 0 = "no rule, let the data decide". These are the answer key rules.
MONOTONIC = [1, -1, -1, 1, 0, 0, 1, 1, 1]
TARGET = "pct_sold"  # what we predict: share of tickets sold (0 to 1)
NEVER_FEATURES = ["tickets_sold", "num_shows", "date", "artist", "venue", "city"]  # leakage or labels

# ---------------------------------------------------------------------------
# Step 1: load the data and apply the decisions
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_FILE, encoding_errors="replace")
print("Loaded:", len(df), "rows")
print(df["data_source"].value_counts().to_string(), "\n")

# Drop rows with no artist_listeners. We do NOT fill these: they are small artists (under kworb's
# ~500k cutoff), so filling with the median (a big-artist number) would be very wrong.
before = len(df)
df = df.dropna(subset=["artist_listeners"]).reset_index(drop=True)  # reset_index renumbers rows 0, 1, 2...
print("Dropped", before - len(df), "rows with blank artist_listeners")

df["listeners_per_seat"] = df["artist_listeners"] / df["venue_capacity"]  # fan base compared to room size
# Added Nov 27: without these, the real data gave city size almost no effect, so every city ranked the same.
# CV MAE with them: 9.71 pts vs 9.75 without (no worse), and cities now differ.
df["local_fans"] = df["artist_listeners"] * df["metro_population"] / US_POPULATION
df["local_fans_per_seat"] = df["local_fans"] / df["venue_capacity"]
over = (df[TARGET] > 1.0).sum()
df[TARGET] = df[TARGET].clip(upper=1.0)  # anything over 100% (standing room, extra seats) counts as sold out
print("Capped", over, "rows above 100% sold down to 1.0")

X = df[FEATURES]
y = df[TARGET]
assert not set(NEVER_FEATURES) & set(X.columns), "a banned column got into X"  # leakage guard
is_real = (df["data_source"] != "synthetic").to_numpy()  # True for real Pollstar rows
groups = df["artist"].to_numpy()  # each artist is one group (synthetic artists are all different)
print(f"Training table: {len(df)} rows ({is_real.sum()} real, {(~is_real).sum()} synthetic), {X.shape[1]} features")

# ---------------------------------------------------------------------------
# Step 2: the split. Hold out 20% of REAL artists for testing; synthetic rows always train.
# ---------------------------------------------------------------------------
real_idx = np.where(is_real)[0]  # positions of the real rows
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)  # 20% of artists, same every run
tr, te = next(splitter.split(real_idx, groups=groups[real_idx]))  # next() takes the one split it makes
test_idx = real_idx[te]  # real rows of the held-out artists
train_idx = np.setdiff1d(np.arange(len(df)), test_idx)  # everything else: other real artists + all synthetic
assert not set(groups[train_idx]) & set(groups[test_idx]), "an artist is on both sides"
assert is_real[test_idx].all(), "a synthetic row got into the test set"
print(f"Split: train {len(train_idx)} rows, test {len(test_idx)} real rows "
      f"({len(set(groups[test_idx]))} artists the model never sees in training)\n")

# ---------------------------------------------------------------------------
# Step 3: the candidates. Each is a pipeline: imputer first, then the model.
# ---------------------------------------------------------------------------
def make(model, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]  # blank -> that column's median (from training rows)
    if scale:
        steps.append(("scaler", StandardScaler()))  # only linear regression needs this
    steps.append(("model", model))
    return Pipeline(steps)

CANDIDATES = {
    "Linear regression (baseline)": make(LinearRegression(), scale=True),
    "Random forest": make(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)),
    "Gradient boosting": make(GradientBoostingRegressor(random_state=42)),
    # Same idea as gradient boosting, plus the answer key rules built in, so bigger rooms can never look easier to fill
    # Settings tuned with 5-fold CV on real rows (Nov 27): learning slowly with fewer trees overfits less.
    # Tried learning_rate 0.03/0.05/0.1, min_samples_leaf 5/10/20, max_iter 150/300, l2 0/1.
    "Gradient boosting + rules": make(HistGradientBoostingRegressor(monotonic_cst=MONOTONIC, max_iter=150,
                                                                    learning_rate=0.03, min_samples_leaf=10,
                                                                    l2_regularization=1.0, random_state=42)),
}

# ---------------------------------------------------------------------------
# Step 4: score every candidate the same way
#   (a) the one 80/20 split above        (b) 5-fold cross-validation by artist, real rows scored only
# Cross-validation = repeat the train/test split 5 times with different held-out artists and average,
# which is steadier than one small test set.
# ---------------------------------------------------------------------------
cv = GroupKFold(n_splits=5)
report = {}
for name, pipe in CANDIDATES.items():
    pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred = pipe.predict(X.iloc[test_idx]).clip(0, 1)  # clip: predictions can't be below 0% or above 100%
    mae, r2 = mean_absolute_error(y.iloc[test_idx], pred) * 100, r2_score(y.iloc[test_idx], pred)
    fold_mae = []
    for f_tr, f_te in cv.split(real_idx, groups=groups[real_idx]):  # folds over REAL artists
        hold = real_idx[f_te]
        fit_rows = np.setdiff1d(np.arange(len(df)), hold)  # synthetic rows always train
        pipe.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        fold_mae.append(mean_absolute_error(y.iloc[hold], pipe.predict(X.iloc[hold]).clip(0, 1)) * 100)
    report[name] = {"test_mae_pts": round(mae, 1), "test_r2": round(r2, 3),
                    "cv_mae_pts": round(float(np.mean(fold_mae)), 1), "cv_mae_spread": round(float(np.std(fold_mae)), 1)}
    print(f"{name:30s} test MAE {mae:5.1f} pts  R² {r2:6.3f}  | 5-fold CV MAE {np.mean(fold_mae):5.1f} ± {np.std(fold_mae):.1f}")

always_mean = mean_absolute_error(y.iloc[test_idx], np.full(len(test_idx), y.iloc[train_idx].mean())) * 100
print(f"{'(guess the average every time)':30s} test MAE {always_mean:5.1f} pts   <- any useful model must beat this")

# ---------------------------------------------------------------------------
# Step 5: pick the model. Lowest CV MAE wins, BUT it must obey the answer key: holding everything
# else fixed, a bigger room must never predict a higher pct_sold. We test that directly.
# ---------------------------------------------------------------------------
def bigger_room_never_easier(pipe):
    """Check 30 typical shows at room sizes 100 to 20,000: pct_sold must never go up as rooms grow."""
    sizes = np.geomspace(100, 20000, 25)  # 25 sizes spaced evenly on a log scale
    for _, row in X.sample(30, random_state=0).iterrows():
        grid = pd.DataFrame([row] * len(sizes))
        grid["venue_capacity"] = sizes
        grid["listeners_per_seat"] = grid["artist_listeners"] / sizes
        grid["local_fans_per_seat"] = grid["local_fans"] / sizes
        p = pipe.predict(grid[FEATURES])
        if np.any(np.diff(p) > 1e-9):  # np.diff = each value minus the one before; > 0 means it went UP
            return False
    return True

ranked = sorted(report, key=lambda n: report[n]["cv_mae_pts"])  # best CV score first
print("\nAnswer key check (bigger room never easier to fill):")
for name in CANDIDATES:
    CANDIDATES[name].fit(X.iloc[train_idx], y.iloc[train_idx])
    report[name]["obeys_room_rule"] = bigger_room_never_easier(CANDIDATES[name])
    print(f"  {name:30s} {'yes' if report[name]['obeys_room_rule'] else 'NO'}")
chosen = next(n for n in ranked if report[n]["obeys_room_rule"])  # best-scoring model that obeys the rule
print(f"\nChosen: {chosen}")

# Feature importance on the held-out real rows: scramble one column at a time and see how much MAE gets worse
imp = permutation_importance(CANDIDATES[chosen], X.iloc[test_idx], y.iloc[test_idx], scoring="neg_mean_absolute_error",
                             n_repeats=20, random_state=42)
importance = {f: round(float(v) * 100, 2) for f, v in sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])}
print("Feature importance (MAE gets this many pts worse when the feature is scrambled):")
for f, v in importance.items():
    print(f"  {f:25s} {v:5.2f}")

# ---------------------------------------------------------------------------
# Step 6: retrain the chosen model on ALL rows and save it for the app
# ---------------------------------------------------------------------------
final = CANDIDATES[chosen]
final.fit(X, y)  # more data for the final model; the scores above are from the held-out runs
joblib.dump(final, "model.joblib")
with open("model_features.json", "w") as f:
    json.dump(FEATURES, f, indent=2)
with open("model_report.json", "w") as f:  # the numbers for Brigham and the Demo Day slides
    json.dump({"chosen": chosen, "scores": report, "guess_average_mae_pts": round(always_mean, 1),
               "importance_pts": importance, "train_rows": int(len(train_idx)), "test_real_rows": int(len(test_idx)),
               "real_rows_total": int(is_real.sum()), "synthetic_rows_total": int((~is_real).sum())}, f, indent=2)
loaded = joblib.load("model.joblib")  # prove the save worked
assert (loaded.predict(X) == final.predict(X)).all(), "loaded model predicts differently"
print("\nSaved model.joblib, model_features.json, model_report.json")

# ---------------------------------------------------------------------------
# Step 7: cities.csv, the lookup table of Southeast cities for the app
# ---------------------------------------------------------------------------
CITY_COLUMNS = ["city", "state", "metro_population", "metro_college_students", "market_tickets_sold"]
raw = pd.read_csv(DATA_FILE, encoding_errors="replace")  # fresh copy: Step 1 dropped some shows, but city facts are still good
cities = raw[raw["region"] == "Southeast"][CITY_COLUMNS].drop_duplicates()
assert not cities.duplicated(subset=["city", "state"]).any(), "a city has conflicting numbers"
cities.sort_values(["state", "city"]).to_csv("cities.csv", index=False)
print(f"Saved cities.csv: {len(cities)} Southeast cities")
