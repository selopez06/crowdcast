"""
Build crowdcast_real_shows.csv: real Pollstar concerts + the existing synthetic rows.

Run:  python build_real_data.py
Inputs (see DATA_SOURCES.md for where each comes from):
  pollstar_raw.csv               380 US music shows from Pollstar's 2024 weekly charts
  venue_capacities.csv           checked capacity for every venue, with a source link
  data/kworb_listeners.csv       Spotify monthly listeners (kworb snapshot)
  data/census/*.dat, metro_names Census ACS 2024 1-year metro population and college enrollment
  crowdcast_real_shows.csv       the OLD file: we keep its synthetic rows and its market_tickets_sold values
Every real row keeps a link to its source, and anything dropped is counted and explained.
"""

import datetime  # dates, for working out weekends
import shutil  # file copying, for the backup
import unicodedata  # strips accents, so "Jhené" matches "Jhene"
import os
import numpy as np
import pandas as pd

OLD_FILE = "crowdcast_real_shows.csv"
BACKUP = "data/crowdcast_real_shows_v1_backup.csv"  # the previous version, kept in case we need it

# ---------------------------------------------------------------------------
# Step 0: load everything
# ---------------------------------------------------------------------------
if not os.path.exists(BACKUP):  # only back up the ORIGINAL once, never overwrite the backup with a rebuilt file
    shutil.copy(OLD_FILE, BACKUP)
old = pd.read_csv(BACKUP, encoding_errors="replace")  # the old file has a few garbled apostrophes; replace them instead of crashing
synthetic = old[old["data_source"] == "synthetic"].copy()  # the 150 synthetic rows stay exactly as they were
raw = pd.read_csv("pollstar_raw.csv")
caps = pd.read_csv("venue_capacities.csv")
kworb = pd.read_csv("data/kworb_listeners.csv")
cities_app = pd.read_csv("cities.csv")  # the app's 27 Southeast cities
print(f"Raw Pollstar rows: {len(raw)} | synthetic rows kept: {len(synthetic)}")

# ---------------------------------------------------------------------------
# Step 1: source link for each row (Pollstar's URLs follow a fixed pattern)
# ---------------------------------------------------------------------------
def pollstar_url(week):
    """'2024-07-11' -> https://news.pollstar.com/2024/07/11/top-shows-july-11-2024/"""
    d = datetime.date.fromisoformat(week)  # turn the text into a real date
    prefix = "hot-tickets" if d <= datetime.date(2024, 5, 30) else "top-shows"  # Pollstar renamed the chart in June 2024
    return f"https://news.pollstar.com/{d:%Y/%m/%d}/{prefix}-{d:%B}-{d.day}-{d.year}/".lower()  # %B = month name

raw["source_url"] = raw["week"].map(pollstar_url)

# ---------------------------------------------------------------------------
# Step 2: dates -> first show date and is_weekend
# ---------------------------------------------------------------------------
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

def show_dates(text, week):
    """'Dec. 29-31' or 'Feb. 29-March 1' -> list of every date in the run."""
    published = datetime.date.fromisoformat(week)
    start_txt, _, end_txt = text.partition("-")  # split at the first "-" (end is "" for a one-night show)
    s_month, s_day = start_txt.replace(".", "").split()  # "Dec. 29" -> "Dec", "29"
    s_m = MONTHS[s_month[:3].lower()]  # first 3 letters: "June" and "Jun" both -> 6
    if end_txt.strip() == "":
        e_m, e_d = s_m, int(s_day)  # single date
    elif end_txt.strip().isdigit():
        e_m, e_d = s_m, int(end_txt)  # "29-31": same month
    else:
        e_month, e_day = end_txt.replace(".", "").split()  # "March 1"
        e_m, e_d = MONTHS[e_month[:3].lower()], int(e_day)
    # Year: charts report recent shows, so a month later than the chart's month means last year (Dec shows in a Jan chart)
    s_y = published.year - (1 if s_m > published.month else 0)
    e_y = s_y + (1 if e_m < s_m else 0)  # a run like "Dec. 11-Jan. 7" crosses into the next year
    start, end = datetime.date(s_y, s_m, int(s_day)), datetime.date(e_y, e_m, e_d)
    return [start + datetime.timedelta(days=k) for k in range((end - start).days + 1)]  # every day from start to end

runs = [show_dates(t, w) for t, w in zip(raw["dates"], raw["week"])]
raw["date"] = [r[0].isoformat() for r in runs]  # first night
raw["is_weekend"] = [int(any(d.weekday() in (4, 5) for d in r)) for r in runs]  # weekday() 4 = Friday, 5 = Saturday

# ---------------------------------------------------------------------------
# Step 3: capacity, pct_sold and average price
# ---------------------------------------------------------------------------
raw = raw.merge(caps[["venue", "city", "venue_capacity", "capacity_source", "capacity_note"]], on=["venue", "city"], how="left")
missing_cap = raw["venue_capacity"].isna()
print(f"Rows with no checked capacity (dropped): {missing_cap.sum()}")
raw = raw[~missing_cap].copy()  # ~ flips True/False: keep rows that DO have a capacity
raw["pct_sold"] = (raw["tickets_sold"] / (raw["venue_capacity"] * raw["num_shows"])).round(4)
raw["ticket_price"] = (raw["gross"] / raw["tickets_sold"]).round(2)  # average price actually paid

# A little over 100% happens (standing room, extra seats). Far over means the capacity and the
# show don't match (e.g. a different room at the same venue), so those rows are dropped, not guessed.
too_high = raw["pct_sold"] > 1.15
print(f"Rows above 115% sold (capacity doesn't match this show, dropped): {too_high.sum()}")
for _, r in raw[too_high].iterrows():
    print(f"    {r['artist']} at {r['venue']}: {r['pct_sold']:.0%}")
raw = raw[~too_high].copy()

# ---------------------------------------------------------------------------
# Step 4: artist_listeners from kworb (exact name match, ignoring case and accents)
# ---------------------------------------------------------------------------
def key(name):
    """'Jhené Aiko' -> 'jhene aiko'; '&' and 'and' treated the same."""
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()  # drop accents
    return " ".join(plain.replace("&", "and").replace("'", "").split()).casefold()

ALIASES = {  # Pollstar billing name -> the kworb profile it belongs to
    "bruce springsteen and the e street band": "bruce springsteen",
    "michael franti and spearhead": "michael franti and spearhead",
    "randy rogers": "randy rogers band",
    "jeff lynnes elo": "electric light orchestra",
}
AMBIGUOUS = {"mike."}  # several Spotify artists share this name, so we can't tell which one it is

kworb_lookup = {}
for n, l in zip(kworb["artist"], kworb["spotify_listeners"]):
    kworb_lookup.setdefault(key(n), l)  # setdefault keeps the FIRST (highest-ranked) artist if two share a name

def listeners_for(billing):
    """Co-bills like 'Billy Joel / Sting' use the first-listed (headlining) artist."""
    if billing in AMBIGUOUS:
        return np.nan
    first = key(billing.split(" / ")[0])  # text before the first " / "
    return kworb_lookup.get(ALIASES.get(first, first), np.nan)  # NaN = not found (under ~500k listeners)

raw["artist_listeners"] = raw["artist"].map(listeners_for)
no_l = raw["artist_listeners"].isna()
print(f"Rows with no listener match (kept, but train_model.py drops them): {no_l.sum()}")
print("    " + ", ".join(sorted(raw.loc[no_l, "artist"].unique())))

# ---------------------------------------------------------------------------
# Step 5: metro numbers from the Census files (matched by metro area code)
# ---------------------------------------------------------------------------
names = pd.read_csv("data/census/metro_names.txt", sep="|")
pop = pd.read_csv("data/census/acsdt1y2024-b01003.dat", sep="|", usecols=["GEO_ID", "B01003_E001"])
edu = pd.read_csv("data/census/acsdt1y2024-b14001.dat", sep="|", usecols=["GEO_ID", "B14001_E008", "B14001_E009"])
metro = names.merge(pop, on="GEO_ID").merge(edu, on="GEO_ID")
metro["metro_population"] = metro["B01003_E001"]
metro["metro_college_students"] = metro["B14001_E008"] + metro["B14001_E009"]  # undergrad + graduate

# Venue city -> the main city in its Census metro name, when the venue's city isn't in the name itself.
# These follow the Census definition of each metro area (the county the venue is in).
METRO_CITY = {
    ("Rosemont", "IL"): "Chicago", ("Valparaiso", "IN"): "Chicago", ("Belmont Park", "NY"): "New York",
    ("Brooklyn", "NY"): "New York", ("East Rutherford", "NJ"): "New York", ("Asbury Park", "NJ"): "New York",
    ("Wilkes-Barre", "PA"): "Scranton", ("Uncasville", "CT"): "Norwich", ("Winston-Salem", "NC"): "Winston",
    ("Everett", "WA"): "Seattle", ("Inglewood", "CA"): "Los Angeles", ("Costa Mesa", "CA"): "Anaheim",
    ("Independence", "MO"): "Kansas City", ("Hollywood", "FL"): "Miami", ("Plant City", "FL"): "Tampa",
    ("Palm Desert", "CA"): "Riverside", ("Fairfax", "VA"): "Washington", ("Landover", "MD"): "Washington",
    ("Oxon Hill", "MD"): "Washington", ("Columbia", "MD"): "Baltimore", ("Southaven", "MS"): "Memphis",
    ("Orchard Park", "NY"): "Buffalo", ("Alpharetta", "GA"): "Atlanta", ("Kennesaw", "GA"): "Atlanta",
    ("Duluth", "GA"): "Atlanta", ("University Park", "PA"): "State College", ("Simpsonville", "SC"): "Greenville",
    ("Stanford", "CA"): "San Jose", ("Morrison", "CO"): "Denver", ("Glendale", "AZ"): "Phoenix",
    ("Berkeley", "CA"): "Oakland", ("Concord", "CA"): "Oakland", ("Deadwood", "SD"): "Spearfish",
    ("Gilford", "NH"): "Laconia", ("Ridgefield", "WA"): "Portland", ("East Troy", "WI"): "Whitewater",
    ("Monticello", "IA"): "Cedar Rapids", ("Foxborough", "MA"): "Boston", ("Bonner", "MT"): "Missoula",
    ("Pelham", "AL"): "Birmingham", ("Hershey", "PA"): "Harrisburg", ("Newport", "KY"): "Cincinnati",
    ("Brandon", "MS"): "Jackson", ("Stateline", "NV"): "Gardnerville Ranchos", ("Darien Center", "NY"): "Batavia",
    ("Louisville", "KY"): "Louisville/Jefferson County", ("West Valley City", "UT"): "Salt Lake City",
    ("Saint Paul", "MN"): "St. Paul", ("Kettering", "OH"): "Dayton", ("The Woodlands", "TX"): "Houston",
    ("Arlington", "TX"): "Dallas", ("Mashantucket", "CT"): "Norwich", ("Starkville", "MS"): "Starkville",
    ("Oakland", "CA"): "Oakland", ("Santa Clara", "CA"): "San Jose", ("Clearwater", "FL"): "Clearwater",
}

def metro_row(city, state):
    """Find the Census metro whose name lists this city (or its METRO_CITY stand-in) and state."""
    target = METRO_CITY.get((city, state), city)
    for _, m in metro.iterrows():
        place, st = m["NAME"].rsplit(", ", 1)  # "Atlanta-Sandy Springs-Roswell", "GA Metro Area"
        if target in place.replace("--", "-").split("-") and state in st.split(" ")[0].split("-"):
            return m
    return None

found = {}
for c, s in raw[["city", "state"]].drop_duplicates().itertuples(index=False):
    found[(c, s)] = metro_row(c, s)
no_metro = [f"{c}, {s}" for (c, s), m in found.items() if m is None]
print(f"Cities with no Census metro match (city numbers left blank): {len(no_metro)}  {'; '.join(no_metro)}")
for col in ["GEO_ID", "metro_population", "metro_college_students"]:
    raw[col] = [found[(c, s)][col] if found[(c, s)] is not None else np.nan for c, s in zip(raw["city"], raw["state"])]

# ---------------------------------------------------------------------------
# Step 6: market_tickets_sold, reusing the values already copied from Pollstar's market ranking
# ---------------------------------------------------------------------------
# The old file's real and synthetic rows carry market_tickets_sold per city. Match them to metros by
# their population number (same Census source, so the numbers are identical), giving metro -> market value.
known = old.dropna(subset=["market_tickets_sold"]).drop_duplicates("metro_population")
pop_to_market = dict(zip(known["metro_population"], known["market_tickets_sold"]))
raw["market_tickets_sold"] = raw["metro_population"].map(pop_to_market)  # blank for metros not seen before
print(f"Rows with market_tickets_sold filled: {raw['market_tickets_sold'].notna().sum()} of {len(raw)} (blanks: the imputer fills them)")

# ---------------------------------------------------------------------------
# Step 7: assemble in the old file's column layout, and add the synthetic rows back
# ---------------------------------------------------------------------------
app_cities = set(zip(cities_app["city"], cities_app["state"]))
raw["region"] = ["Southeast" if (c, s) in app_cities else "Other US" for c, s in zip(raw["city"], raw["state"])]
raw["data_source"] = "pollstar_top_shows"
raw["notes"] = raw["capacity_note"].fillna("")
raw.loc[raw["pct_sold"] > 1.0, "notes"] = (raw["notes"] + " sold slightly above listed capacity (standing room or config)").str.strip()
raw.loc[raw["artist"].str.contains(" / "), "notes"] = (raw["notes"] + " co-bill: listeners are the first-listed artist").str.strip()

COLUMNS = list(old.columns)  # same columns, same order as before
real = raw.reindex(columns=COLUMNS)  # reindex = pick these columns, adding any missing ones as blanks
out = pd.concat([real, synthetic[COLUMNS]], ignore_index=True)
out["show_id"] = range(1, len(out) + 1)  # fresh ids 1, 2, 3, ...
out.to_csv(OLD_FILE, index=False, encoding="utf-8")

# Sanity check: a Southeast metro's numbers must match the app's cities.csv exactly (same Census source)
se = out[(out["region"] == "Southeast") & (out["data_source"] != "synthetic")].merge(cities_app, on=["city", "state"], suffixes=("", "_app"))
bad = se[se["metro_population"] != se["metro_population_app"]]
print(f"Southeast rows whose population disagrees with cities.csv: {len(bad)}")

n_real = (out["data_source"] != "synthetic").sum()
print(f"\nSaved {OLD_FILE}: {n_real} real + {len(synthetic)} synthetic = {len(out)} rows ({n_real / len(out):.0%} real)")
print(f"Real rows usable for training (have listeners): {out.loc[out['data_source'] != 'synthetic', 'artist_listeners'].notna().sum()}")
