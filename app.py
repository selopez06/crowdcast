"""
CrowdCast web app (Flask).

Run from the project folder with the venv active:  python app.py
Then open http://127.0.0.1:5000 in a browser. Stop the app with Ctrl+C.

Uses the PLACEHOLDER model from train_model.py (mostly synthetic data), so
predictions are for building and demoing the app, not real-world results.
"""

import json  # reads the saved feature order
import os  # builds file paths that work on any computer
import joblib  # loads the saved model pipeline
import numpy as np  # fast math on arrays (log, median) for the ticket projection
import pandas as pd  # builds the table of cities to predict
from flask import Flask, render_template, request, redirect, url_for  # request = what the user submitted; redirect + url_for send the browser to another page

app = Flask(__name__)  # create the web app; __name__ tells Flask where to find the templates folder
HERE = os.path.dirname(os.path.abspath(__file__))  # the folder app.py lives in, wherever that is


def path(name):
    """Full path to a file next to app.py, so it works no matter which folder the app is started from."""
    return os.path.join(HERE, name)  # join glues folder + file name with the right slash for the system

# ---------------------------------------------------------------------------
# Load everything ONCE when the app starts (not on every request, which would be slow)
# ---------------------------------------------------------------------------
model = joblib.load(path("model.joblib"))  # the trained pipeline: imputer + gradient boosting
with open(path("model_features.json")) as f:  # open the saved feature order for reading
    FEATURES = json.load(f)  # list of 8 column names, in the order the model expects
cities = pd.read_csv(path("cities.csv"))  # 27 Southeast cities with their city facts
cities["label"] = cities["city"] + ", " + cities["state"]  # e.g. "Greenville, SC"; used by the dropdown and to find the fan's city
CITY_OPTIONS = sorted(cities["label"])  # alphabetical list for the "Your city" dropdown

# Artist lookup: top 1,000 artists by Spotify monthly listeners (kworb.net snapshot, see artists.csv)
artists = pd.read_csv(path("artists.csv"))  # columns: rank, artist, spotify_listeners, snapshot_date, source
ARTIST_DATE = artists["snapshot_date"].iloc[0]  # .iloc[0] = first row; every row has the same date


def name_key(name):
    """Make names comparable: 'the  WEEKND ' and 'The Weeknd' both become 'the weeknd'."""
    return " ".join(name.split()).casefold()  # split()+join squeezes extra spaces; casefold ignores upper/lower case


ARTIST_LOOKUP = {name_key(n): (n, int(l)) for n, l in zip(artists["artist"], artists["spotify_listeners"])}  # key -> (real name, listeners)
ARTIST_NAMES = list(artists["artist"])  # for the autocomplete suggestions in the artist box

# Venue finder: real venues for 5 demo cities (venues.csv, Wikipedia sources); generic sizes everywhere else
venues = pd.read_csv(path("venues.csv"))  # columns: city, state, venue, location, type, capacity, source_url, notes
venues["label"] = venues["city"] + ", " + venues["state"]  # same "City, ST" format as the cities table
venues["source_url"] = venues["source_url"].fillna("")  # blank links become "" instead of NaN (not a number)
# Some venues don't publish a capacity: keep them in a separate list instead of guessing a number
unpublished = venues[venues["capacity"].isna()]  # rows with a blank capacity
venues = venues[venues["capacity"].notna()].copy()  # rows we can actually compare against demand
venues["capacity"] = venues["capacity"].astype(int)  # blanks forced the column to decimals; turn it back into whole numbers
SIZE_TIERS = [100, 250, 500, 1000, 1500, 2000, 3000, 5000]  # generic room sizes for cities without a venue list
MODEL_MAX_CAPACITY = 5500  # largest venue in the training data; beyond this the model is guessing
DEMAND_GRID = np.arange(100, 2001, 50)  # room sizes 100, 150, ... 2000: the range the model saw most

# When the price toggle is off, we leave price blank and the model's imputer fills in
# the typical (median) price it learned from training. We read that number to show the user.
TYPICAL_PRICE = model.named_steps["imputer"].statistics_[FEATURES.index("ticket_price")]  # about $28.46

DEFAULTS = {  # what the form shows the first time someone opens the page
    "artist": "",  # optional artist name; looked up in the top 1,000
    "listeners": "",  # NO default: we never guess the artist's listeners (safety rule 1)
    "use_price": True,  # price toggle: on = use the price typed below; off = use the typical price
    "price": "25",  # typical ticket price is about $26
    "weekend": True,  # Friday or Saturday show
    "city": "",  # fan view: blank = no city picked, just show the ranking
}


def to_number(text):
    """Turn form text like '1,200,000' or '$25' into a number. Returns None if it isn't one."""
    try:  # try the conversion; if it fails, jump to except instead of crashing
        return float(text.replace(",", "").replace("$", "").strip())  # strip commas, $ and spaces first
    except ValueError:  # float() raises ValueError for text like 'abc' or ''
        return None  # None = "not a valid number"


def predict_city(city_row, listeners, capacities, price, weekend):
    """Predicted pct_sold for ONE city at several room sizes (capacities is an array)."""
    X = pd.DataFrame({  # one row per room size; every other feature stays the same
        "artist_listeners": listeners,
        "venue_capacity": capacities,
        "ticket_price": price,
        "is_weekend": 1 if weekend else 0,
        "metro_population": city_row["metro_population"],
        "metro_college_students": city_row["metro_college_students"],
        "market_tickets_sold": city_row["market_tickets_sold"],  # may be blank; the model's imputer fills it
        "listeners_per_seat": listeners / capacities,  # divides by each room size
    })
    return model.predict(X[FEATURES]).clip(0.0, 1.0)  # saved column order; cap at 0 to 100%


def project_demand(city_row, listeners, price, weekend):
    """Estimate how many tickets this city would buy, if the room were big enough.

    Our data follows the sellout curve: pct_sold = 1 - e^(-demand / capacity).
    Solving it backwards: demand = -capacity * ln(1 - pct_sold).
    We do that at many room sizes and take the middle answer (the median), which is
    steadier than any single room size. The 25th to 75th percentile is the likely range.
    """
    pct = predict_city(city_row, listeners, DEMAND_GRID, price, weekend).clip(0.01, 0.97)  # keep the log finite
    demand = -DEMAND_GRID * np.log(1 - pct)  # demand implied by each room size
    return np.median(demand), np.percentile(demand, 25), np.percentile(demand, 75)  # middle, low end, high end


def rank_cities(listeners, price, weekend):
    """Projected ticket demand for the same artist in every city, biggest demand first."""
    rows = []  # we'll add one dictionary per city
    for _, city_row in cities.iterrows():  # iterrows() gives (row number, row); _ means "we don't need the number"
        demand, low, high = project_demand(city_row, listeners, price, weekend)
        rows.append({"label": city_row["label"], "city": city_row["city"], "state": city_row["state"],
                     "demand": int(round(demand, -1)), "low": int(round(low, -1)), "high": int(round(high, -1))})
    rows.sort(key=lambda r: r["demand"], reverse=True)  # sort by demand, largest first (lambda = tiny one-line function)
    top = rows[0]["demand"] or 1  # biggest demand, used to size the bars (or 1 avoids dividing by zero)
    for r in rows:
        r["bar"] = 100 * r["demand"] / top  # bar length as a % of the top city's demand
    return rows


def fit_label(capacity, demand):
    """Plain-language fit of a room to the projected demand (the same rule as the best-fit pick)."""
    ratio = capacity / demand if demand else 99  # seats per expected ticket buyer
    if ratio < 0.75:
        return "Too small"  # demand well above the room size: fans left out
    if ratio > 1.5:
        return "Too big"  # room much bigger than demand: lots of empty seats
    return "Good size"  # within the comfortable range


def venue_plan(city_label, listeners, price, weekend):
    """Projected ticket demand in one city, plus the venue whose size is closest to it."""
    city_row = cities[cities["label"] == city_label].iloc[0]  # the city's facts (one row)
    demand, low, high = project_demand(city_row, listeners, price, weekend)

    rooms = venues[venues["label"] == city_label]  # real venues for this city (empty for most cities)
    real = len(rooms) > 0  # True if we have a real venue list here
    if real:
        rooms = rooms.sort_values("capacity")  # smallest room first
        names, caps = list(rooms["venue"]), rooms["capacity"].to_numpy()  # .to_numpy() turns a column into an array
        sources = list(rooms["source_url"])
        # Show the suburb when a venue is outside the main city (e.g. "Decatur" for an Atlanta-metro venue)
        places = [loc if loc != city_row["city"] else "" for loc in rooms["location"]]
    else:  # no list: compare generic room sizes instead
        caps = np.array(SIZE_TIERS)
        names = [f"A {c:,}-seat room" for c in SIZE_TIERS]
        sources = [""] * len(SIZE_TIERS)
        places = [""] * len(SIZE_TIERS)

    # Closest by RATIO, not by plain difference: 300 seats for 460 buyers (65%) is a worse fit than
    # 650 seats (141%). Comparing logs treats "half as big" and "twice as big" as equally far off.
    best = int(np.argmin(np.abs(np.log(caps / demand))))  # position of the best-fitting venue
    # Ask the model for pct_sold at each venue's real capacity (one prediction per venue, 0 to 1)
    pcts = predict_city(city_row, listeners, caps, price, weekend)
    options = [{  # one dictionary per venue, for the table on the page
        "name": n, "capacity": int(c), "source": s, "place": pl, "fit": fit_label(c, demand),
        "pct": int(round(p * 100)),  # predicted % sold as a whole number, e.g. 0.874 -> 87
        "best": i == best, "beyond_model": c > MODEL_MAX_CAPACITY,  # flag rooms bigger than anything in training
    } for i, (n, c, s, pl, p) in enumerate(zip(names, caps, sources, places, pcts))]  # p = this venue's prediction
    no_capacity = list(unpublished.loc[unpublished["label"] == city_label, "venue"])  # venues we know of but can't size
    return {
        "city": city_label, "real": real,
        "demand": int(round(demand, -1)),  # round(x, -1) rounds to the nearest 10
        "low": int(round(low, -1)), "high": int(round(high, -1)),
        "best": options[best], "options": options, "no_capacity": no_capacity,
    }


def read_inputs(source):
    """Read and check the show details. Both pages use this, so the safety rules are the same everywhere.

    source = request.form (the form was submitted) or request.args (details in the URL, after the "?").
    Returns (form, listeners, model_price, error, lookup_note). If error isn't None, don't predict.
    """
    form = {  # keep what they typed, so the form doesn't reset after submitting
        "artist": source.get("artist", "").strip(),  # artist name, or "" if left blank
        "listeners": source.get("listeners", "").strip(),  # .get(name, "") avoids a crash if missing
        "use_price": source.get("use_price") == "on",  # price toggle: checked sends "on"
        "price": source.get("price", "").strip(),
        "weekend": source.get("weekend") == "on",  # a checked checkbox sends "on"; unchecked sends nothing
        "city": source.get("city", ""),  # the dropdown choice, or "" if none
    }
    if not form["use_price"] and not form["price"]:  # a greyed-out box isn't sent, so it arrives empty
        form["price"] = DEFAULTS["price"]  # refill it, so turning the toggle back on shows a price
    listeners = to_number(form["listeners"])  # convert each text box to a number (or None)
    price = to_number(form["price"]) if form["use_price"] else None  # ignore the price box when the toggle is off
    error, lookup_note, model_price = None, None, None

    # Artist lookup: a name in our top 1,000 supplies the listener count automatically.
    # We never copy the found number into the listeners box, so a stale number can't
    # get reused later for a different, unknown artist.
    found = ARTIST_LOOKUP.get(name_key(form["artist"])) if form["artist"] else None  # (name, listeners) or None
    if found:  # the artist is in our list
        form["artist"] = found[0]  # show the official spelling
        listeners = found[1]  # use the looked-up count (wins over anything typed)
        lookup_note = f"Found {found[0]}: {found[1]:,} Spotify monthly listeners (kworb.net, {ARTIST_DATE})."  # :, adds commas

    # Safety rule 1: no listener count, no prediction. The model's imputer would
    # quietly fill a blank with a median, which would be a made-up guess.
    if listeners is None or listeners <= 0:
        if form["artist"]:  # they named an artist we don't have
            error = f"\"{form['artist']}\" isn't in our top 1,000 artists. Type their Spotify monthly listeners in the listeners box."
        else:  # no artist and no count
            error = "Enter an artist from the top 1,000, or type their Spotify monthly listeners. CrowdCast won't guess this one."
    elif form["use_price"] and (price is None or price < 0):  # elif = "otherwise, if"; only checked when the toggle is on
        error = "Enter a ticket price of $0 or more, or turn the price toggle off."
    else:  # every input is valid
        form["listeners_text"] = f"{int(listeners):,}"  # e.g. "1,250,000", shown in the results summary
        # Toggle off: send a blank (np.nan) and let the model's imputer fill in the typical price
        model_price = price if form["use_price"] else np.nan
        form["price_text"] = f"${price:,.0f}" if form["use_price"] else f"typical price (${TYPICAL_PRICE:.0f})"  # for the summary line
    return form, listeners, model_price, error, lookup_note


def show_params(form):
    """The show details as URL settings, so a link to another page carries the same show along."""
    params = {"artist": form["artist"], "listeners": form["listeners"], "price": form["price"]}
    if form["use_price"]:
        params["use_price"] = "on"  # same value a checked checkbox sends; left out when unchecked
    if form["weekend"]:
        params["weekend"] = "on"
    return params


@app.route("/", methods=["GET", "POST"])  # this function handles the home page; GET = open it, POST = submit the form
def home():
    form = dict(DEFAULTS)  # start with the defaults (dict() makes a copy we can change)
    results, error, lookup_note = None, None, None  # nothing to show until the user submits

    # POST = the form was submitted. GET with details in the URL = the "All cities" link from a city page.
    source = request.form if request.method == "POST" else request.args
    if request.method == "POST" or request.args:  # request.args is empty when someone just opens the page
        form, listeners, model_price, error, lookup_note = read_inputs(source)
        if not error and form["city"] in CITY_OPTIONS:  # a valid city was picked: go to that city's page
            # url_for builds "/city?city=...&artist=..." ; redirect tells the browser to open it
            return redirect(url_for("city_page", city=form["city"], **show_params(form)))  # ** unpacks the dict into named settings
        if not error:
            results = rank_cities(listeners, model_price, form["weekend"])  # all 27 cities, biggest demand first

    # Fill in the HTML template with these values and send the page to the browser
    return render_template("index.html", form=form, results=results, error=error, city_options=CITY_OPTIONS,
                           artist_names=ARTIST_NAMES, lookup_note=lookup_note, show_params=show_params(form),
                           typical_price=f"{TYPICAL_PRICE:.0f}")  # shown next to the price toggle


@app.route("/city")  # the city page; its show details arrive in the URL (GET), e.g. /city?city=Atlanta%2C+GA&artist=...
def city_page():
    form, listeners, model_price, error, lookup_note = read_inputs(request.args)
    if error or form["city"] not in CITY_OPTIONS:  # bad inputs or an unknown city: back to the home page,
        # which re-reads the same details and shows the error (or the ranking). show_params has no city, so no loop.
        return redirect(url_for("home", **show_params(form)))

    results = rank_cities(listeners, model_price, form["weekend"])  # needed to say "#3 of 27 cities"
    for position, row in enumerate(results, start=1):  # enumerate counts 1, 2, 3... alongside each row
        if row["label"] == form["city"]:  # this is the picked city
            pick = dict(row, rank=position, total=len(results))  # copy the row and add rank info
            break  # found it, stop looping
    plan = venue_plan(form["city"], listeners, model_price, form["weekend"])  # best match venue + % sold at every venue
    return render_template("city.html", form=form, pick=pick, plan=plan, city_options=CITY_OPTIONS,
                           show_params=show_params(form))


if __name__ == "__main__":  # only true when you run "python app.py" directly
    app.run(debug=True)  # debug=True: auto-restarts on code changes and shows errors. Local use only, never on a public server
