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


def name_key(name):
    """Make names comparable: 'the  WEEKND ' and 'The Weeknd' both become 'the weeknd'."""
    return " ".join(name.split()).casefold()  # split()+join squeezes extra spaces; casefold ignores upper/lower case


# Lookup uses the full kworb snapshot (about 25,000 artists down to ~500k listeners, data/kworb_listeners.csv).
# Autocomplete only suggests the top 1,000 so the page stays small.
# keep_default_na=False: an artist literally named "NaN" or "Null" stays text instead of becoming a blank
kworb = pd.read_csv(path("data/kworb_listeners.csv"), keep_default_na=False)  # columns: rank, artist, spotify_listeners, retrieved
ARTIST_DATE = kworb["retrieved"].iloc[0]
ARTIST_LOOKUP = {}
for n, l in zip(kworb["artist"], kworb["spotify_listeners"]):
    ARTIST_LOOKUP.setdefault(name_key(n), (n, int(l)))  # key -> (real name, listeners); keeps the higher-ranked one if names repeat
ARTIST_NAMES = list(kworb["artist"].head(1000))  # for the autocomplete suggestions in the artist box

# Venue finder: real venues for 5 demo cities (venues.csv, Wikipedia sources); generic sizes everywhere else
venues = pd.read_csv(path("venues.csv"))  # columns: city, state, venue, location, type, capacity, source_url, notes
venues["label"] = venues["city"] + ", " + venues["state"]  # same "City, ST" format as the cities table
venues["source_url"] = venues["source_url"].fillna("")  # blank links become "" instead of NaN (not a number)
# No published capacity? Use our rough estimate instead, and remember which rows are estimates
venues["estimated"] = venues["capacity"].isna() & venues["capacity_estimate"].notna()  # True = estimated, not published
venues["capacity"] = venues["capacity"].fillna(venues["capacity_estimate"])  # fillna puts the estimate only into blank spots
venues["estimate_basis"] = venues["estimate_basis"].fillna("")  # blank reasons become "" instead of NaN
# Some venues don't publish a capacity: keep them in a separate list instead of guessing a number
unpublished = venues[venues["capacity"].isna()]  # rows with a blank capacity
venues = venues[venues["capacity"].notna()].copy()  # rows we can actually predict for
venues["capacity"] = venues["capacity"].astype(int)  # blanks forced the column to decimals; turn it back into whole numbers
SIZE_TIERS = [100, 250, 500, 1000, 1500, 2000, 3000, 5000]  # generic room sizes for cities without a venue list
MODEL_MAX_CAPACITY = 106572  # largest venue in the training data (Beaver Stadium); beyond this the model is guessing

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
    "room": "1000",  # room size used to compare cities in the ranking
}


def to_number(text):
    """Turn form text like '1,200,000' or '$25' into a number. Returns None if it isn't one."""
    try:  # try the conversion; if it fails, jump to except instead of crashing
        return float(text.replace(",", "").replace("$", "").strip())  # strip commas, $ and spaces first
    except ValueError:  # float() raises ValueError for text like 'abc' or ''
        return None  # None = "not a valid number"


US_POPULATION = 340_000_000  # must match train_model.py


def add_derived(X):
    """Add the calculated features, exactly as train_model.py makes them."""
    X["listeners_per_seat"] = X["artist_listeners"] / X["venue_capacity"]  # fans per seat
    X["local_fans"] = X["artist_listeners"] * X["metro_population"] / US_POPULATION  # fans who live in this metro
    X["local_fans_per_seat"] = X["local_fans"] / X["venue_capacity"]
    return X[FEATURES]  # saved column order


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
    })
    return model.predict(add_derived(X)).clip(0.0, 1.0)  # cap at 0 to 100%


# Plain-language names for the "main factors" list. The calculated features (fans per seat, local fans)
# are recalculated from these inputs, so each factor includes its effect through them too.
FACTORS = {
    "Artist popularity": ["artist_listeners"],
    "Room size": ["venue_capacity"],
    "Ticket price": ["ticket_price"],
    "Weekend show": ["is_weekend"],
    "Metro size": ["metro_population"],
    "College students": ["metro_college_students"],
}
TYPICAL = dict(zip(FEATURES, model.named_steps["imputer"].statistics_))  # each feature's median in the training data


def main_factors(city_row, listeners, capacity, price, weekend, top=3):
    """What-if explanation: swap ONE input for its typical value and see how far the prediction moves.

    A factor that moves it a lot is a main reason for this prediction. Positive = this input
    raises pct_sold compared with a typical show in our data; negative = it lowers it.
    """
    base = {"artist_listeners": listeners, "venue_capacity": capacity, "ticket_price": price,
            "is_weekend": 1 if weekend else 0, "metro_population": city_row["metro_population"],
            "metro_college_students": city_row["metro_college_students"],
            "market_tickets_sold": city_row["market_tickets_sold"]}

    def predict(values):
        X = add_derived(pd.DataFrame([values]))  # recalculates the ratios, so they follow whatever we changed
        return float(model.predict(X).clip(0, 1)[0])  # one prediction, as a plain number

    now = predict(base)
    out = []
    for label, cols in FACTORS.items():
        typical = dict(base, **{c: TYPICAL[c] for c in cols})  # copy of base with this factor set to typical
        delta = now - predict(typical)  # how much THIS input adds (or takes away) vs typical
        if abs(delta) >= 0.005:  # skip factors that move it less than half a point
            out.append({"label": label, "pts": round(delta * 100)})
    out.sort(key=lambda f: -abs(f["pts"]))  # biggest effect first, whether up or down
    return out[:top]


GOOD_FIT = 0.90  # "best match" = the biggest room predicted to sell at least this share of tickets


def rank_cities(listeners, price, weekend, room):
    """Predicted % sold for the same show (same room size) in every city, highest first."""
    rows = []  # we'll add one dictionary per city
    for _, city_row in cities.iterrows():  # iterrows() gives (row number, row); _ means "we don't need the number"
        pct = float(predict_city(city_row, listeners, np.array([room]), price, weekend)[0])  # one room size
        rows.append({"label": city_row["label"], "city": city_row["city"], "state": city_row["state"],
                     "pct": int(round(pct * 100)), "bar": pct * 100})  # bar length = % sold
    rows.sort(key=lambda r: r["bar"], reverse=True)  # highest % first (lambda = tiny one-line function)
    return rows


def fit_label(pct):
    """Plain-language fit of a room, from its predicted % sold."""
    if pct >= 0.97:
        return "Sellout likely"  # nearly every ticket sells: a bigger room might work too
    if pct >= 0.80:
        return "Good fit"  # most tickets sell
    return "Hard to fill"  # lots of empty seats expected


def venue_plan(city_label, listeners, price, weekend):
    """Predicted % sold at every venue in one city, plus the best match.

    Best match = the BIGGEST room predicted to sell at least 90% (the largest room you can still
    nearly fill). If no room reaches 90%, it's the room with the highest predicted %.
    """
    city_row = cities[cities["label"] == city_label].iloc[0]  # the city's facts (one row)
    rooms = venues[venues["label"] == city_label]  # real venues for this city (empty for most cities)
    real = len(rooms) > 0  # True if we have a real venue list here
    if real:
        rooms = rooms.sort_values("capacity")  # smallest room first
        names, caps = list(rooms["venue"]), rooms["capacity"].to_numpy()  # .to_numpy() turns a column into an array
        sources = list(rooms["source_url"])
        # Show the suburb when a venue is outside the main city (e.g. "Decatur" for an Atlanta-metro venue)
        places = [loc if loc != city_row["city"] else "" for loc in rooms["location"]]
        estimated = list(rooms["estimated"])  # True for rows whose capacity is our estimate
        bases = list(rooms["estimate_basis"])  # why we picked that estimate
    else:  # no list: compare generic room sizes instead
        caps = np.array(SIZE_TIERS)
        names = [f"A {c:,}-seat room" for c in SIZE_TIERS]
        sources = [""] * len(SIZE_TIERS)
        places = [""] * len(SIZE_TIERS)
        estimated = [False] * len(SIZE_TIERS)  # generic sizes aren't estimates of a real venue
        bases = [""] * len(SIZE_TIERS)

    pcts = predict_city(city_row, listeners, caps, price, weekend)  # pct_sold at each venue's capacity (0 to 1)
    good = np.where(pcts >= GOOD_FIT)[0]  # positions of rooms predicted to sell at least 90%
    best = int(good[np.argmax(caps[good])]) if len(good) else int(np.argmax(pcts))  # biggest such room, else highest %
    options = [{  # one dictionary per venue, for the table on the page
        "name": n, "capacity": int(c), "source": s, "place": pl, "fit": fit_label(p),
        "pct": int(round(p * 100)),  # predicted % sold as a whole number, e.g. 0.874 -> 87
        "best": i == best, "beyond_model": c > MODEL_MAX_CAPACITY,  # flag rooms bigger than anything in training
        "estimated": bool(e), "basis": b,  # is this capacity our estimate, and why
    } for i, (n, c, s, pl, p, e, b) in enumerate(zip(names, caps, sources, places, pcts, estimated, bases))]
    no_capacity = list(unpublished.loc[unpublished["label"] == city_label, "venue"])  # venues we know of but can't size
    return {
        "city": city_label, "real": real, "reached_goal": len(good) > 0,
        "best": options[best], "options": options, "no_capacity": no_capacity,
        "factors": main_factors(city_row, listeners, int(caps[best]), price, weekend),  # why the best match gets its %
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
        "room": source.get("room", "").strip() or DEFAULTS["room"],  # blank -> the default 1,000 seats
    }
    if not form["use_price"] and not form["price"]:  # a greyed-out box isn't sent, so it arrives empty
        form["price"] = DEFAULTS["price"]  # refill it, so turning the toggle back on shows a price
    listeners = to_number(form["listeners"])  # convert each text box to a number (or None)
    room = to_number(form["room"])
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
            error = f"\"{form['artist']}\" isn't in our artist list (kworb, about 500,000+ listeners). Type their Spotify monthly listeners in the listeners box."
        else:  # no artist and no count
            error = "Enter an artist (500,000+ Spotify listeners), or type their Spotify monthly listeners. CrowdCast won't guess this one."
    elif room is None or not 50 <= room <= 110000:  # the model has seen rooms from about 100 to 106,000
        error = "Enter a room size between 50 and 110,000 seats."
    elif form["use_price"] and (price is None or price < 0):  # elif = "otherwise, if"; only checked when the toggle is on
        error = "Enter a ticket price of $0 or more, or turn the price toggle off."
    else:  # every input is valid
        form["listeners_text"] = f"{int(listeners):,}"  # e.g. "1,250,000", shown in the results summary
        form["room_seats"] = int(room)  # whole seats, used by the ranking
        # Toggle off: send a blank (np.nan) and let the model's imputer fill in the typical price
        model_price = price if form["use_price"] else np.nan
        form["price_text"] = f"${price:,.0f}" if form["use_price"] else f"typical price (${TYPICAL_PRICE:.0f})"  # for the summary line
    return form, listeners, model_price, error, lookup_note


def show_params(form):
    """The show details as URL settings, so a link to another page carries the same show along."""
    params = {"artist": form["artist"], "listeners": form["listeners"], "price": form["price"], "room": form["room"]}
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
            results = rank_cities(listeners, model_price, form["weekend"], form["room_seats"])  # all 27 cities, highest % first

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

    results = rank_cities(listeners, model_price, form["weekend"], form["room_seats"])  # needed to say "#3 of 27 cities"
    for position, row in enumerate(results, start=1):  # enumerate counts 1, 2, 3... alongside each row
        if row["label"] == form["city"]:  # this is the picked city
            pick = dict(row, rank=position, total=len(results))  # copy the row and add rank info
            break  # found it, stop looping
    plan = venue_plan(form["city"], listeners, model_price, form["weekend"])  # best match venue + % sold at every venue
    return render_template("city.html", form=form, pick=pick, plan=plan, city_options=CITY_OPTIONS,
                           show_params=show_params(form))


if __name__ == "__main__":  # only true when you run "python app.py" directly
    app.run(debug=True)  # debug=True: auto-restarts on code changes and shows errors. Local use only, never on a public server
