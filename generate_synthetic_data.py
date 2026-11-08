"""
CrowdCast: synthetic concert dataset generator
================================================

PRACTICE DATA ONLY. Every row is made up. Do not present results from this
data as real-world findings.

Why this exists: real % sold data for 100 to 2,000 capacity venues is not
publicly available, so we build the full pipeline (load, clean, train, predict)
on fake data that follows realistic rules. When real data arrives, it replaces
synthetic_shows.csv and the same pipeline code runs on it.

How the fake world works (the "secret formula")
-----------------------------------------------
Think like a booking team: a show sells well when there are enough LOCAL FANS
who are WILLING TO PAY to fill the room.

1. Local fans = artist's listeners x share of the US who live in that metro,
   boosted by college students (students go to more shows).
2. Demand = local fans x how many of them actually buy a ticket, adjusted for:
     - ticket price   (higher price = fewer buyers)
     - weekend        (Fri/Sat shows draw ~15% more buyers)
     - show time      (very early or very late starts hurt)
3. % sold = how much of the room that demand fills. It curves toward 100%
   (a sellout) instead of going past it.
4. Noise: real shows have luck (weather, a competing event, a viral TikTok),
   so every show gets a random bump up or down.

The relationships are tangled on purpose, like real life:
  - Bigger artists get booked into bigger rooms (so capacity and listeners move together)
  - Bigger artists charge more (so price and listeners move together)
That makes it harder for a model to tell which factor really matters, which is
a real problem you will face with real data too.

To regenerate the CSV: run this file. The random "seed" makes the output
identical every time, so results are reproducible.
"""

import numpy as np
import pandas as pd

SEED = 42          # same seed = same "random" data every run
N_SHOWS = 1500     # number of rows (one row per show)
N_ARTISTS = 150

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Southeast cities: (city, state, approx metro population, approx college
# students within ~25 miles). Rough estimates for realism, not exact figures.
# ---------------------------------------------------------------------------
CITIES = [
    ("Atlanta", "GA", 6_300_000, 80_000),
    ("Athens", "GA", 220_000, 42_000),
    ("Savannah", "GA", 420_000, 15_000),
    ("Charlotte", "NC", 2_800_000, 45_000),
    ("Raleigh", "NC", 1_500_000, 60_000),
    ("Durham", "NC", 600_000, 55_000),
    ("Asheville", "NC", 470_000, 8_000),
    ("Wilmington", "NC", 300_000, 18_000),
    ("Greenville", "SC", 950_000, 35_000),
    ("Columbia", "SC", 850_000, 45_000),
    ("Charleston", "SC", 850_000, 25_000),
    ("Nashville", "TN", 2_100_000, 50_000),
    ("Knoxville", "TN", 900_000, 35_000),
    ("Chattanooga", "TN", 570_000, 12_000),
    ("Memphis", "TN", 1_300_000, 30_000),
    ("Birmingham", "AL", 1_100_000, 30_000),
    ("Tuscaloosa", "AL", 270_000, 38_000),
    ("Auburn", "AL", 180_000, 31_000),
    ("New Orleans", "LA", 1_000_000, 40_000),
    ("Jacksonville", "FL", 1_700_000, 30_000),
    ("Tallahassee", "FL", 390_000, 65_000),
    ("Gainesville", "FL", 350_000, 55_000),
    ("Orlando", "FL", 2_800_000, 70_000),
    ("Tampa", "FL", 3_300_000, 55_000),
    ("Louisville", "KY", 1_400_000, 25_000),
    ("Lexington", "KY", 520_000, 30_000),
    ("Richmond", "VA", 1_300_000, 35_000),
    ("Oxford", "MS", 60_000, 20_000),
]
cities = pd.DataFrame(CITIES, columns=["city", "state", "metro_population",
                                       "college_students_nearby"])

# ---------------------------------------------------------------------------
# Artists. Listener counts are heavily skewed: lots of small artists, few big
# ones. A log-normal distribution produces exactly that shape.
# ---------------------------------------------------------------------------
artist_listeners = rng.lognormal(mean=np.log(80_000), sigma=1.1, size=N_ARTISTS)
artist_listeners = np.clip(artist_listeners, 5_000, 1_500_000).round().astype(int)
artists = pd.DataFrame({
    "artist_id": [f"artist_{i:03d}" for i in range(1, N_ARTISTS + 1)],
    "artist_listeners": artist_listeners,
})

# ---------------------------------------------------------------------------
# Shows: pair a random artist with a random city.
# Bigger cities host more shows, so cities are picked in proportion to size.
# ---------------------------------------------------------------------------
city_weights = np.sqrt(cities["metro_population"])
city_weights = city_weights / city_weights.sum()

show_artist = artists.sample(n=N_SHOWS, replace=True, random_state=SEED).reset_index(drop=True)
show_city = cities.sample(n=N_SHOWS, replace=True, weights=city_weights,
                          random_state=SEED + 1).reset_index(drop=True)
df = pd.concat([show_artist, show_city], axis=1)
df.insert(0, "show_id", [f"show_{i:04d}" for i in range(1, N_SHOWS + 1)])

listeners = df["artist_listeners"].to_numpy()

# Venue capacity: agents book rooms sized to the artist's draw, with variety.
target_capacity = 120 * (listeners / 10_000) ** 0.6
venue_capacity = target_capacity * rng.lognormal(0, 0.45, N_SHOWS)
df["venue_capacity"] = (np.clip(venue_capacity, 100, 2_000) / 10).round().astype(int) * 10

# Ticket price: bigger artists charge more. Rounded to whole dollars.
ticket_price = 12 + 9 * np.log10(listeners / 5_000) + rng.normal(0, 5, N_SHOWS)
df["ticket_price"] = np.clip(ticket_price, 10, 60).round().astype(int)

# Weekend: about 45% of club shows land on Fri/Sat.
df["is_weekend"] = (rng.random(N_SHOWS) < 0.45).astype(int)

# Show start time (24-hr clock, 20.5 = 8:30pm), in half-hour steps.
show_time = rng.normal(20.5, 1.0, N_SHOWS)
df["show_time"] = np.clip(np.round(show_time * 2) / 2, 17, 23)

# ---------------------------------------------------------------------------
# THE SECRET FORMULA: how % sold is decided
# ---------------------------------------------------------------------------
US_POPULATION = 330_000_000
US_SHARE_OF_LISTENERS = 0.35   # Last.fm listeners are global; ~35% in the US

# 1. Local fans
metro_share = df["metro_population"] / US_POPULATION
college_boost = 1 + 1.5 * df["college_students_nearby"] / (df["college_students_nearby"] + 40_000)
local_fans = listeners * US_SHARE_OF_LISTENERS * metro_share * college_boost

# 2. Demand (people who would buy a ticket)
BUY_RATE = 3.0                                         # tuning constant
price_effect = (df["ticket_price"] / 25) ** -0.7       # higher price, fewer buyers
weekend_effect = np.where(df["is_weekend"] == 1, 1.15, 1.0)   # +15% on Fri/Sat
hours_off_prime = np.maximum(np.abs(df["show_time"] - 20.5) - 1.0, 0)
time_effect = np.exp(-0.25 * hours_off_prime)          # far from ~8:30pm hurts

demand = BUY_RATE * local_fans * price_effect * weekend_effect * time_effect

# 4. Noise: each show gets lucky or unlucky
demand = demand * rng.lognormal(0, 0.35, N_SHOWS)

# 3. % sold: curves toward a sellout, can never pass 100%
pct = 1 - np.exp(-demand / df["venue_capacity"])

# Turn into whole tickets, then recompute pct_sold from them so they match.
df["tickets_sold"] = np.minimum(np.round(pct * df["venue_capacity"]),
                                df["venue_capacity"]).astype(int)
df["pct_sold"] = (df["tickets_sold"] / df["venue_capacity"]).round(3)

# ---------------------------------------------------------------------------
# Save. Column order follows the data dictionary in main.py.
# ---------------------------------------------------------------------------
df = df[["show_id", "artist_id", "city", "state",
         "artist_listeners", "venue_capacity", "ticket_price",
         "metro_population", "college_students_nearby",
         "is_weekend", "show_time",
         "tickets_sold", "pct_sold"]]

df.to_csv("synthetic_shows.csv", index=False)
print(f"Saved synthetic_shows.csv: {len(df)} rows, {len(df.columns)} columns")
print(df["pct_sold"].describe().round(3))
