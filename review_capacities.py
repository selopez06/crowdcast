"""
Make venue_capacities.csv: one checked capacity per venue, with where it came from.

Run after lookup_capacities.py:  python review_capacities.py
How each capacity is decided (in this order):
 1. The original 22 venues keep the capacity and source already checked for the first dataset.
 2. Every other venue gets a REVIEWED value: its usual concert or listed capacity, checked by hand.
 3. If Wikipedia's infobox (from lookup_capacities.py) agrees within 20%, its article is the source.
    If it disagrees, the note says what Wikipedia lists, so a person can see the difference.
 4. Pollstar puts every show in a size group (T1 over 15,000; T2 10,001-15,000; T3 5,001-10,000;
    T4 5,000 or less). A value outside that venue's group is moved to the group's edge, with a note.
Stadiums: the listed capacity is for sports. Concert setups block seats behind the stage, so stadium
pct_sold values come out low. That is noted on every stadium row.
"""

import re
import pandas as pd

TIER_RANGE = {"T1": (15001, None), "T2": (10001, 15000), "T3": (5001, 10000), "T4": (None, 5000)}  # None = no limit
STADIUMS = {"AT&T Stadium", "Acrisure Stadium", "Alamodome", "Allegiant Stadium", "American Family Field",
            "Bank of America Stadium", "Beaver Stadium", "Busch Stadium", "Camping World Stadium", "Citizens Bank Park",
            "Commanders Field", "Coors Field", "Empower Field at Mile High", "EverBank Stadium", "Fenway Park",
            "Ford Field", "GEHA Field at Arrowhead Stadium", "Gillette Stadium", "Highmark Stadium", "Huntington Bank Field",
            "Jack Trice Stadium", "Levi's Stadium", "Lincoln Financial Field", "Lucas Oil Stadium", "Lumen Field",
            "Mercedes-Benz Stadium", "MetLife Stadium", "NRG Stadium", "Nationals Park", "Nissan Stadium",
            "Oriole Park at Camden Yards", "Paycor Stadium", "Petco Park", "Raymond James Stadium", "SoFi Stadium",
            "Soldier Field", "State Farm Stadium", "T-Mobile Park", "U.S. Bank Stadium", "Wrigley Field",
            "Hersheypark Stadium", "Dudy Noble Field", "Fifth Third Bank Stadium"}
ROUGH = {"Golden Gate Park", "Jones County Fairgrounds", "Porter County Fairgrounds", "Florida Strawberry Festival Grounds",
         "York State Fair Grandstand", "Lake Tahoe Outdoor Arena at Harveys", "The BayCare Sound", "The Sound Amphitheatre",
         "Salvage Station", "Coffee Butler Amphitheater", "Big Sky Brewing Company Amphitheater"}  # no reliable published number

REVIEWED = {  # venue -> usual concert or listed capacity (checked by hand)
    "AT&T Stadium": 80000, "Acrisure Arena": 11000, "Acrisure Stadium": 68400, "Alamodome": 64000, "Allegiant Stadium": 65000,
    "Allen County War Memorial Coliseum": 13000, "Allstate Arena": 18500, "Alpine Valley Music Theatre": 37000,
    "American Airlines Center": 20000, "American Family Field": 41900, "Ameris Bank Amphitheatre": 12000,
    "Angel of the Winds Arena": 10000, "Bank of America Stadium": 74867, "BankNH Pavilion": 9000,
    "BankPlus Amphitheater at Snowden Grove": 10000, "Barclays Center": 19000, "Beaver Stadium": 106572,
    "Berglund Center": 10500, "Big Sky Brewing Company Amphitheater": 4000, "Bill Graham Civic Auditorium": 8500,
    "Billy Bob's Texas": 6000, "Brandon Amphitheater": 8000, "Broadmoor World Arena": 8000, "Brookshire Grocery Arena": 14000,
    "Bryce Jordan Center": 15261, "Busch Stadium": 45494, "CCNB Amphitheatre at Heritage Park": 15000, "CFG Bank Arena": 14000,
    "Cable Dahmer Arena": 7500, "Cajundome": 13500, "Camping World Stadium": 65000, "Capital One Arena": 20000,
    "Chaifetz Arena": 10600, "Chase Center": 18064, "Citizens Bank Park": 42792, "Citizens House of Blues Boston": 2425,
    "Climate Pledge Arena": 18100, "Coastal Credit Union Music Park at Walnut Creek": 20000, "Coffee Butler Amphitheater": 3500,
    "Commanders Field": 67617, "Cook's Garage": 10000, "Coors Field": 50144, "Crypto.com Arena": 20000,
    "Daily's Place Amphitheater": 5500, "Darien Lake Performing Arts Center": 21800, "Deadwood Mountain Grand Event Center": 3000,
    "Dickies Arena": 14000, "Dolby Live at Park MGM": 5200, "Dudy Noble Field": 15000, "EagleBank Arena": 10000,
    "Empower Field at Mile High": 76125, "Enmarket Arena": 9500, "EverBank Stadium": 67814, "ExploreAsheville.com Arena": 7654,
    "Fenway Park": 37755, "Fifth Third Bank Stadium": 8300, "First Interstate Arena at MetraPark": 10000,
    "FirstBank Amphitheater": 4500, "Florida Strawberry Festival Grounds": 10000, "Ford Field": 65000, "Ford Park Arena": 8000,
    "Frost Amphitheatre": 8000, "GEHA Field at Arrowhead Stadium": 76416, "Gas South Arena": 13000,
    "Germania Insurance Amphitheater": 14000, "Gillette Stadium": 65878, "Golden Gate Park": 55000,
    "Greek Theatre at UC Berkeley": 8500, "Hard Rock Live at Seminole Hard Rock Hotel & Casino": 7000,
    "Harrah's Cherokee Center": 7200, "Hayden Homes Amphitheater": 8000, "Hero Arena at Mountain America Center": 5500,
    "Hersheypark Stadium": 30000, "Highmark Stadium": 71608, "Hollywood Bowl": 17500, "Huntington Bank Field": 67431,
    "INTRUST Bank Arena": 15004, "Intuit Dome": 18000, "Isleta Amphitheater": 15000, "Jack Trice Stadium": 61500,
    "Jones County Fairgrounds": 15000, "KFC Yum! Center": 22090, "Kaseya Center": 19600, "Kia Center": 18846,
    "Kia Forum": 17500, "Lake Tahoe Outdoor Arena at Harveys": 7500, "Lawrence Joel Veterans Memorial Coliseum": 14000,
    "Levi's Stadium": 68500, "Lincoln Financial Field": 69796, "Lucas Oil Stadium": 67000, "Lumen Field": 68740,
    "MGM Grand Garden Arena": 16800, "MGM Music Hall at Fenway": 5009, "MVP Arena": 17500, "Madison Square Garden": 19500,
    "Mercedes-Benz Amphitheater": 7470, "Mercedes-Benz Stadium": 71000, "Merriweather Post Pavilion": 19319,
    "MetLife Stadium": 82500, "Mississippi Coast Coliseum": 11500, "Mohegan Sun Arena": 10000,
    "Mohegan Sun Arena at Casey Plaza": 10000, "Moody Center": 15000, "NRG Stadium": 72220, "Nationals Park": 41339,
    "Nissan Stadium": 69143, "Oak Mountain Amphitheatre": 10500, "Oakland Arena": 19596, "Oriole Park at Camden Yards": 45971,
    "Orion Amphitheater": 8000, "Orleans Arena": 9500, "PPL Center": 10000, "Pacific Amphitheatre": 8500,
    "Paycom Center": 18203, "Paycor Stadium": 65515, "Peacock Theater": 7100, "Pechanga Arena": 14000, "Petco Park": 40209,
    "Petersen Events Center": 12508, "Porter County Fairgrounds": 10000, "Propst Arena": 7000, "Prudential Center": 19500,
    "RV Inn Style Resorts Amphitheater": 18000, "Radio City Music Hall": 5960, "Raymond James Stadium": 65618,
    "Red Rocks Amphitheatre": 9525, "Salvage Station": 3000, "Santander Arena": 9000, "SoFi Stadium": 70240,
    "Soldier Field": 61500, "Sphere": 18600, "Spokane Arena": 12638, "State Farm Stadium": 63400, "T-Mobile Arena": 20000,
    "T-Mobile Park": 47929, "TD Garden": 19580, "Tacoma Dome": 21000, "The Anthem": 6000, "The BayCare Sound": 7500,
    "The Sound Amphitheatre": 7500, "The Cynthia Woods Mitchell Pavilion": 16500, "The Oncenter Crouse Hinds Theatre": 2117,
    "The Rady Shell at Jacobs Park": 10000, "Theater at Madison Square Garden": 5600, "Toyota Arena": 11000,
    "Toyota Pavilion at Concord": 12500, "U.S. Bank Stadium": 66860, "UBS Arena": 17000, "UTEP Don Haskins Center": 12000,
    "United Center": 23500, "Utah First Credit Union Amphitheatre": 20000, "Van Andel Arena": 12000,
    "Vibrant Arena at The Mark": 12000, "VyStar Veterans Memorial Arena": 15000, "Walmart AMP": 11000,
    "Wrigley Field": 41649, "Xcel Energy Center": 20000, "York State Fair Grandstand": 13000,
}
OLD_NAME = {"Rosemont (Ill.) Theatre": "Rosemont Theatre", "The Salt Shed – Outdoor": "The Salt Shed - Outdoor"}  # old -> new spelling


def first_number(text):
    """'18,000 (concerts)<br>16,500 (hockey)' -> 18000. The first number of 3+ digits, or None."""
    m = re.search(r"\d{1,3}(?:,\d{3})+|\d{3,6}", str(text))  # 18,000 or 18000
    return int(m.group().replace(",", "")) if m else None


raw = pd.read_csv("pollstar_raw.csv")
venues = raw.groupby(["venue", "city"])["tier"].agg(lambda t: "".join(sorted(set(t)))).reset_index()  # e.g. "T2T3"
wiki = pd.read_csv("data/venue_capacity_candidates.csv", keep_default_na=False)
def simple(name):
    """Letters and digits only, so a garbled dash or apostrophe in the old file can't stop a match."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


old = pd.read_csv("data/crowdcast_real_shows_v1_backup.csv", encoding_errors="replace")
old = old[old["data_source"] != "synthetic"].drop_duplicates("venue")
old["venue"] = old["venue"].replace(OLD_NAME)
old_cap = {simple(v): (c, s) for v, c, s in zip(old["venue"], old["venue_capacity"], old["capacity_source"])}

rows = []
for _, v in venues.iterrows():
    name, notes = v["venue"], []
    w = wiki[(wiki["venue"] == name) & (wiki["city"] == v["city"])]
    w_title = w["wiki_title"].iloc[0] if len(w) else ""
    w_cap = first_number(w["capacity_text"].iloc[0]) if len(w) else None
    w_url = "https://en.wikipedia.org/wiki/" + w_title.replace(" ", "_") if w_title else ""
    if simple(name) in old_cap:  # rule 1: already checked for the first dataset
        cap, source = int(old_cap[simple(name)][0]), old_cap[simple(name)][1]
    else:  # rule 2 and 3
        cap = REVIEWED[name]
        if w_cap and abs(w_cap - cap) / cap <= 0.20:
            source = w_url  # Wikipedia agrees, so it's the citation
        else:
            source = "CrowdCast review (typical concert capacity)"
            if w_cap:
                notes.append(f"Wikipedia ({w_title}) lists {w_cap:,}")
    lo_hi = TIER_RANGE[v["tier"]] if len(v["tier"]) == 2 else (None, None)  # rule 4 (skip venues in two groups)
    lo, hi = lo_hi
    if lo and cap < lo:
        notes.append(f"raised from {cap:,} to Pollstar size group minimum")
        cap = lo
    if hi and cap > hi:
        notes.append(f"lowered from {cap:,} to Pollstar size group maximum")
        cap = hi
    if name in STADIUMS:
        notes.append("stadium: sports capacity, concert setups are smaller")
    if name in ROUGH:
        notes.append("rough capacity (no reliable published number)")
    rows.append({"venue": name, "city": v["city"], "venue_capacity": cap, "capacity_source": source,
                 "capacity_note": "; ".join(notes)})

out = pd.DataFrame(rows)
out.to_csv("venue_capacities.csv", index=False)
print(f"Saved venue_capacities.csv: {len(out)} venues")
print(f"  cited to Wikipedia: {out['capacity_source'].str.contains('wikipedia').sum()}, "
      f"from the first dataset: {sum(simple(n) in old_cap for n in out['venue'])}, "
      f"reviewed only: {(out['capacity_source'] == 'CrowdCast review (typical concert capacity)').sum()}")
print(f"  moved to a Pollstar size-group edge: {out['capacity_note'].str.contains('size group').sum()}")
