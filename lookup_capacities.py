"""
Look up venue capacities on Wikipedia for every venue in pollstar_raw.csv.

Run once:  python lookup_capacities.py
Writes data/venue_capacity_candidates.csv: one row per venue with the Wikipedia
article it found and the raw "capacity" text from that article's infobox.
These are CANDIDATES. A person checks them (see venue_capacities.csv) before use,
because many venues list several capacities (seated, standing, outdoor, stage setup).
"""

import os  # checks whether the output file already exists
import re  # regular expressions: patterns for finding text like "capacity = 18,000"
import time  # time.sleep pauses between requests, to be polite to Wikipedia
import pandas as pd  # tables
import requests  # sends web requests (like a browser, but from Python)

API = "https://en.wikipedia.org/w/api.php"  # Wikipedia's official API address
HEADERS = {"User-Agent": "CrowdCast-student-project/1.0"}  # Wikipedia asks scripts to identify themselves

raw = pd.read_csv("pollstar_raw.csv")  # the 380 real shows
venues = raw[["venue", "city", "state", "tier"]].drop_duplicates(["venue", "city"])  # one row per venue


def get_json(params):
    """Ask the Wikipedia API; if it says 429 (too many requests), wait and retry up to 6 times."""
    for attempt in range(6):  # range(6) = tries 0 to 5
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 429:  # rate limited: back off, waiting longer each time
            time.sleep(15 * (attempt + 1))  # 15s, 30s, 45s ...
            continue  # go back to the top of the loop and try again
        return r.json()  # any other answer: turn the JSON text into a Python dictionary
    raise RuntimeError("Wikipedia kept saying 429 (too many requests)")  # give up loudly, never silently


def lookup(query):
    """ONE request: find the top search result AND get its first section's source text."""
    params = {"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 1,  # top search hit
              "prop": "revisions", "rvprop": "content", "rvsection": 0, "rvslots": "main",  # its first section
              "format": "json", "formatversion": 2, "redirects": 1}
    pages = get_json(params).get("query", {}).get("pages", [])  # .get(..., default) avoids a crash when nothing matched
    if not pages:
        return "", ""
    page = pages[0]
    text = page["revisions"][0]["slots"]["main"]["content"]  # the article's wiki source text
    match = re.search(r"\|\s*capacity\s*=\s*(.+)", text, flags=re.IGNORECASE)  # the line "| capacity = ..."
    return page["title"], (match.group(1).strip()[:300] if match else "")  # group(1) = the part after "="


OUT = "data/venue_capacity_candidates.csv"
# Resume: if an earlier run saved some venues, skip them (so a stopped run never loses work)
done = pd.read_csv(OUT, keep_default_na=False) if os.path.exists(OUT) else pd.DataFrame()
rows = done.to_dict("records")  # list of dictionaries, one per venue already looked up
seen = {(r["venue"], r["city"]) for r in rows}

for i, (_, v) in enumerate(venues.iterrows(), start=1):  # one Wikipedia request per venue
    if (v["venue"], v["city"]) in seen:
        continue  # already looked up in an earlier run
    title, cap_text = lookup(f"{v['venue']} {v['city']}")  # include the city to avoid same-name venues
    rows.append({"venue": v["venue"], "city": v["city"], "state": v["state"], "tier": v["tier"],
                 "wiki_title": title, "capacity_text": cap_text})
    pd.DataFrame(rows).to_csv(OUT, index=False)  # save after EVERY venue
    print(f"  {i} of {len(venues)}: {v['venue']} -> {title or '(no match)'}", flush=True)  # flush = print right now
    time.sleep(2)  # 2-second pause between venues to stay under Wikipedia's limit

out = pd.DataFrame(rows)
print(f"Saved {len(out)} venues; {(out['capacity_text'] != '').sum()} have an infobox capacity")
