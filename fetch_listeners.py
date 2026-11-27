"""
Download kworb.net's "Spotify Top Artists by Monthly Listeners" pages into one table.

Run once:  python fetch_listeners.py
Writes data/kworb_listeners.csv (rank, artist, spotify_listeners, retrieved).
artists.csv only has the top 1,000; these pages go much deeper (down to roughly
500,000 listeners), which covers mid-size touring acts like Billy Strings or Goose.
"""

import re  # pattern matching, to pull rows out of the page's HTML
import time  # pauses between pages
import datetime  # today's date, recorded with the snapshot
import html  # html.unescape turns "&amp;" back into "&"
import pandas as pd
import requests

HEADERS = {"User-Agent": "CrowdCast-student-project/1.0"}  # identify the script politely
# One table row looks like: <tr><td>2502</td><td class="text"><div><a href="...">Jay Trak</a></div></td><td>5,972,456</td>
ROW = re.compile(r"<tr><td>(\d+)</td><td class=\"text\"><div><a [^>]*>([^<]+)</a></div></td><td>([\d,]+)</td>")

rows = []
for page in range(1, 12):  # pages 1 to 11 (range stops before 12)
    url = "https://kworb.net/spotify/listeners.html" if page == 1 else f"https://kworb.net/spotify/listeners{page}.html"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code != 200:  # page doesn't exist (past the end of the list): stop
        print(f"  page {page}: status {r.status_code}, stopping")
        break
    r.encoding = "utf-8"  # the page is UTF-8; without this, requests guesses wrong and "Jhené" becomes "JhenÃ©"
    found = ROW.findall(r.text)  # list of (rank, name, listeners) tuples
    rows += [{"rank": int(k), "artist": html.unescape(n), "spotify_listeners": int(l.replace(",", ""))} for k, n, l in found]
    print(f"  page {page}: {len(found)} artists, lowest {found[-1][2] if found else '-'} listeners")
    time.sleep(1)  # be polite

out = pd.DataFrame(rows)
out["retrieved"] = datetime.date.today().isoformat()  # e.g. "2026-11-27"
out.to_csv("data/kworb_listeners.csv", index=False)
print(f"Saved {len(out)} artists")
