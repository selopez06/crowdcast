# CrowdCast data sources

Where every column in `crowdcast_real_shows.csv` comes from. Rows with `data_source = synthetic` are generated (see `generate_synthetic_data.py`); everything below applies to real rows.

## How the file is rebuilt

Run these in order (each one is repeatable):

1. `python fetch_listeners.py`: kworb listener snapshot into `data/kworb_listeners.csv`
2. `python lookup_capacities.py`: Wikipedia capacity candidates into `data/venue_capacity_candidates.csv` (slow: Wikipedia rate-limits scripts; it resumes if stopped)
3. `python review_capacities.py`: checked capacities into `venue_capacities.csv`
4. `python build_real_data.py`: builds `crowdcast_real_shows.csv` (the first version is kept in `data/crowdcast_real_shows_v1_backup.csv`)
5. `python train_model.py`: trains, compares and saves the model (`model_report.json` has the scores)

## Shows (tickets, gross, dates)

- **Source:** Pollstar weekly charts ("Hot Tickets" until May 2024, then "Top Shows"), free posts on news.pollstar.com. All 51 weekly posts of 2024. Each row's exact page is in `source_url`. Raw rows are in `pollstar_raw.csv`.
- Each post lists the top 5 grossing engagements in 4 capacity tiers (More than 15,000; 10,001 to 15,000; 5,001 to 10,000; 5,000 or Less). Worldwide; CrowdCast keeps **US music concerts only**.
- **Left out on purpose:** theater (Broadway tours), comedy, family shows (Disney On Ice, monster trucks), sports, podcasts, tribute acts, multi-artist festival events, Puerto Rico (no matching Census metro data), one duplicate (Goose at Salt Shed, listed two weeks), and one row with a clear typo (Ado: average price below the lowest ticket price).
- Pollstar pages block scripts, so rows were read with a web reading tool and typed into `pollstar_raw.csv`. Spot-check a few against the pages before citing them.
- **Selection bias:** these are top sellers, so real rows lean toward successful shows.

## Calculated from Pollstar

- `pct_sold` = tickets_sold / (venue_capacity x num_shows)
- `ticket_price` = gross / tickets_sold (average price paid)
- `is_weekend` = 1 if any date in the run is a Friday or Saturday. The year comes from the chart's publish date, so December shows in a January chart count as the previous year.
- Rows above 115% sold are dropped (6 rows): the capacity can't match that show (for example a different stage at the same address).

## venue_capacity

- `venue_capacities.csv` has one checked capacity per venue, with `capacity_source` and `capacity_note`. Rules, in order:
  1. The 22 venues from the first dataset keep the capacity already checked (Wikipedia infobox, article text, or the venue's own announcement).
  2. Every other venue gets a reviewed concert or listed capacity. If Wikipedia's infobox agrees within 20%, the article is the source (131 venues). Otherwise the source says "CrowdCast review" and the note gives Wikipedia's number when there is one (48 venues).
  3. A value outside the venue's Pollstar size group is moved to the group's edge, with a note (11 venues).
- **Stadiums:** the listed capacity is for sports; concert setups block seats behind the stage, so stadium `pct_sold` comes out low. Every stadium row says so.
- Fairgrounds, festival grounds and a few outdoor stages have rough capacities (noted).

## artist_listeners

- **Source:** kworb.net "Spotify Top Artists by Monthly Listeners", pages 1 to 11, retrieved Nov 27, 2026 (`data/kworb_listeners.csv`, 24,898 artists down to about 500,000 listeners).
- Matched by exact name, ignoring capitals, accents and "&" vs "and". Co-bills ("Billy Joel / Sting") use the first-listed artist. A few billing names map to their profile (for example "Bruce Springsteen & The E Street Band" to "Bruce Springsteen").
- Blank (and dropped from training) when the artist isn't on kworb's list: 23 real rows, including Phish, Goose and Dead & Company, and "mike." (several artists share the name).
- **Caveat:** the snapshot is from 2026, not from the date of each show. An artist who grew in 2025 looks bigger than they were when they played.

## metro_population and metro_college_students

- **Source:** US Census Bureau, American Community Survey (ACS) 2024 1-year estimates, table-based summary file: https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/1YRData/ (copies in `data/census/`)
- `metro_population`: table B01003, column `B01003_E001`.
- `metro_college_students`: table B14001, `B14001_E008` (undergraduate) + `B14001_E009` (graduate or professional).
- Metro names come from the same release's geography list (`Geos20241YR.txt`, metro rows saved as `data/census/metro_names.txt`).
- Geography: Metropolitan and Micropolitan Statistical Areas by CBSA code (GEO_ID `310M700US` + code, e.g. Atlanta = `310M700US12060`). Each venue is assigned to the Census metro it sits in (e.g. Rosemont to Chicago, Morrison to Denver); the full list is `METRO_CITY` in `build_real_data.py`.
- 4 small places aren't in the 1-year release (Deadwood SD, Starkville MS, Stateline NV, Darien Center NY), so their numbers are blank.
- Check: every real Southeast row's numbers match the app's `cities.csv` exactly.
- **Caveat:** survey estimates with margins of error (the `_M` columns, not kept).

## market_tickets_sold

- **Source:** Pollstar Concert Market Rankings chart (PDF): https://data.pollstar.com/Chart/2025/08/122324_cmr.chart_1042.pdf
- Copied from the "Tickets Sold" column for each Pollstar market. New rows reuse the values from the first dataset by metro; other metros are blank (about half of real rows).
- **Not used by the model** since Nov 27: with so many blanks, the imputer gave small college towns a big-city value and pushed them to the top of every ranking. Kept in the file in case more market data is added later.
- **To do:** confirm the PDF's reporting period before citing it.
