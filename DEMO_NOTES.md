# CrowdCast: Demo Day notes

What the model does, how well it does it, and what to say about its limits. Numbers come from `model_report.json` (rebuilt by `python train_model.py`).

## The data

- **374 real concerts** from Pollstar's 2024 weekly charts (all 51 weeks, US music shows only) + **150 synthetic** small-venue shows = 524 rows, **71% real**.
- 351 real rows have a Spotify listener count and are used for training.
- Real rows cover every size, from theaters to stadiums. Synthetic rows cover 100 to 1,880 seats.
- Sources for every column: `DATA_SOURCES.md`.

## How the model was tested

- **Split by artist:** 20% of real artists (34 artists, 68 shows) are held out, so the model is tested on artists it has never seen. Synthetic rows are never in the test set.
- **5-fold cross-validation by artist** on real rows, for a steadier score than one small test set.
- **MAE** = on average, how many percentage points the prediction is off.

| Model | Test MAE | 5-fold CV MAE | Obeys "bigger room is harder to fill" |
|---|---|---|---|
| Guess the average every time | 14.7 pts | | |
| Linear regression (baseline) | 14.5 | 12.3 | no |
| Random forest | 10.9 | 9.1 | no |
| Gradient boosting | 11.8 | 9.3 | no |
| **Gradient boosting + rules (chosen)** | **11.2** | **9.9** | **yes** |

**Why the chosen model isn't the most accurate one:** random forest scores about 1 point better, but it sometimes predicts a bigger room sells a higher % than a smaller one. On the city page that showed up as jumpy numbers. The chosen model has the answer key rules built in (monotonic constraints): more listeners and local fans can only help, a higher price and a bigger room can only hurt, a weekend can only help.

**Answer key check on the final model:** all four rules hold (listeners, price, weekend, room size).

## Main factors (city page)

For the best match venue, the app swaps one input at a time for a typical value and shows how far the prediction moves. "+7 pts Artist popularity" means this artist's popularity adds about 7 points compared with a typical show in the data.

Biggest drivers overall (permutation importance on held-out real rows): metro population, local fans (listeners x the metro's share of the US population), and venue size.

## Changes made along the way (and why)

1. **Added `local_fans`** (answer key rule 1). Without it, every city ranked the same. CV MAE did not get worse.
2. **Removed `market_tickets_sold`.** It was blank for about half the real rows and for Gainesville, Tallahassee and Athens. The imputer filled those with a big-city value, pushing small college towns to the top of every ranking. Cost: 0.2 pts of CV MAE (inside the normal ±1 spread).
3. **Ranking by % sold at a chosen room size,** instead of by "projected demand". Running the sellout curve backwards gave unstable ticket numbers (for example 49,870 vs 3,420 for the same artist).
4. **Best match = the biggest venue predicted to sell at least 90%.**
5. **Tuned the chosen model** (slower learning, fewer trees): CV MAE from 10.9 to about 9.8. Picked with the same CV folds, so slightly optimistic.

## Caveats to say out loud

- **Real rows are top sellers** (Pollstar lists the top 5 per size group each week). The model will lean optimistic.
- **Small venues (100 to 2,000 seats) are mostly synthetic data.** Real rows are mostly arenas, amphitheaters and stadiums.
- **Listener counts are a Nov 2026 snapshot,** not from the date of each 2024 show.
- **Stadium capacities are sports numbers,** so stadium % sold comes out low.
- **48 venue capacities are reviewed estimates,** not cited sources (noted in `venue_capacities.csv`). The app's 20 small-venue capacities in `venues.csv` are also estimates (tagged "Est." on the page).
- **Birmingham and Memphis rank last for every artist.** The model learned a city effect from the real data that hasn't been checked. Worth investigating before claiming it.
- **% sold is capped at 100%.** A sellout only tells us demand was at least the room size (censoring), so the model can't say how far demand goes past a sellout.

## Ideas for after Demo Day

- More real small-venue data (local venues, sold-out flags from ticketing sites).
- Listener counts from the time of each show, not today.
- Market data for every metro, then try `market_tickets_sold` again.
