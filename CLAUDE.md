# CLAUDE.md: CrowdCast

Standing instructions for Claude Code. Read this fully at the start of every session.

## About the project

CrowdCast is a machine learning project for Clemson Forge (a CS mentorship program). It predicts what **percentage of tickets a concert would sell** (`pct_sold`) in a Southeast US city before the show is booked.

- **Venues:** all sizes (was 100 to 2,000; widened so real Pollstar data at every capacity can be used). The app's venue lists still focus on independent rooms.
- **Users:** artists (which cities have the strongest predicted demand) and fans (how likely a show in their city is to succeed)
- **Demo Day (Dec 4) goal:** pick an artist, see a ranked list of Southeast cities with predicted % sold, plus the main factors behind each prediction
- **Mentor:** Brigham. Weekly check-ins; he wants evidence that something was built or learned each week.
- **Confidentiality:** the project builds on market research for a live-music startup that is in stealth mode. **Never name it** in code, comments, commits, or docs, and never use its private data.

## About me (Sarah)

- Industrial Engineering major, AI minor, Clemson
- Beginner Python (CPSC 1050), one intro MATLAB class, no prior ML or API experience
- I learn best when I understand **why** something works, not just what to type

## How to work with me

I am vibe coding, but I want to understand every line. So:

1. **One small step at a time.** Before each step, say in 1 to 2 sentences what we're about to do and why. After each step, **stop and wait until I say "ready"** before moving on.
2. **Line comments on everything you write.** Every non-obvious line gets a short `#` comment saying what it does in plain language. Explain new functions or arguments the first time they appear.
3. **Define new terms** in plain language the first time they come up (e.g. "overfitting", "MAE").
4. **Quick understanding check** after each step: one short question for me. Don't answer it for me.
5. **Errors:** before fixing, tell me what the error means and which line caused it, so I learn to read tracebacks. Point out when a traceback line is inside a library file vs my own code.
6. **Warn me before** I do something that will cause problems later, and explain why.
7. **Suggest what to search or read** if I want to go deeper.
8. **Don't change files I didn't ask about.** Tell me before editing anything outside the current step.

**Writing style:** concise and plain. **Never use em dashes** in anything you write for me (comments, docs, commit messages, replies).

## Setup

- Windows, PyCharm, Python 3.14
- Virtual environment in `.venv/` (always use it; terminal prompt should show `(.venv)`)
- After any `pip install`, regenerate the requirements file: `pip freeze > requirements.txt`
- Exploration happens in Jupyter notebooks (`.ipynb`) run inside PyCharm
- `.gitignore` already excludes `.venv/`, `.env`, `__pycache__/`, `.idea/`
- API keys (later: Last.fm) go in `.env`. Never print, hard-code, or commit them, including in notebook outputs.

## Files

| File | Purpose |
|---|---|
| `main.py` | Project notes and data dictionary (in a docstring); later the final program |
| `explore_data.ipynb` | First look at the data (load, shape, info, describe) |
| `generate_synthetic_data.py` | Generates the synthetic dataset (seed 42) |
| `synthetic_shows.csv` | 1,500 synthetic shows, 13 columns |
| `requirements.txt` | Pinned dependencies |

## Data rules (important)

**The current data is SYNTHETIC.** Real % sold data for small venues is not publicly available (Billboard Boxscore and Pollstar are paywalled; Clemson library has no access). We build the full pipeline on synthetic data, then swap in real data later by matching column names.

- Real and synthetic rows may share one file **only if every row has a `data_source` label** (as in `crowdcast_real_shows.csv`). Synthetic rows **never** go in a test set; score only on real rows.
- Label any results from synthetic data as synthetic. They are not real-world findings.

**Columns in `synthetic_shows.csv`:**

| Column | Role |
|---|---|
| `show_id`, `artist_id` | Labels only. **Not features.** |
| `city`, `state` | Text. **Not features** (city info is already captured by the numeric columns) |
| `artist_listeners` | Feature (Last.fm listeners) |
| `venue_capacity` | Feature |
| `ticket_price` | Feature |
| `metro_population` | Feature |
| `college_students_nearby` | Feature (confounded with metro_population since both are fixed per city; fine for prediction, can blur explanations) |
| `is_weekend` | Feature (1 = Fri/Sat) |
| `show_time` | Feature (24-hr clock, 20.5 = 8:30pm) |
| `tickets_sold` | **NEVER a feature. Data leakage** (pct_sold = tickets_sold / venue_capacity) |
| `pct_sold` | **TARGET** (0 to 1) |

**Feature rule:** a feature must be (1) known before the show is booked and (2) numeric.

**Answer key (rules planted in the generator).** Use these to sanity-check models; if a model contradicts them, suspect a bug:
- More local fans (listeners x metro share, boosted by college students) = higher pct_sold
- Higher ticket price = lower pct_sold
- Weekend shows have ~15% more demand
- Start times far from ~8:30pm hurt sales
- Bigger venues are harder to fill
- pct_sold curves toward a sellout and caps at 1.0, so straight-line models should struggle somewhat
- Bigger artists get bigger rooms and higher prices (features are correlated on purpose)

## Modeling plan

- **Library:** scikit-learn (already installed; no TensorFlow/PyTorch needed for this data size)
- **Candidates:** linear regression (baseline), random forest, gradient boosting
- **Same split for every model:** 80% train / 20% test, `random_state=42`, so comparisons are fair
- **Metrics:** MAE (mean absolute error, in percentage points of pct_sold) as the main score, plus R². Always compare to the linear regression baseline.
- **Explanations:** feature importance first; SHAP later for per-prediction "main factors" on Demo Day
- Change one thing at a time and rerun, so differences are explainable

## Git

- Commit after each work session with a clear message (no em dashes): `git add .`, `git commit -m "..."`, `git push`
- The LF/CRLF warning on Windows is harmless

## Progress log

- [x] Virtual environment, requirements.txt, .gitignore
- [x] Jupyter running in PyCharm (`explore_data.ipynb`)
- [x] Data dictionary with target column (in `main.py`)
- [x] Dataset search: no public small-venue % sold data; switched to synthetic
- [x] Synthetic dataset generated and loaded (mean pct_sold 0.70, left-skewed)
- [x] Train baseline linear regression (`train_models.ipynb`; needs StandardScaler or the weights come out wrong)
- [x] Train random forest and gradient boosting, compare to baseline (synthetic: GB MAE 8.8, RF 9.2, linear 17.6)
- [x] Pick 1 to 3 models with reasons for Brigham (GB main, RF backup, linear baseline; all 5 answer key rules recovered)
- [x] Fix model caveats: clip predictions at 1.0, group split by artist, tune settings (monotonic rules model chosen; see DEMO_NOTES.md)
- [x] Real data: 374 Pollstar 2024 concerts (71% real), rebuilt by scripts listed in DATA_SOURCES.md
- [x] App: separate city page, % sold per venue, best match (biggest room at 90%+), main factors, ranking by % sold
- [ ] Messy version of the data for cleaning practice
- [ ] Look for more real small-venue data / API features (Last.fm)
- [x] Demo program: artist in, ranked cities out, with main factors
- [ ] Deploy (DEPLOY.md, PythonAnywhere) and Demo Day slides (caveats in DEMO_NOTES.md)
