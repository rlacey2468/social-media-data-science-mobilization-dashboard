# Social Media Data Science Project: Mobilization Dashboard

**An interactive analytics dashboard that measures how political talk on Bluesky, YouTube and Twitch relates to real-world US protest activity.**

🔗 **Live demo:** [your-app.streamlit.app](https://your-app.streamlit.app) <!-- replace after deploying -->

![Dashboard overview](docs/overview.png)

---

## Overview

Over Oct–Dec 2026 we collected millions of posts, comments and chat messages from three platforms. We classified a daily random sample of more than **300,000 records** with an LLM classifier as:

- **ACTIVE:** calls to action, such as protests, fundraisers or voting drives
- **PASSIVE:** political news, commentary or discussion
- **NULL:** not political

The dashboard tests three hypotheses against that data, using [GDELT](https://www.gdeltproject.org/) protest event records as a measure of offline mobilization:

| Question | Method |
|---|---|
| Do platforms differ in how political they are? | Chi-square test of independence with Cramér's V; text-vs-video comparison |
| Does political discussion change around Thanksgiving? | Welch t-tests on five-day windows before, during and after the holiday |
| Do online calls to action track offline protests? | Linear regression of lagged five-day ACTIVE averages on daily GDELT counts |

Each test reports H₀, the test statistic, the p-value, the decision at α = 0.05, and whether the result agrees with the hypothesis. A **negative control** repeats the holiday test on LLM-generated posts, to check that the pipeline doesn't produce effects on its own.

**One example result:** 37.8% of Bluesky records were political, against 9.0% across YouTube and Twitch.

![Hypothesis result cards](docs/results.png)

## Features

- **Interactive filters:** date range, platforms, proportion base, minimum daily sample size and smoothing window. All of them recompute every chart and statistical test at the same time.
- **A page per research question:** hypothesis, then result cards, then charts.
- **GDELT event-category heatmap:** class share by protest type and platform, with a difference-from-baseline view.
- **Data quality page:** collection volume, source join coverage, classifier confidence and LLM cost per day.
- **Event markers:** Election Day, Thanksgiving and known collection outages.

## Engineering highlights

- **Cross-database joins at scale:** classifications store only an ID, so each one is matched back to its source row in a 9.5-million-row table. Instead of looking IDs up in batches, the app bulk-uploads them into a temporary table with PostgreSQL `COPY` and runs one semi-join, typed to each column so indexes are used. On a test table this was about 4× faster than batched lookups.
- **Two-level caching:** query results are saved as an on-disk snapshot that survives restarts, plus an in-memory cache. After the first load, every page opens in about a second. The first build shows live progress.
- **Reliability:** each data source loads independently, so one failing source doesn't take the dashboard down. Timestamps from different sources and timezones are standardized, and malformed dates are filtered out.
- **Privacy-preserving demo mode:** `export_demo_data.py` writes an anonymized snapshot (platform, label, date and engagement count only, with no text, usernames or IDs), so the dashboard can run publicly without database access.
- **Accessible design:** dark theme, colour-blind-validated palettes, and only the open page is drawn.

## Architecture

```mermaid
flowchart LR
    A[(Bluesky / YouTube DB)] --> D[SQLAlchemy + psycopg2<br/>COPY → temp table → semi-join]
    B[(Twitch DB)] --> D
    C[(Labeled + negative-control DBs)] --> D
    G[GDELT CSV] --> E
    D --> E[Pandas<br/>join · clean · aggregate]
    E --> S[(Disk snapshot)]
    S --> F[SciPy tests + Plotly charts]
    F --> UI[Streamlit dashboard]
    X[demo_data/ anonymized snapshot] -.demo mode.-> E
```

**Stack:** Python · Streamlit · PostgreSQL · SQLAlchemy · psycopg2 · Pandas · NumPy · SciPy · Plotly

## Run it

**Demo mode** (no database needed):
```bash
pip install -r requirements.txt
streamlit run app.py
```
With no database credentials set, the app loads the anonymized snapshot in `demo_data/`.

**Full mode** (with access to the original PostgreSQL databases):
1. Copy `.env.example` to `.env` and fill in `DB_USER` and `DB_PASS`.
2. Run `streamlit run app.py`. The first load builds a local snapshot in `.cache/`.
3. To refresh the public demo data, run `python export_demo_data.py`.

## Data and ethics

The raw data stays on our research server. This repository contains only aggregate, de-identified fields: no post or chat text, no usernames or handles, and no post IDs. GDELT data is public. The GDELT comparisons are temporal associations, not causal claims, and GDELT counts are machine-coded event records rather than verified attendance.

## Team

Built for CS 415 at Binghamton University by Team 08:

- **Rachel Lacey:** interactive dashboard design and implementation (architecture, database integration, performance, statistical testing UI, visual design)
- **Charlie He** and **Jason Li:** data collection, classification pipeline and analysis <!-- confirm roles with teammates -->

See [`credits.md`](credits.md) for the libraries and APIs used.
