"""Mobilization Monitor — CS 415 Project 3, Team 08.

Streamlit dashboard comparing ACTIVE / PASSIVE / NULL sociopolitical communication on
Bluesky, YouTube and Twitch (classified with Jev 1.14) against US protest activity in GDELT.
Run:  streamlit run app.py
"""
import io
import json
import os
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from scipy import stats
from sqlalchemy import URL, create_engine, text

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

LABEL_DB = os.getenv("LABEL_DB", "team-08_labeled")
SOURCE_DB = os.getenv("SOURCE_DB", "team-08_bluesky")
TWITCH_DB = os.getenv("TWITCH_DB", "TwitchStreams")
NEG_DB = os.getenv("NEG_DB", "team-08_labeled_negative")   # negative-control (LLM-generated) classifications
NEG_DATE_COLUMNS = ["created_day", "created_at", "posted_at", "post_time", "timestamp", "event_time", "published_at",
                    "generated_at", "date", "day", "sample_day"]
GDELT_CSV = ROOT / "gdelt_us_protests_cleaned.csv"

# Demo mode: run from the anonymized snapshot in demo_data/ (no database needed, e.g. Streamlit Community Cloud).
DEMO_DIR = ROOT / "demo_data"
DEMO_MODE = (os.getenv("DEMO_MODE", "").lower() in ("1", "true", "yes")
             or (not os.getenv("DB_USER") and (DEMO_DIR / "records.csv.gz").exists()))
if DEMO_MODE and (DEMO_DIR / "gdelt.csv.gz").exists():
    GDELT_CSV = DEMO_DIR / "gdelt.csv.gz"

CACHE_TTL = 3600                      # in-memory cache (seconds)
SNAPSHOT_DIR = ROOT / ".cache"         # on-disk snapshot survives restarts
SNAPSHOT_MAX_AGE = 6 * 3600           # rebuild from PostgreSQL after 6 hours (or on "Refresh data")
PROJECT_START = pd.Timestamp("2026-09-23")
LABELS = ["ACTIVE", "PASSIVE", "NULL"]
PLATFORMS = ["Bluesky", "YouTube", "Twitch"]
ALPHA = 0.05

# Colour-blind-validated categorical palettes (dark surface).
PLATFORM_COLORS = {"Bluesky": "#338ced", "YouTube": "#e76624", "Twitch": "#00a888"}
LABEL_COLORS = {"ACTIVE": "#d28e05", "PASSIVE": "#e24d8b", "NULL": "#475569"}
NEUTRAL = "#64748b"

EVENTS = {"Election Day": pd.Timestamp("2026-11-03"), "Thanksgiving": pd.Timestamp("2026-11-26")}
OUTAGES = [pd.Timestamp("2026-11-14"), pd.Timestamp("2026-11-27")]
THANKSGIVING = EVENTS["Thanksgiving"]
TG_WINDOWS = {"Before": -3, "During": 0, "After": 3}     # five-day windows, centre offset in days
RQ3_WINDOWS = {"Before": -2, "During": 0, "After": 2}

# Labeled platform → source query. Each query returns id, ts (event time), engagement.
# {f…} placeholders become an index-friendly "column = ANY(:ids)" filter matched to the column's real type.
SOURCES = {
    "bluesky": dict(
        db=SOURCE_DB, group="Bluesky", name="Bluesky posts", metric="Bluesky · interactions per post",
        filters={"f": ("posts", "uri", None)},
        sql="""SELECT uri AS id, created_at AS ts,
                      COALESCE(like_count,0)+COALESCE(repost_count,0)+COALESCE(reply_count,0)
                      +COALESCE(quote_count,0)+COALESCE(bookmark_count,0) AS engagement
               FROM posts WHERE {f}"""),
    "youtube": dict(
        db=SOURCE_DB, group="YouTube", name="YouTube comments", metric="YouTube · likes per comment",
        filters={"f": ("comments", "id", None)},
        sql="SELECT id, published_at AS ts, like_count AS engagement FROM comments WHERE {f}"),
    "twitch_clips": dict(
        db=TWITCH_DB, group="Twitch", name="Twitch clips", metric="Twitch clips · views per clip",
        filters={"f": ("clip", "cid", None)},
        sql="SELECT cid::text AS id, created_at AS ts, view_count AS engagement FROM clip WHERE {f}"),
    "twitch_streams": dict(
        db=TWITCH_DB, group="Twitch", name="Twitch streams", metric="Twitch streams · average viewers",
        filters={"f": ("streams", "id", "s"), "g": ("streamtimestamps", "stream_id", None)},
        sql="""SELECT s.id::text AS id, s.started_at AS ts, v.avg_viewers AS engagement
               FROM streams s
               LEFT JOIN (SELECT stream_id::text AS sid, AVG(viewer_count) AS avg_viewers
                          FROM streamtimestamps WHERE {g} GROUP BY stream_id) v ON v.sid = s.id::text
               WHERE {f}"""),
    "twitch_chat": dict(
        db=TWITCH_DB, group="Twitch", name="Twitch chat", metric="Twitch chat · messages in that stream's chat",
        # labeled ids are message ids (chats.m_id, e.g. "2#<stream id>#<uuid>"); chats.id is the stream id.
        filters={"f": ("chats", "m_id", "c"), "g": ("chats", "m_id", None)},
        sql="""SELECT c.m_id::text AS id, c.m_time AS ts, s.n AS engagement
               FROM chats c
               JOIN (SELECT id, COUNT(*) AS n FROM chats
                     WHERE id IN (SELECT DISTINCT id FROM chats WHERE {g}) GROUP BY id) s ON s.id = c.id
               WHERE {f}"""),
}

VOLUME_QUERIES = [
    (SOURCE_DB, "posts", "indexed_at", "Bluesky posts (indexed)"),
    (SOURCE_DB, "comments", "collected_at", "YouTube comments (collected)"),
    (TWITCH_DB, "clip", "created_at", "Twitch clips (created)"),
    (TWITCH_DB, "streams", "started_at", "Twitch streams (started)"),
    (TWITCH_DB, "chats", "m_time", "Twitch chat messages"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Page setup & theme
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Mobilization Monitor · Team 08", page_icon="📊", layout="wide")
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp div, .stApp li, .stApp td, .stApp th { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
  .stApp { background: radial-gradient(1200px 600px at 75% -10%, rgba(99,102,241,.10), transparent 60%), #0b1120; color: #e2e8f0; }
  [data-testid="stHeader"] { background: transparent; }
  #MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stStatusWidget"] { visibility: hidden; }
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px; }
  .stApp p, .stApp li, .stApp label { color: #cbd5e1; }
  [data-testid="stCaptionContainer"] p { color: #8b98ad; }

  /* Sidebar */
  [data-testid="stSidebar"] { background: #0d1526; border-right: 1px solid #1c2840; }
  [data-testid="stSidebar"] h3 { font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; color: #7c8aa3;
                                  margin: 1.1rem 0 .2rem; font-weight: 600; }
  .brand { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem; border-bottom:1px solid #1c2840; margin-bottom:.4rem; }
  .brand-mark { width:34px; height:34px; border-radius:9px; background:linear-gradient(135deg,#6366f1,#22d3ee);
                display:flex; align-items:center; justify-content:center; font-weight:800; color:#fff; font-size:.95rem; }
  .brand-name { font-weight:700; color:#f1f5f9; font-size:1rem; line-height:1.1; }
  .brand-sub { color:#7c8aa3; font-size:.75rem; }

  /* Header */
  .hero { display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem; margin-bottom:1.4rem; flex-wrap:wrap; }
  .eyebrow { font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#818cf8; font-weight:600; }
  .hero-title { font-size:2.15rem; font-weight:800; color:#f8fafc; letter-spacing:-.025em; line-height:1.15; margin:.25rem 0 .35rem; }
  .hero-sub { color:#94a3b8; font-size:.98rem; }
  .chip { display:inline-flex; align-items:center; gap:.45rem; background:#111a2e; border:1px solid #23304a; color:#cbd5e1;
          padding:.45rem .8rem; border-radius:999px; font-size:.82rem; white-space:nowrap; }
  .dot { width:7px; height:7px; border-radius:50%; background:#22c55e; box-shadow:0 0 0 3px rgba(34,197,94,.15); }

  /* KPI cards */
  .kpis { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:14px; margin-bottom:1.3rem; }
  .kpi { background:linear-gradient(180deg,#111a2e,#0e1628); border:1px solid #1e2a42; border-radius:14px; padding:16px 18px; position:relative; overflow:hidden; }
  .kpi::before { content:""; position:absolute; inset:0 0 auto 0; height:3px; background:var(--accent,#6366f1); opacity:.9; }
  .kpi-l { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; color:#8b98ad; font-weight:600; }
  .kpi-v { font-size:1.75rem; font-weight:700; color:#f8fafc; margin:.3rem 0 .1rem; letter-spacing:-.02em; font-variant-numeric: tabular-nums; }
  .kpi-n { font-size:.78rem; color:#7c8aa3; }
  @media (max-width: 1100px) { .kpis { grid-template-columns:repeat(2,minmax(0,1fr)); } }

  /* Insight tiles */
  .insights { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin: .2rem 0 1.4rem; }
  .insight { background:#0f1729; border:1px solid #1e2a42; border-radius:14px; padding:14px 16px; }
  .insight-t { font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; color:#818cf8; font-weight:600; margin-bottom:.35rem; }
  .insight-b { color:#e2e8f0; font-size:.95rem; line-height:1.45; }
  .insight-b b { color:#fff; }

  /* Section headers and research-question banners */
  .sec { margin: 1.1rem 0 .55rem; }
  .sec-t { font-size:1.05rem; font-weight:650; color:#f1f5f9; letter-spacing:-.01em; }
  .sec-s { font-size:.84rem; color:#8b98ad; margin-top:.15rem; }
  .rq { background:linear-gradient(90deg, rgba(99,102,241,.12), rgba(99,102,241,0) 70%); border:1px solid #232f4b;
        border-left:3px solid #6366f1; border-radius:12px; padding:14px 18px; margin:.2rem 0 1rem; }
  .rq-k { font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; color:#a5b4fc; font-weight:700; }
  .rq-q { color:#f1f5f9; font-size:1.02rem; font-weight:600; margin:.2rem 0 .25rem; }
  .rq-h { color:#94a3b8; font-size:.88rem; }

  /* Cards around charts, tables, metrics */
  [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:#0f1729; border:1px solid #1e2a42; border-radius:14px; padding:10px 12px 6px; }
  [data-testid="stDataFrame"] { padding:6px; }
  [data-testid="stMetric"] { background:#0f1729; border:1px solid #1e2a42; border-radius:14px; padding:14px 16px; }
  [data-testid="stMetricLabel"] p { color:#8b98ad; font-size:.72rem; text-transform:uppercase; letter-spacing:.09em; font-weight:600; }
  [data-testid="stMetricValue"] { font-size:1.55rem; color:#f8fafc; font-weight:700; }
  [data-testid="stExpander"] details { background:#0f1729; border:1px solid #1e2a42; border-radius:14px; }

  /* Section navigation */
  [data-testid="stButtonGroup"] { margin-bottom: .4rem; }
  [data-testid="stButtonGroup"] button { border-color:#23304a; background:#0f1729; padding:.35rem .95rem; }
  [data-testid="stButtonGroup"] button p { color:#a3afc2; font-weight:500; }
  [data-testid="stButtonGroup"] button[kind$="Active"] { background:#6366f1; border-color:#6366f1; }
  [data-testid="stButtonGroup"] button[kind$="Active"] p { color:#fff; }
  h1, h2, h3, h4 { color:#f1f5f9; letter-spacing:-.01em; }
  [data-testid="stFormSubmitButton"] button { background:#6366f1; border:0; }
  [data-testid="stFormSubmitButton"] button p { color:#fff !important; font-weight:600; }
  /* Hypothesis verdict cards */
  .verdicts { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; margin:.2rem 0 1rem; }
  .verdict { background:#0f1729; border:1px solid #1e2a42; border-radius:14px; padding:15px 17px; }
  .v-title { font-weight:650; color:#f1f5f9; font-size:.98rem; margin-bottom:.45rem; }
  .v-line { color:#94a3b8; font-size:.84rem; line-height:1.45; margin:.12rem 0; }
  .v-line b { color:#cbd5e1; font-weight:600; }
  .v-stat { color:#e2e8f0; font-size:.9rem; margin:.55rem 0 .6rem; font-variant-numeric:tabular-nums; }
  .badges { display:flex; flex-wrap:wrap; gap:6px; }
  .badge { font-size:.76rem; font-weight:600; padding:.22rem .6rem; border-radius:999px; border:1px solid; }
  .b-reject { background:rgba(99,102,241,.16); color:#c7d2fe; border-color:#4f46e5; }
  .b-keep { background:rgba(148,163,184,.10); color:#cbd5e1; border-color:#334155; }
  .b-yes { background:rgba(34,197,94,.12); color:#86efac; border-color:#166534; }
  .b-no { background:rgba(239,68,68,.12); color:#fca5a5; border-color:#7f1d1d; }
  .b-na { background:transparent; color:#8b98ad; border-color:#334155; }
  .foot { color:#5f6d86; font-size:.78rem; margin-top:2rem; border-top:1px solid #1c2840; padding-top:.9rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data access (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_engine(db):
    user, password = os.getenv("DB_USER"), os.getenv("DB_PASS")
    if not user or not password:
        raise RuntimeError("DB_USER / DB_PASS are not set. Copy .env.example to .env and add your credentials.")
    return create_engine(
        URL.create("postgresql+psycopg2", username=user, password=password,
                   host=os.getenv("DB_HOST", "localhost"), port=int(os.getenv("DB_PORT", "5432")), database=db),
        pool_pre_ping=True, pool_size=2, max_overflow=2, connect_args={"connect_timeout": 8})


def query(db, sql, **params):
    return pd.read_sql_query(text(sql), get_engine(db), params=params or None)


def query_by_ids(db, sql, ids, chunk=5000):
    frames = [query(db, sql, ids=ids[i:i + chunk]) for i in range(0, len(ids), chunk)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["id", "ts", "engagement"])


def snapshot(name, build):
    """Return a pickled result from disk if fresh, otherwise build it from PostgreSQL and save it."""
    path = SNAPSHOT_DIR / f"{name}.pkl"
    if path.exists() and time.time() - path.stat().st_mtime < SNAPSHOT_MAX_AGE:
        return pd.read_pickle(path)
    result = build()
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    pd.to_pickle(result, path)
    return result


def save_snapshot(name, result):
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    pd.to_pickle(result, SNAPSHOT_DIR / f"{name}.pkl")
    return result


def snapshot_time():
    files = list(SNAPSHOT_DIR.glob("*.pkl")) if SNAPSHOT_DIR.exists() else []
    return datetime.fromtimestamp(min(f.stat().st_mtime for f in files)).strftime("%b %d, %I:%M %p") if files else "now"


def column_type(db, table, column):
    r = query(db, "SELECT data_type FROM information_schema.columns WHERE table_name = :t AND column_name = :c",
              t=table, c=column)
    return r["data_type"].iloc[0] if len(r) else "text"


TYPE_CAST = {"integer": "int", "bigint": "bigint", "smallint": "int", "numeric": "numeric", "uuid": "uuid"}
TIME_TYPES = ("timestamp without time zone", "timestamp with time zone", "date")


def _id_match(db, table, column, alias, typed=True):
    """'col IN (SELECT id FROM _ids)', with the uploaded ids cast to the column's type so indexes stay usable."""
    ref = f"{alias}.{column}" if alias else column
    cast = TYPE_CAST.get(column_type(db, table, column)) if typed else None
    if cast:
        return f"{ref} IN (SELECT id::{cast} FROM _ids)"
    return f"{ref} IN (SELECT id FROM _ids)" if typed else f"{ref}::text IN (SELECT id FROM _ids)"


def _run_with_ids(db, sql, ids):
    """Upload all ids into a temporary table once (COPY), then run one set-based query against it.
    PostgreSQL does a single hash/index semi-join instead of one table scan per batch of ids."""
    raw = get_engine(db).raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("CREATE TEMP TABLE _ids (id text) ON COMMIT DROP")
        data = "\n".join(i.replace("\\", "\\\\").replace("\t", " ").replace("\n", " ") for i in ids)
        cur.copy_expert("COPY _ids (id) FROM STDIN", io.StringIO(data))
        cur.execute("ANALYZE _ids")
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        raw.rollback()
        raw.close()


def fetch_source(spec, ids):
    if not ids:
        return pd.DataFrame(columns=["id", "ts", "engagement"])
    try:
        sql = spec["sql"].format(**{k: _id_match(spec["db"], *v) for k, v in spec["filters"].items()})
        return _run_with_ids(spec["db"], sql, ids)
    except Exception:  # fall back to text comparison (slower, but tolerant of ids that do not fit the column type)
        sql = spec["sql"].format(**{k: _id_match(spec["db"], *v, typed=False) for k, v in spec["filters"].items()})
        return _run_with_ids(spec["db"], sql, ids)


def to_day(values):
    return pd.to_datetime(values, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_labels():
    df = snapshot("labels", lambda: query(LABEL_DB, "SELECT id, platform, label, confidence, cost_usd, classified_at FROM labeled"))
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].fillna("NULL").astype(str).str.strip().str.upper()
    df["platform_group"] = df["platform"].map({k: v["group"] for k, v in SOURCES.items()}).fillna("Other")
    df["classified_day"] = to_day(df["classified_at"])
    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce").fillna(0.0)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    return df.drop(columns="classified_at")


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_records():
    return snapshot("records_v2", lambda: _build_records(lambda m: None))


def _build_records(progress):
    """Join every labeled record to its source row to get its original timestamp and engagement."""
    labels = load_labels()
    frames, coverage, warnings = [], [], []
    for platform, spec in SOURCES.items():
        lab = labels.loc[labels["platform"].eq(platform), ["id", "platform_group", "label"]]
        t0 = time.time()
        try:
            src = fetch_source(spec, lab["id"].unique().tolist())
            progress(f"✓ {spec['name']}: {len(src):,} of {len(lab):,} labeled records matched ({time.time() - t0:.1f}s)")
        except Exception as exc:  # one failing source should not take the dashboard down
            warnings.append(f"{spec['name']}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            progress(f"✗ {spec['name']}: failed ({type(exc).__name__})")
            src = pd.DataFrame(columns=["id", "ts", "engagement"])
        src["id"] = src["id"].astype(str)
        merged = lab.merge(src.drop_duplicates("id"), on="id", how="left")
        merged["day"] = to_day(merged["ts"])
        merged["engagement"] = pd.to_numeric(merged["engagement"], errors="coerce")
        merged["metric"] = spec["metric"]
        coverage.append({"Source": spec["name"], "Labeled": len(lab), "Matched": int(merged["day"].notna().sum())})
        frames.append(merged.drop(columns="ts"))
    rec = pd.concat(frames, ignore_index=True)
    rec = rec[rec["label"].isin(LABELS) & rec["day"].between(PROJECT_START, pd.Timestamp(date.today()))]
    cov = pd.DataFrame(coverage)
    cov["Match rate"] = 100 * cov["Matched"] / cov["Labeled"].replace(0, np.nan)
    return rec.reset_index(drop=True), cov, warnings


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_collection_volume():
    return snapshot("volume", lambda: _build_volume(lambda m: None))


def _build_volume(progress):
    out, warnings = [], []
    for db, table, col, name in VOLUME_QUERIES:
        t0 = time.time()
        try:
            # Native timestamp columns are filtered directly (index-friendly); text columns are parsed.
            expr = col if column_type(db, table, col) in TIME_TYPES else f"CAST({col} AS TIMESTAMPTZ)"
            d = query(db, f"""SELECT DATE({expr}) AS day, COUNT(*) AS records
                              FROM {table} WHERE {expr} >= :start GROUP BY 1""",
                      start=PROJECT_START.to_pydatetime())
            d["day"], d["source"] = to_day(d["day"]), name
            progress(f"✓ Daily volume — {name} ({time.time() - t0:.1f}s)")
            out.append(d)
        except Exception as exc:
            warnings.append(f"{name}: {type(exc).__name__}")
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["day", "records", "source"])
    return df[df["day"] <= pd.Timestamp(date.today())], warnings


def _build_negative():
    """Find the label table in the negative-control database and the best date column for each record."""
    cols = query(NEG_DB, "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'")
    tables = cols.groupby("table_name")["column_name"].apply(set).to_dict()
    table = "labeled" if "labeled" in tables else next((t for t, c in tables.items() if "label" in c), None)
    if table is None:
        raise RuntimeError(f"no table with a 'label' column in {NEG_DB}")
    c = tables[table]
    plat = "l.platform" if "platform" in c else "NULL"
    date_col = next((d for d in NEG_DATE_COLUMNS if d in c), None)
    log = tables.get("sampling_log", set())
    log_date = next((d for d in NEG_DATE_COLUMNS if d in log), None)
    if date_col:
        sql, source = f"SELECT l.label, {plat} AS platform, l.{date_col} AS ts FROM {table} l", f"{table}.{date_col}"
    elif "id" in c and "id" in log and log_date:
        on = "s.id = l.id" + (" AND s.platform = l.platform" if "platform" in c and "platform" in log else "")
        sql, source = (f"SELECT l.label, {plat} AS platform, s.{log_date} AS ts FROM {table} l JOIN sampling_log s ON {on}",
                       f"sampling_log.{log_date}")
    elif "classified_at" in c:
        idc = "l.id" if "id" in c else "NULL"
        sql, source = (f"SELECT {idc} AS id, l.label, {plat} AS platform, l.classified_at AS ts FROM {table} l",
                       f"{table}.classified_at")
    else:
        raise RuntimeError(f"no usable date column in {NEG_DB}.{table}")
    df = query(NEG_DB, sql)
    df["label"] = df["label"].fillna("NULL").astype(str).str.strip().str.upper()
    p_ = df["platform"].fillna("").astype(str).str.lower()
    df["platform_group"] = np.select([p_.str.contains("bluesky"), p_.str.contains("youtube"), p_.str.contains("twitch")],
                                     ["Bluesky", "YouTube", "Twitch"], default="Other")
    df["day"] = to_day(df["ts"])
    df = df[df["label"].isin(LABELS) & df["day"].notna()]
    return df[["platform_group", "label", "day"]].reset_index(drop=True), source


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_negative():
    return snapshot("negative_v4", _build_negative)


@st.cache_data(show_spinner=False)
def load_gdelt(path, _mtime):
    df = pd.read_csv(path, low_memory=False)
    col = "Date" if "Date" in df else ("SQLDATE" if "SQLDATE" in df else None)
    if col is None:
        return pd.DataFrame(columns=["day", "EventCategory"])
    s = df[col]
    if pd.api.types.is_numeric_dtype(s) or s.astype(str).str.fullmatch(r"\d{8}").all():
        day = pd.to_datetime(pd.to_numeric(s, errors="coerce").astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    else:
        day = pd.to_datetime(s, errors="coerce", utc=True)
    df["day"] = to_day(day)
    if "EventCategory" not in df:
        df["EventCategory"] = "Uncategorized"
    keep = [c for c in ["day", "EventCategory", "ActionGeo_FullName"] if c in df]
    return df.loc[df["day"].notna(), keep]


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────
def fmt_p(p):
    return "—" if p is None or pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def p_text(p):
    return "p —" if p is None or pd.isna(p) else ("p < 0.001" if p < 0.001 else f"p = {p:.3f}")


def decision(p):
    return "—" if p is None or pd.isna(p) else ("Reject H₀" if p < ALPHA else "Fail to reject H₀")


def agreement(flag):
    return "—" if flag is None else ("✓ Agrees" if flag else "✗ Disagrees")


def badge_decision(p):
    if p is None or pd.isna(p):
        return '<span class="badge b-na">Insufficient data</span>'
    return ('<span class="badge b-reject">Reject H₀</span>' if p < ALPHA
            else '<span class="badge b-keep">Fail to reject H₀</span>')


def badge_agree(flag, label=None):
    if flag is None:
        return '<span class="badge b-na">No prediction</span>'
    text = label or ("Agrees with our hypothesis" if flag else "Does not agree with our hypothesis")
    return f'<span class="badge {"b-yes" if flag else "b-no"}">{"✓" if flag else "✗"} {text}</span>'


def verdict_cards(cards):
    """cards: dicts with title, h0, h1, stat, badges (HTML)."""
    html = "".join(
        f'<div class="verdict"><div class="v-title">{c["title"]}</div>'
        f'<div class="v-line"><b>H₀:</b> {c["h0"]}</div>'
        + (f'<div class="v-line"><b>Our hypothesis:</b> {c["h1"]}</div>' if c.get("h1") else "")
        + f'<div class="v-stat">{c["stat"]}</div><div class="badges">{c["badges"]}</div></div>' for c in cards)
    st.markdown(f'<div class="verdicts">{html}</div>', unsafe_allow_html=True)


def in_tg_window(days, offset):
    c = THANKSGIVING + pd.Timedelta(days=offset)
    return days.between(c - pd.Timedelta(days=2), c + pd.Timedelta(days=2))


def thanksgiving_tests(daily_df, col, groups, desired="increase"):
    """Welch t-test of each five-day window vs platform-days outside all windows.
    desired='increase' (RQ2): agrees if H0 rejected and t > 0.  desired='none' (negative control): agrees if H0 not rejected."""
    rows = []
    for plat in groups:
        sub = daily_df[daily_df["platform_group"].eq(plat)]
        if sub.empty:
            continue
        any_window = np.logical_or.reduce([in_tg_window(sub["day"], o).values for o in TG_WINDOWS.values()])
        outside = sub.loc[~any_window, col].dropna()
        for name, off in TG_WINDOWS.items():
            inside = sub.loc[in_tg_window(sub["day"], off), col].dropna()
            c = THANKSGIVING + pd.Timedelta(days=off)
            row = {"Platform": plat, "Window": name,
                   "Dates": f"{c - pd.Timedelta(days=2):%b %d} – {c + pd.Timedelta(days=2):%b %d}",
                   "Days": len(inside), "Window mean": 100 * inside.mean() if len(inside) else np.nan,
                   "Other days mean": 100 * outside.mean() if len(outside) else np.nan,
                   "Δ (pp)": np.nan, "t": np.nan, "p": "—", "Decision": "—", "Agrees with hypothesis": "—",
                   "_p": np.nan, "_t": np.nan, "_ok": None}
            if len(inside) >= 2 and len(outside) >= 2:
                t, p_t = stats.ttest_ind(inside, outside, equal_var=False)
                if pd.notna(p_t):
                    ok = bool(p_t < ALPHA and t > 0) if desired == "increase" else bool(p_t >= ALPHA)
                    row.update({"Δ (pp)": row["Window mean"] - row["Other days mean"], "t": t, "p": fmt_p(p_t),
                                "Decision": decision(p_t), "Agrees with hypothesis": agreement(ok),
                                "_p": p_t, "_t": t, "_ok": ok})
            rows.append(row)
    return pd.DataFrame(rows)


def daily_shares(rec, base, min_n):
    """One row per platform-day with label counts and label shares on the chosen base."""
    t = rec.groupby(["day", "platform_group", "label"]).size().unstack("label", fill_value=0)
    t = t.reindex(columns=LABELS, fill_value=0).reset_index()
    t["n"] = t[LABELS].sum(axis=1) if base == "All records" else t["ACTIVE"] + t["PASSIVE"]
    t = t[t["n"] >= min_n].copy()
    for lab in LABELS:
        t[f"{lab} share"] = t[lab] / t["n"]
    if base != "All records":
        t["NULL share"] = np.nan
    return t


def cramers_v(chi2, table):
    n, k = table.values.sum(), min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else np.nan


def style(fig, height=360, legend=True, hover="x unified", top=None):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Helvetica, sans-serif", size=12, color="#a3afc2"),
        margin=dict(l=8, r=8, t=top if top is not None else (44 if legend else 16), b=8), showlegend=legend, hovermode=hover,
        legend=dict(orientation="h", yanchor="bottom", y=1.0 + (0.12 if top else 0.04), x=0, title_text=""),
        hoverlabel=dict(bgcolor="#111a2e", bordercolor="#334155", font_color="#e2e8f0"), bargap=0.3)
    fig.update_xaxes(showgrid=False, linecolor="#26324a", title_text="", tickfont_color="#8b98ad")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", zeroline=False, tickfont_color="#8b98ad", title_font_color="#8b98ad")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return fig


def _vline(fig, x, **kw):
    try:
        fig.add_vline(x=x, row="all", col="all", **kw)
    except Exception:
        fig.add_vline(x=x, **kw)


def mark(fig, start, end, events=True, sundays=False):
    if sundays:
        for d in pd.date_range(start, end, freq="W-SUN"):
            _vline(fig, d.strftime("%Y-%m-%d"), line_width=1, line_color="rgba(148,163,184,0.18)")
    if events:
        for d in OUTAGES:
            if start <= d <= end:
                _vline(fig, d.strftime("%Y-%m-%d"), line_width=1, line_dash="dash", line_color="rgba(148,163,184,0.45)")
        for name, d in EVENTS.items():
            if start <= d <= end:
                _vline(fig, d.strftime("%Y-%m-%d"), line_width=1.5, line_dash="dot", line_color="#e2e8f0")
                fig.add_annotation(x=d.strftime("%Y-%m-%d"), y=0.99, yref="paper", text=name, showarrow=False,
                                   xanchor="left", yanchor="top", xshift=4, font=dict(size=11, color="#e2e8f0"),
                                   bgcolor="rgba(11,17,32,0.75)")
    return fig


def section(title, caption=None):
    sub = f'<div class="sec-s">{caption}</div>' if caption else ""
    st.markdown(f'<div class="sec"><div class="sec-t">{title}</div>{sub}</div>', unsafe_allow_html=True)


def rq_banner(key, question, hypothesis):
    st.markdown(f'<div class="rq"><div class="rq-k">{key}</div><div class="rq-q">{question}</div>'
                f'<div class="rq-h"><b>Hypothesis:</b> {hypothesis}</div></div>', unsafe_allow_html=True)


def kpi_row(items):
    cards = "".join(f'<div class="kpi" style="--accent:{c}"><div class="kpi-l">{l}</div><div class="kpi-v">{v}</div>'
                    f'<div class="kpi-n">{n_}</div></div>' for l, v, n_, c in items)
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_demo():
    """Anonymized snapshot written by export_demo_data.py: no post text, usernames or post IDs."""
    rd = lambda name, **kw: pd.read_csv(DEMO_DIR / name, **kw)
    meta = json.loads((DEMO_DIR / "meta.json").read_text()) if (DEMO_DIR / "meta.json").exists() else {}
    labels = rd("labels.csv.gz", parse_dates=["classified_day"])
    records = rd("records.csv.gz", parse_dates=["day"])
    coverage = rd("coverage.csv")
    volume = rd("volume.csv.gz", parse_dates=["day"]) if (DEMO_DIR / "volume.csv.gz").exists() \
        else pd.DataFrame(columns=["day", "records", "source"])
    neg = rd("negative.csv.gz", parse_dates=["day"]) if (DEMO_DIR / "negative.csv.gz").exists() else None
    return labels, records, coverage, volume, neg, meta


def snapshot_fresh(name):
    path = SNAPSHOT_DIR / f"{name}.pkl"
    return path.exists() and time.time() - path.stat().st_mtime < SNAPSHOT_MAX_AGE


try:
    if DEMO_MODE:
        labels, records, coverage, volume, demo_negative, demo_meta = load_demo()
        load_warnings, volume_warnings = [], []
    elif all(snapshot_fresh(n) for n in ("labels", "records_v2", "volume")):
        labels = load_labels()
        records, coverage, load_warnings = load_records()
        volume, volume_warnings = load_collection_volume()
    else:
        with st.status("Building data snapshot from PostgreSQL — first load only, later loads take about a second",
                       expanded=True) as status:
            t_all = time.time()
            status.write("Loading classifications…")
            labels = load_labels()
            status.write(f"✓ {len(labels):,} classifications loaded")
            # Build snapshots outside the cached loaders so progress messages can be shown.
            if not snapshot_fresh("records_v2"):
                save_snapshot("records_v2", _build_records(status.write))
            if not snapshot_fresh("volume"):
                save_snapshot("volume", _build_volume(status.write))
            st.cache_data.clear()
            labels = load_labels()
            records, coverage, load_warnings = load_records()
            volume, volume_warnings = load_collection_volume()
            status.update(label=f"Snapshot ready ({time.time() - t_all:.0f}s)", state="complete", expanded=False)
except Exception as exc:
    st.error(f"Could not connect to PostgreSQL: {exc}")
    st.caption("Check the .env file (DB_USER, DB_PASS, DB_HOST, DB_PORT) and that this machine can reach the databases.")
    st.stop()

gdelt = load_gdelt(str(GDELT_CSV), GDELT_CSV.stat().st_mtime) if GDELT_CSV.exists() else pd.DataFrame(columns=["day", "EventCategory"])

if records.empty:
    st.error("No classified records could be matched to source timestamps.")
    st.stop()

d_min, d_max = records["day"].min().date(), records["day"].max().date()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — analysis parameters only
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">M</div><div><div class="brand-name">Mobilization Monitor</div>'
                '<div class="brand-sub">Team 08 · CS 415</div></div></div>', unsafe_allow_html=True)
    with st.form("controls", border=False):
        st.markdown("### Filters")
        picked = st.date_input("Date range", value=(d_min, d_max), min_value=d_min, max_value=d_max, format="MM/DD/YYYY")
        platforms = st.multiselect("Platforms", PLATFORMS, default=PLATFORMS)

        st.markdown("### Analysis")
        base = st.radio("Proportion base", ["All records", "Political records only"],
                        help="All records: share of every classified record. Political only: share of ACTIVE + PASSIVE.")
        min_n = st.slider("Min. records per platform-day", 1, 200, 20,
                          help="Platform-days with fewer records are excluded from proportion charts and tests.")
        ma_window = st.slider("GDELT moving average (days)", 1, 14, 7)

        st.markdown("### Display")
        show_events = st.toggle("Event & outage markers", value=True)
        show_sundays = st.toggle("Sunday markers", value=False)
        st.form_submit_button("Apply", type="primary", use_container_width=True)

    st.divider()
    if DEMO_MODE:
        st.caption(f"Demo mode · anonymized snapshot exported {demo_meta.get('exported_at', '')}. "
                   "No post text, usernames or IDs are included.")
    else:
        if st.button("Refresh data", help="Reload from PostgreSQL (takes longer)."):
            for f in SNAPSHOT_DIR.glob("*.pkl"):
                f.unlink()
            st.cache_data.clear()
            st.rerun()
        st.caption(f"Data snapshot: {snapshot_time()} · auto-refresh every 6 h")

if not isinstance(picked, (tuple, list)) or len(picked) != 2:
    st.info("Select an end date to continue.")
    st.stop()
if not platforms:
    st.info("Select at least one platform.")
    st.stop()

start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
rec = records[records["day"].between(start, end) & records["platform_group"].isin(platforms)]
lab_f = labels[labels["classified_day"].between(start, end) & labels["platform_group"].isin(platforms)]
gd_f = gdelt[gdelt["day"].between(start, end)]
vol_f = volume[volume["day"].between(start, end)]
daily = daily_shares(rec, base, min_n)
order = [p for p in PLATFORMS if p in platforms]
marks = dict(start=start, end=end, events=show_events, sundays=show_sundays)

# ─────────────────────────────────────────────────────────────────────────────
# Header & KPIs
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <div>
    <div class="eyebrow">CS 415 · Project 3 · Team 08</div>
    <div class="hero-title">Monitoring Physical Sociopolitical Mobilization</div>
    <div class="hero-sub">How political talk on Bluesky, YouTube and Twitch tracks with US protest activity</div>
  </div>
  <div class="chip"><span class="dot"></span>{start:%b %d} – {end:%b %d, %Y} &nbsp;·&nbsp; {", ".join(order)}</div>
</div>""", unsafe_allow_html=True)

n = len(rec)
political = rec["label"].isin(["ACTIVE", "PASSIVE"]).sum()
kpi_row([
    ("Records analyzed", f"{n:,}", "classified &amp; source-dated", "#6366f1"),
    ("Political share", f"{political / n:.1%}" if n else "—", "ACTIVE + PASSIVE", LABEL_COLORS["PASSIVE"]),
    ("ACTIVE share", f"{(rec['label'] == 'ACTIVE').mean():.1%}" if n else "—", "calls to action", LABEL_COLORS["ACTIVE"]),
    ("GDELT records", f"{len(gd_f):,}" if not gdelt.empty else "—", "US events in range" if not gdelt.empty else "CSV not found", "#94a3b8"),
    ("Classification cost", f"${lab_f['cost_usd'].sum():,.2f}", "Jev 1.14 · in range", "#22d3ee"),
])

if rec.empty:
    st.info("No records in the selected range.")
    st.stop()

counts = rec.groupby(["platform_group", "label"]).size().unstack(fill_value=0).reindex(index=order, columns=LABELS, fill_value=0)
shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)

SECTIONS = ["Overview", "RQ1 · Platforms", "RQ2 · Thanksgiving", "RQ3 · GDELT", "Negative control", "Engagement", "Data quality", "Methods"]
if hasattr(st, "segmented_control"):
    view = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="view", label_visibility="collapsed")
else:
    view = st.radio("Section", SECTIONS, horizontal=True, key="view", label_visibility="collapsed")
view = view or SECTIONS[0]
st.write("")

# ─────────────────────────────────────────────────────────────────────────────
# Overview
# ─────────────────────────────────────────────────────────────────────────────
if view == "Overview":
    pol_share = (shares["ACTIVE"] + shares["PASSIVE"]).dropna()
    tiles = []
    if len(pol_share):
        tiles.append(("Most political", f"<b>{pol_share.idxmax()}</b>: {pol_share.max():.1%} of records are ACTIVE or PASSIVE"
                      + (f", vs {pol_share.min():.1%} on {pol_share.idxmin()}." if len(pol_share) > 1 else ".")))
        tiles.append(("Most calls to action", f"<b>{shares['ACTIVE'].idxmax()}</b>: {shares['ACTIVE'].max():.1%} of records are ACTIVE."))
    if not gd_f.empty:
        peak = gd_f.groupby("day").size()
        tiles.append(("Protest peak", f"<b>{peak.idxmax():%b %d}</b>: {peak.max():,} GDELT protest records in one day."))
    st.markdown('<div class="insights">' + "".join(
        f'<div class="insight"><div class="insight-t">{t}</div><div class="insight-b">{b_}</div></div>' for t, b_ in tiles)
        + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        section("Classification mix by platform", "Share of each platform's records in each class.")
        mix = (shares * 100).reset_index().melt(id_vars="platform_group", var_name="label", value_name="share")
        mix["text"] = mix["share"].map(lambda v: f"{v:.0f}%" if v >= 6 else "")
        fig = px.bar(mix, y="platform_group", x="share", color="label", orientation="h", text="text",
                     color_discrete_map=LABEL_COLORS, category_orders={"label": LABELS, "platform_group": order[::-1]},
                     custom_data=["label"])
        fig.update_traces(marker_line_color="#0b1120", marker_line_width=2, textposition="inside",
                          insidetextanchor="middle", textfont_color="#f8fafc",
                          hovertemplate="%{y} · %{customdata[0]}: %{x:.1f}%<extra></extra>")
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        fig.update_yaxes(title_text="")
        st.plotly_chart(style(fig, 300, hover="closest"))
    with c2:
        section("Daily records by platform", "Source-dated classified records per day.")
        vol = rec.groupby(["day", "platform_group"]).size().reset_index(name="records")
        fig = px.bar(vol, x="day", y="records", color="platform_group", color_discrete_map=PLATFORM_COLORS,
                     category_orders={"platform_group": order})
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(mark(style(fig, 300), **marks))

    section("Daily ACTIVE and PASSIVE share",
            f"Share of {'all' if base == 'All records' else 'political'} records per platform-day "
            f"(platform-days with fewer than {min_n} records hidden).")
    long = daily.melt(id_vars=["day", "platform_group"], value_vars=["ACTIVE share", "PASSIVE share"],
                      var_name="label", value_name="share")
    long["label"] = long["label"].str.replace(" share", "")
    fig = px.line(long, x="day", y="share", color="platform_group", facet_col="label",
                  color_discrete_map=PLATFORM_COLORS, category_orders={"platform_group": order, "label": ["ACTIVE", "PASSIVE"]})
    fig.update_traces(line_width=2)
    fig.update_yaxes(tickformat=".0%", matches=None, showticklabels=True)
    st.plotly_chart(mark(style(fig, 380, top=80), **marks))

# ─────────────────────────────────────────────────────────────────────────────
# RQ1 — platform differences
# ─────────────────────────────────────────────────────────────────────────────
if view == "RQ1 · Platforms":
    rq_banner("Research question 1", "Do ACTIVE and PASSIVE proportions differ between Bluesky, YouTube and Twitch?",
              "video platforms (YouTube, Twitch) have a lower political share than text-based Bluesky.")

    table = counts.loc[counts.sum(axis=1) > 0]
    table = table.loc[:, table.sum() > 0]
    cards = []
    if len(table) >= 2 and table.shape[1] >= 2:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        cards.append(dict(title="Chi-square test of independence (platform × class)",
                          h0="the ACTIVE / PASSIVE / NULL distribution is the same on every platform.",
                          h1="the distribution differs between platforms.",
                          stat=f"χ²({dof}) = {chi2:,.1f} · {p_text(p)} · Cramér's V = {cramers_v(chi2, table):.3f}",
                          badges=badge_decision(p) + badge_agree(p < ALPHA)))
    video = [p_ for p_ in ["YouTube", "Twitch"] if p_ in order]
    two = None
    if "Bluesky" in order and video:
        t_row, v_row = counts.loc["Bluesky"], counts.loc[video].sum()
        two = pd.DataFrame([[t_row.ACTIVE + t_row.PASSIVE, t_row.NULL], [v_row.ACTIVE + v_row.PASSIVE, v_row.NULL]],
                           index=["Text", "Video"], columns=["Political", "NULL"])
        if (two.sum(axis=1) > 0).all() and (two.sum() > 0).all():
            chi2_h, p_h, dof_h, _ = stats.chi2_contingency(two)
            s_t = two.loc["Text", "Political"] / two.loc["Text"].sum()
            s_v = two.loc["Video", "Political"] / two.loc["Video"].sum()
            cards.append(dict(title="Text vs video platforms (political vs NULL)",
                              h0="Bluesky and the video platforms have the same political share.",
                              h1=f"{' + '.join(video)} have a <i>lower</i> political share than Bluesky.",
                              stat=f"Bluesky {s_t:.1%} vs video {s_v:.1%} ({(s_v - s_t) * 100:+.1f} pp) · "
                                   f"χ²({dof_h}) = {chi2_h:,.1f} · {p_text(p_h)}",
                              badges=badge_decision(p_h) + badge_agree(bool(p_h < ALPHA and s_v < s_t))))
        else:
            two = None
    if cards:
        verdict_cards(cards)
    else:
        st.info("Select at least two platforms with data for the RQ1 tests.")

    c1, c2 = st.columns([1.1, 1])
    with c1:
        section("Class distribution by platform")
        tbl = pd.DataFrame({"Records": counts.sum(axis=1)})
        for lab in LABELS:
            tbl[f"{lab} %"] = 100 * shares[lab]
        tbl["Political %"] = tbl["ACTIVE %"] + tbl["PASSIVE %"]
        st.dataframe(tbl.rename_axis("Platform").reset_index(), hide_index=True, column_config={
            "Records": st.column_config.NumberColumn(format="%,d"),
            **{f"{c} %": st.column_config.NumberColumn(format="%.1f%%") for c in LABELS + ["Political"]}})
    with c2:
        section("Political share: text vs video", "Share of records classified ACTIVE or PASSIVE.")
        if two is not None:
            ps = (two["Political"] / two.sum(axis=1) * 100).rename(index={"Text": "Bluesky (text)", "Video": "Video platforms"})
            fig = go.Figure(go.Bar(x=ps.values, y=ps.index, orientation="h", marker_color=[PLATFORM_COLORS["Bluesky"], NEUTRAL],
                                   marker_line_width=0, text=[f"{v:.1f}%" for v in ps.values], textposition="outside",
                                   textfont_color="#e2e8f0", width=0.5, hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
            fig.update_xaxes(ticksuffix="%", range=[0, max(ps.max() * 1.25, 1)])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style(fig, 210, legend=False, hover="closest"))
        else:
            st.info("Requires Bluesky and at least one video platform.")

    section("Does the class mix change over time within each platform?",
            "Chi-square test of class × week, per platform. H₀: the class distribution is the same every week.")
    rows = []
    weekly = rec.assign(week=rec["day"].dt.to_period("W").dt.start_time)
    for plat in order:
        ct = weekly[weekly["platform_group"].eq(plat)].groupby(["week", "label"]).size().unstack(fill_value=0)
        ct = ct.loc[ct.sum(axis=1) > 0, ct.sum() > 0]
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            c, p_w, dof_w, _ = stats.chi2_contingency(ct)
            rows.append({"Platform": plat, "Weeks": ct.shape[0], "χ²": c, "df": dof_w, "p": fmt_p(p_w),
                         "Decision": decision(p_w), "Cramér's V": cramers_v(c, ct)})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "χ²": st.column_config.NumberColumn(format="%.1f"), "Cramér's V": st.column_config.NumberColumn(format="%.3f")})

# ─────────────────────────────────────────────────────────────────────────────
# RQ2 — Thanksgiving
# ─────────────────────────────────────────────────────────────────────────────
if view == "RQ2 · Thanksgiving":
    rq_banner("Research question 2", "Does the class mix change before, during and after Thanksgiving (Nov 26, 2026)?",
              "the PASSIVE share rises; ACTIVE may rise but is offset by more NULL posts.")
    options = LABELS if base == "All records" else ["ACTIVE", "PASSIVE"]
    test_label = st.radio("Class tested", options, index=options.index("PASSIVE"), horizontal=True)
    col = f"{test_label} share"

    res = thanksgiving_tests(daily, col, order, desired="increase")
    cards = []
    for plat in order:
        r_ = res[(res["Platform"] == plat) & (res["Window"] == "During")]
        if r_.empty:
            continue
        r_ = r_.iloc[0]
        ok = None if pd.isna(r_["_p"]) else bool(r_["_p"] < ALPHA and r_["_t"] > 0)
        cards.append(dict(title=f"{plat} · During Thanksgiving ({r_['Dates']})",
                          h0=f"the mean daily {test_label} share in the window equals the mean on other days.",
                          h1=f"the {test_label} share is <i>higher</i> around Thanksgiving.",
                          stat=(f"{r_['Window mean']:.1f}% vs {r_['Other days mean']:.1f}% ({r_['Δ (pp)']:+.1f} pp) · "
                                f"Welch t = {r_['_t']:.2f} · {p_text(r_['_p'])}") if ok is not None else "Not enough days with data.",
                          badges=badge_decision(r_["_p"]) + (badge_agree(ok) if ok is not None else "")))
    if cards:
        verdict_cards(cards)
        st.caption("Main comparison: the During window vs all days outside the three windows. All windows are in the table below.")

    fig = px.line(daily, x="day", y=col, color="platform_group", color_discrete_map=PLATFORM_COLORS,
                  category_orders={"platform_group": order}, markers=True)
    fig.update_traces(line_width=2, marker_size=6)
    fig.add_vrect(x0=(THANKSGIVING - pd.Timedelta(days=5)).strftime("%Y-%m-%d"), x1=(THANKSGIVING + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                  fillcolor="#94a3b8", opacity=0.07, line_width=0)
    fig.add_vrect(x0=(THANKSGIVING - pd.Timedelta(days=2)).strftime("%Y-%m-%d"), x1=(THANKSGIVING + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                  fillcolor="#94a3b8", opacity=0.12, line_width=0)
    fig.update_yaxes(tickformat=".0%", title_text=f"{test_label} share")
    section(f"Daily {test_label} share around Thanksgiving", "Light band: Nov 21 – Dec 1 (all windows). Darker band: the During window.")
    st.plotly_chart(mark(style(fig, 360), **marks))

    section("All windows")
    st.caption("Welch t-tests: each five-day window (centered 3 days before, on, and 3 days after Thanksgiving) is compared "
               "with platform-days outside all three windows. Windows overlap by design.")
    st.dataframe(res.drop(columns=["_p", "_t", "_ok"]), hide_index=True, column_config={
        "Window mean": st.column_config.NumberColumn(format="%.1f%%"),
        "Other days mean": st.column_config.NumberColumn(format="%.1f%%"),
        "Δ (pp)": st.column_config.NumberColumn(format="%+.1f"), "t": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"α = {ALPHA}. Agrees = H₀ rejected with the share higher in the window, as hypothesized. "
               "The Nov 27 database outage falls inside the During/After windows; treat those results with care.")


# ─────────────────────────────────────────────────────────────────────────────
# RQ3 — GDELT
# ─────────────────────────────────────────────────────────────────────────────
if view == "RQ3 · GDELT":
    rq_banner("Research question 3", "Is online ACTIVE communication associated with offline mobilization?",
              "five-day ACTIVE averages centered <b>before</b> (−2 days) and <b>on</b> a day correlate with that day's "
              "GDELT protest records; averages centered <b>after</b> (+2 days) do not.")
    if gdelt.empty:
        st.warning(f"GDELT file not found: place `{GDELT_CSV.name}` next to app.py.")
    elif gd_f.empty:
        st.info("No GDELT records in the selected range.")
    else:
        gd = gd_f.groupby("day").size().rename("events").reset_index().sort_values("day")
        gd["ma"] = gd["events"].rolling(ma_window, min_periods=1).mean()

        # Linear regression of five-day ACTIVE averages on daily GDELT records.
        active = daily.pivot(index="day", columns="platform_group", values="ACTIVE share").sort_index()
        active = active.reindex(pd.date_range(active.index.min(), active.index.max(), freq="D")) if not active.empty else active
        rows, points = [], []
        for plat in [p_ for p_ in order if p_ in active.columns]:
            avg = active[plat].rolling(5, center=True, min_periods=3).mean()
            for name, off in RQ3_WINDOWS.items():
                m = avg.shift(-off).rename("active").rename_axis("day").reset_index().merge(gd[["day", "events"]], on="day").dropna()
                expected = "No association" if name == "After" else "Positive association"
                row = {"Platform": plat, "Window": name, "Days": len(m), "Slope": np.nan, "r": np.nan, "R²": np.nan, "p": "—",
                       "Decision": "—", "Expected": expected, "Agrees with hypothesis": "—", "_p": np.nan, "_ok": None}
                if len(m) >= 5 and m["events"].nunique() > 1 and m["active"].nunique() > 1:
                    r = stats.linregress(m["events"], m["active"])
                    ok = (r.pvalue >= ALPHA) if name == "After" else (r.pvalue < ALPHA and r.rvalue > 0)
                    row.update({"Slope": r.slope * 100_000, "r": r.rvalue, "R²": r.rvalue ** 2, "p": fmt_p(r.pvalue),
                                "Decision": decision(r.pvalue), "Agrees with hypothesis": agreement(bool(ok)),
                                "_p": r.pvalue, "_ok": bool(ok)})
                    points.append(m.assign(Platform=plat, Window=name, fit=r.intercept + r.slope * m["events"]))
                rows.append(row)

        if rows:
            res = pd.DataFrame(rows)
            cards = []
            for plat, g in res.groupby("Platform", sort=False):
                g = g.set_index("Window")
                if g["_ok"].isna().all():
                    continue
                parts = "<br>".join(f"<b>{w}:</b> r = {g.loc[w, 'r']:.3f}, {p_text(g.loc[w, '_p'])}" if pd.notna(g.loc[w, "r"])
                                    else f"<b>{w}:</b> insufficient data" for w in RQ3_WINDOWS if w in g.index)
                small = "".join(
                    f'<span class="badge {"b-na" if g.loc[w, "_ok"] is None else ("b-yes" if g.loc[w, "_ok"] else "b-no")}">'
                    f'{w}: {"—" if g.loc[w, "_ok"] is None else ("✓" if g.loc[w, "_ok"] else "✗")} '
                    f'{decision(g.loc[w, "_p"])}</span>' for w in RQ3_WINDOWS if w in g.index)
                all_ok = bool(g["_ok"].dropna().all()) if g["_ok"].notna().all() else None
                cards.append(dict(title=f"{plat}",
                                  h0="no linear relationship between the five-day ACTIVE average and daily GDELT records (slope = 0).",
                                  h1="Before and During: significant positive association · After: no significant association.",
                                  stat=parts,
                                  badges=small + (badge_agree(all_ok, "Fully agrees with our hypothesis" if all_ok
                                                              else "Does not fully agree with our hypothesis")
                                                  if all_ok is not None else '<span class="badge b-na">Some windows lack data</span>')))
            if cards:
                verdict_cards(cards)
                st.caption("Each window's regression is a separate test of H₀. ✓ = matches the hypothesized result for that window.")

        section("Protest records and ACTIVE share over time",
                f"GDELT records with a {ma_window}-day moving average (top) and the daily ACTIVE share per platform (bottom).")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5])
        fig.add_trace(go.Bar(x=gd["day"], y=gd["events"], name="GDELT records", marker_color=NEUTRAL, marker_line_width=0), 1, 1)
        fig.add_trace(go.Scatter(x=gd["day"], y=gd["ma"], name=f"{ma_window}-day average", mode="lines",
                                 line=dict(color="#e2e8f0", width=2)), 1, 1)
        for plat in order:
            s = daily[daily["platform_group"].eq(plat)]
            fig.add_trace(go.Scatter(x=s["day"], y=s["ACTIVE share"], name=plat, mode="lines",
                                     line=dict(color=PLATFORM_COLORS[plat], width=2)), 2, 1)
        fig.update_yaxes(title_text="Event records", row=1, col=1)
        fig.update_yaxes(title_text="ACTIVE share", tickformat=".0%", row=2, col=1)
        st.plotly_chart(mark(style(fig, 520), **marks))

        section("Regression results", "Linear regression of the five-day ACTIVE average on daily GDELT records. "
                "Slope = change in ACTIVE share (percentage points) per 1,000 GDELT records.")
        if rows:
            st.dataframe(res.drop(columns=["_p", "_ok"]), hide_index=True, column_config={
                "Slope": st.column_config.NumberColumn("Slope (pp / 1k records)", format="%.3f"),
                "r": st.column_config.NumberColumn(format="%.3f"), "R²": st.column_config.NumberColumn(format="%.3f")})
        if points:
            pts = pd.concat(points, ignore_index=True)
            win = st.radio("Scatter window", list(RQ3_WINDOWS), index=1, horizontal=True)
            sel = pts[pts["Window"].eq(win)]
            fig = px.scatter(sel, x="events", y="active", color="Platform", color_discrete_map=PLATFORM_COLORS,
                             category_orders={"Platform": order}, hover_data={"day": "|%b %d"})
            fig.update_traces(marker=dict(size=9, line=dict(color="#0b1120", width=2)))
            for plat, s in sel.groupby("Platform"):
                s = s.sort_values("events")
                fig.add_trace(go.Scatter(x=s["events"], y=s["fit"], mode="lines", showlegend=False, hoverinfo="skip",
                                         line=dict(color=PLATFORM_COLORS[plat], width=2)))
            fig.update_xaxes(title_text="GDELT records that day")
            fig.update_yaxes(title_text=f"ACTIVE five-day average ({win.lower()})", tickformat=".0%")
            st.plotly_chart(style(fig, 380, hover="closest"))
        st.caption("Temporal association only: individual posts are not matched to individual events. GDELT counts are event "
                   "records, not attendance; days outside the CSV's coverage are excluded rather than treated as zero.")

        # Class share among records posted on days when each GDELT event category occurred.
        section("Class share by GDELT event category",
                "Share of each platform's records posted on days when that event category appears in GDELT. "
                "Most categories occur almost every day, so the difference view shows how each one departs from the "
                "all-days baseline.")
        cat_opts = ["ACTIVE", "PASSIVE"] + (["ACTIVE + PASSIVE"] if base == "All records" else [])
        cc1, cc2 = st.columns(2)
        cat_class = cc1.radio("Class", cat_opts, horizontal=True, key="cat_class")
        cat_view = cc2.radio("Show", ["Share (%)", "Difference from all days (pp)"], horizontal=True, key="cat_view")

        dc = rec.groupby(["day", "platform_group", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
        num = dc["ACTIVE"] + dc["PASSIVE"] if cat_class == "ACTIVE + PASSIVE" else dc[cat_class]
        den = dc[LABELS].sum(axis=1) if base == "All records" else dc["ACTIVE"] + dc["PASSIVE"]
        nd_ = pd.DataFrame({"num": num, "den": den}).reset_index()
        nd_ = nd_[nd_["day"].isin(set(gd_f["day"]))]          # only days inside the GDELT file's coverage
        base_share = nd_.groupby("platform_group")[["num", "den"]].sum()
        base_share = 100 * base_share["num"] / base_share["den"].replace(0, np.nan)

        cat_days = gd_f.groupby("EventCategory")["day"].agg(lambda d: set(d))
        grid, n_days = {}, {}
        for cat, days in cat_days.items():
            sub = nd_[nd_["day"].isin(days)].groupby("platform_group")[["num", "den"]].sum()
            grid[cat] = 100 * sub["num"] / sub["den"].replace(0, np.nan)
            n_days[cat] = len(days)
        heat = pd.DataFrame(grid).T.reindex(columns=[p_ for p_ in order]).sort_index()
        if heat.dropna(how="all").empty:
            st.info("No overlap between GDELT categories and classified records in this range.")
        else:
            diff = cat_view.startswith("Difference")
            z = heat.sub(base_share.reindex(heat.columns), axis=1) if diff else heat
            text = z.map(lambda v: "" if pd.isna(v) else (f"{v:+.2f}" if diff else f"{v:.2f}%"))
            days_col = [n_days[c] for c in z.index]
            fig = go.Figure(go.Heatmap(
                z=z.values, x=list(z.columns), y=list(z.index), text=text.values, texttemplate="%{text}",
                textfont=dict(size=12, color="#f8fafc"),
                customdata=np.repeat(np.array(days_col)[:, None], z.shape[1], axis=1),
                hovertemplate="%{y} · %{x}<br>" + ("%{z:+.2f} pp vs all days" if diff else "%{z:.2f}%")
                              + "<br>%{customdata} days with this category<extra></extra>",
                colorscale=([[0, "#3b82f6"], [0.5, "#1e293b"], [1, "#f97316"]] if diff
                            else [[0, "#131c31"], [0.5, "#3f3f9e"], [1, "#7c7cf0"]]),
                zmid=0 if diff else None, xgap=2, ygap=2,
                showscale=False))
            fig.update_yaxes(autorange="reversed", title_text="", showgrid=False)
            fig.update_xaxes(side="top", title_text="")
            st.plotly_chart(style(fig, 70 + 30 * len(z), legend=False, hover="closest"))
            st.caption(f"All-days baseline ({cat_class}): " + " · ".join(f"{p_} {v:.2f}%" for p_, v in base_share.reindex(order).items() if pd.notna(v))
                       + f". Proportion base: {base.lower()}. A category's days overlap heavily with other categories, so cells "
                         "are not independent; treat this as descriptive.")

        with st.expander("GDELT event categories and locations"):
            c1, c2 = st.columns(2)
            cats = gd_f["EventCategory"].value_counts().rename_axis("Category").reset_index(name="records")
            fig = px.bar(cats, x="records", y="Category", orientation="h")
            fig.update_traces(marker_color=NEUTRAL, marker_line_width=0)
            fig.update_yaxes(autorange="reversed", title_text="")
            c1.plotly_chart(style(fig, 360, legend=False, hover="closest"))
            if "ActionGeo_FullName" in gd_f:
                locs = gd_f["ActionGeo_FullName"].value_counts().head(15).rename_axis("Location").reset_index(name="records")
                fig = px.bar(locs, x="records", y="Location", orientation="h")
                fig.update_traces(marker_color=NEUTRAL, marker_line_width=0)
                fig.update_yaxes(autorange="reversed", title_text="")
                c2.plotly_chart(style(fig, 360, legend=False, hover="closest"))

# ─────────────────────────────────────────────────────────────────────────────
# Negative control — RQ2 repeated on LLM-generated posts
# ─────────────────────────────────────────────────────────────────────────────
if view == "Negative control":
    rq_banner("Negative control · RQ2 pipeline check",
              "Does our pipeline produce a Thanksgiving effect on posts that contain none?",
              "on LLM-generated posts, the PASSIVE share in the Before, During and After windows is <i>not</i> significantly "
              "different from other days; we expect to <b>fail to reject H₀</b> in all three comparisons.")
    neg, neg_source = None, None
    try:
        if DEMO_MODE:
            if demo_negative is None:
                raise RuntimeError("no negative-control data in this demo snapshot")
            neg, neg_source = demo_negative, demo_meta.get("negative_source", "sampling_log.created_day")
        elif snapshot_fresh("negative_v4"):
            neg, neg_source = load_negative()
        else:
            with st.spinner("Loading negative-control classifications…"):
                neg, neg_source = load_negative()
    except Exception as exc:
        st.warning(f"Could not load `{NEG_DB}`: {exc}")
    if neg is not None:
        all_days = neg["day"].nunique()
        if all_days < 10:
            st.warning(
                f"The negative control can't be tested by window yet. Its only date is `{neg_source}` (when the batch "
                f"was classified), so all {len(neg):,} generated posts fall on {all_days} day(s) "
                f"({neg['day'].min():%b %d} – {neg['day'].max():%b %d}). The Before / During / After comparison needs each "
                "post to carry its own date across the collection period. If the table gets a per-post date column "
                "(e.g. `created_at`), this test runs automatically.")
        else:
            neg_f = neg[neg["day"].between(start, end) & (neg["platform_group"].isin(platforms) | neg["platform_group"].eq("Other"))]
            if neg_f.empty:
                st.info("No negative-control records in the selected range.")
            else:
                options = LABELS if base == "All records" else ["ACTIVE", "PASSIVE"]
                c1, c2 = st.columns([1, 1])
                neg_label = c1.radio("Class tested", options, index=options.index("PASSIVE"), horizontal=True, key="neg_label")
                per_day = neg_f.groupby(["platform_group", "day"]).size()
                neg_min = c2.slider("Min. records per platform-day (negative control)", 1, 50,
                                    int(min(min_n, max(1, per_day.median() // 2))), key="neg_min",
                                    help="The generated sample is much smaller than the real data, so it has its own threshold.")
                ncol = f"{neg_label} share"
                groups = [g_ for g_ in PLATFORMS + ["Other"] if g_ in set(neg_f["platform_group"])]
                nd = daily_shares(neg_f, base, neg_min)
                pooled = daily_shares(neg_f.assign(platform_group="All platforms"), base, neg_min)

                tg_lo, tg_hi = THANKSGIVING - pd.Timedelta(days=5), THANKSGIVING + pd.Timedelta(days=5)
                n_days = neg_f["day"].nunique()
                in_win = neg_f["day"].between(tg_lo, tg_hi)
                with st.expander("Data diagnostics", expanded=n_days < 10 or not in_win.any()):
                    d1, d2, d3, d4 = st.columns(4)
                    d1.metric("Generated records", f"{len(neg_f):,}")
                    d2.metric("Distinct days", f"{n_days}")
                    d3.metric("Records in Nov 21 – Dec 1", f"{int(in_win.sum()):,}")
                    d4.metric("Median records / platform-day", f"{per_day.median():.0f}")
                    st.caption(f"Dated by `{neg_source}` · range {neg_f['day'].min():%b %d, %Y} – {neg_f['day'].max():%b %d, %Y} · "
                               f"{(per_day < neg_min).sum()} of {len(per_day)} platform-days fall below the minimum of {neg_min}.")
                    if neg_source.endswith("classified_at") or n_days < 10:
                        st.warning("The generated posts span only a few days, so the before/during/after windows cannot be compared "
                                   "with the rest of the period. Each generated post needs a date spread across the collection "
                                   "period (e.g. a `created_at` column), which the app will pick up automatically.")
                    elif not in_win.any():
                        st.warning("No generated posts are dated within Nov 21 – Dec 1, so the Thanksgiving windows are empty.")
                    st.dataframe(per_day.rename("records").reset_index().pivot(index="day", columns="platform_group", values="records")
                                 .fillna(0).astype(int).reset_index().rename(columns={"day": "Day"}), hide_index=True, height=240)
                if len(groups) > 1:
                    nd, groups = pd.concat([pooled, nd], ignore_index=True), ["All platforms"] + groups
                nres = thanksgiving_tests(nd, ncol, groups, desired="none")

                cards = []
                for plat, g in nres.groupby("Platform", sort=False):
                    g = g.set_index("Window")
                    lines = "<br>".join(
                        f"<b>{w}</b> ({g.loc[w, 'Dates']}): {g.loc[w, 'Window mean']:.1f}% vs {g.loc[w, 'Other days mean']:.1f}% · "
                        f"t = {g.loc[w, '_t']:.2f}, {p_text(g.loc[w, '_p'])}" if g.loc[w, "_ok"] is not None
                        else f"<b>{w}</b>: insufficient data" for w in TG_WINDOWS)
                    small = "".join(
                        f'<span class="badge {"b-na" if g.loc[w, "_ok"] is None else ("b-yes" if g.loc[w, "_ok"] else "b-no")}">'
                        f'{w}: {"—" if g.loc[w, "_ok"] is None else ("✓" if g.loc[w, "_ok"] else "✗")} {decision(g.loc[w, "_p"])}</span>'
                        for w in TG_WINDOWS)
                    oks = [g.loc[w, "_ok"] for w in TG_WINDOWS]
                    overall = ('<span class="badge b-na">Some windows lack data</span>' if any(o is None for o in oks)
                               else badge_agree(all(oks), "Fully agrees: no pipeline effect" if all(oks)
                                                else "Does not agree: possible pipeline effect"))
                    cards.append(dict(title=plat, h0=f"the mean daily {neg_label} share in the window equals the mean on other days.",
                                      h1="no difference in any window (fail to reject H₀ for Before, During and After).",
                                      stat=lines, badges=small + overall))
                verdict_cards(cards)
                st.caption(f"Data: `{NEG_DB}`, dated by {neg_source}. Three separate Welch t-tests per platform; "
                           f"✓ = H₀ not rejected at α = {ALPHA}, as desired for a negative control.")

                fig = px.line(nd, x="day", y=ncol, color="platform_group", markers=True,
                              color_discrete_map={**PLATFORM_COLORS, "All platforms": "#e2e8f0", "Other": NEUTRAL},
                              category_orders={"platform_group": groups})
                fig.update_traces(line_width=2, marker_size=6)
                fig.add_vrect(x0=(THANKSGIVING - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                              x1=(THANKSGIVING + pd.Timedelta(days=5)).strftime("%Y-%m-%d"), fillcolor="#94a3b8", opacity=0.07, line_width=0)
                fig.add_vrect(x0=(THANKSGIVING - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                              x1=(THANKSGIVING + pd.Timedelta(days=2)).strftime("%Y-%m-%d"), fillcolor="#94a3b8", opacity=0.12, line_width=0)
                fig.update_yaxes(tickformat=".0%", title_text=f"{neg_label} share")
                section(f"Daily {neg_label} share in generated posts", "Light band: Nov 21 – Dec 1 (all windows). Darker band: the During window.")
                st.plotly_chart(mark(style(fig, 360), **marks))

                section("All windows", "Desired result for every row: Fail to reject H₀.")
                st.dataframe(nres.drop(columns=["_p", "_t", "_ok"]), hide_index=True, column_config={
                    "Window mean": st.column_config.NumberColumn(format="%.1f%%"),
                    "Other days mean": st.column_config.NumberColumn(format="%.1f%%"),
                    "Δ (pp)": st.column_config.NumberColumn(format="%+.1f"), "t": st.column_config.NumberColumn(format="%.2f")})

# ─────────────────────────────────────────────────────────────────────────────
# Engagement
# ─────────────────────────────────────────────────────────────────────────────
if view == "Engagement":
    section("Engagement by classification", "Each source uses its own measure; values are not comparable across sources.")
    eg = rec.dropna(subset=["engagement"])
    if eg.empty:
        st.info("No engagement data for this selection.")
    else:
        summ = eg.groupby(["metric", "label"])["engagement"].agg(Records="size", Mean="mean", Median="median").reset_index()
        fig = px.bar(summ, x="label", y="Mean", color="label", facet_col="metric", facet_col_wrap=3,
                     color_discrete_map=LABEL_COLORS, category_orders={"label": LABELS}, facet_col_spacing=0.06,
                     facet_row_spacing=0.18)
        fig.update_traces(marker_line_width=0, width=0.55, hovertemplate="%{x}: %{y:,.2f}<extra></extra>")
        fig.update_yaxes(matches=None, showticklabels=True, title_text="")
        fig.update_xaxes(title_text="")
        rows_needed = int(np.ceil(summ["metric"].nunique() / 3))
        section("Mean engagement per record")
        st.plotly_chart(style(fig, 300 * rows_needed, legend=False, hover="closest"))

        tests = []
        for metric, s in eg.groupby("metric"):
            a, p_ = s.loc[s["label"].eq("ACTIVE"), "engagement"], s.loc[s["label"].eq("PASSIVE"), "engagement"]
            row = {"Measure": metric, "ACTIVE n": len(a), "PASSIVE n": len(p_),
                   "ACTIVE median": a.median() if len(a) else np.nan, "PASSIVE median": p_.median() if len(p_) else np.nan,
                   "ACTIVE mean": a.mean() if len(a) else np.nan, "PASSIVE mean": p_.mean() if len(p_) else np.nan,
                   "p": "—", "Decision": "—"}
            if len(a) >= 5 and len(p_) >= 5:
                pv = stats.mannwhitneyu(a, p_, alternative="two-sided").pvalue
                row.update({"p": fmt_p(pv), "Decision": decision(pv)})
            tests.append(row)
        section("ACTIVE vs PASSIVE engagement", "Mann-Whitney U test (engagement is heavily skewed, so ranks are used). "
                "H₀: ACTIVE and PASSIVE records have the same engagement distribution. Exploratory: no directional hypothesis.")
        st.dataframe(pd.DataFrame(tests), hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in ["ACTIVE median", "PASSIVE median", "ACTIVE mean", "PASSIVE mean"]})

# ─────────────────────────────────────────────────────────────────────────────
# Data quality
# ─────────────────────────────────────────────────────────────────────────────
if view == "Data quality":
    for w in load_warnings + volume_warnings:
        st.warning(f"Source unavailable — {w}")
    q = st.columns(4)
    q[0].metric("Labeled records (all time)", f"{coverage['Labeled'].sum():,}")
    q[1].metric("Matched to source", f"{coverage['Matched'].sum() / max(coverage['Labeled'].sum(), 1):.1%}")
    q[2].metric("Mean classifier confidence", f"{labels['confidence'].mean():.2f}" if labels["confidence"].notna().any() else "—")
    q[3].metric("Total cost (all time)", f"${labels['cost_usd'].sum():,.2f}")

    section("Collection volume by source", "Each source uses its own timestamp, so volumes are not directly comparable.")
    if not vol_f.empty:
        fig = px.line(vol_f, x="day", y="records", color="source", log_y=True)
        fig.update_traces(line_width=2)
        fig.update_yaxes(title_text="Records (log scale)")
        st.plotly_chart(mark(style(fig, 340), **marks))

    c1, c2 = st.columns(2)
    with c1:
        section("Classifications per day", "By classification date.")
        cls = lab_f.groupby(["classified_day", "platform_group"]).size().reset_index(name="records")
        fig = px.bar(cls, x="classified_day", y="records", color="platform_group", color_discrete_map=PLATFORM_COLORS,
                     category_orders={"platform_group": order})
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(mark(style(fig, 300), **marks))
    with c2:
        section("Classification cost per day", "USD, by classification date.")
        cost = lab_f.groupby("classified_day")["cost_usd"].sum().reset_index()
        fig = px.line(cost, x="classified_day", y="cost_usd", markers=True)
        fig.update_traces(line=dict(color=NEUTRAL, width=2), marker_size=6)
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(mark(style(fig, 300, legend=False), **marks))

    c1, c2 = st.columns(2)
    with c1:
        section("Source join coverage", "Labeled records that matched a source row with a timestamp.")
        st.dataframe(coverage, hide_index=True, column_config={
            "Labeled": st.column_config.NumberColumn(format="%,d"), "Matched": st.column_config.NumberColumn(format="%,d"),
            "Match rate": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    with c2:
        section("Classifier confidence by class")
        conf = labels[labels["platform_group"].isin(platforms)].pivot_table(
            index="platform_group", columns="label", values="confidence", aggfunc="mean").reindex(index=order)
        st.dataframe(conf.reindex(columns=[c for c in LABELS if c in conf.columns]).rename_axis("Platform").reset_index(),
                     hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in LABELS})

    st.markdown("**Known collection gaps:** PostgreSQL outages on Nov 14 and Nov 27, 2026 (dashed markers); "
                "Bluesky collector repaired Nov 20, 2026. Bluesky `created_at` values outside Sep 23, 2026 – today are excluded as malformed.")

# ─────────────────────────────────────────────────────────────────────────────
# Methods
# ─────────────────────────────────────────────────────────────────────────────
if view == "Methods":
    st.markdown(f"""
#### Classification
Records are sampled daily from each platform and classified by **Jev 1.14** (decision model, language-model track),
the classifier validated in Project 2, into three mutually exclusive classes:

| Class | Definition |
|---|---|
| **ACTIVE** | Calls to action or encouragement to participate (protests, fundraisers, voting, etc.) |
| **PASSIVE** | Political information, commentary or discussion without an immediate call to action |
| **NULL** | Unrelated to the sociopolitical topics under study |

#### Data
| Source | Records | Timestamp used | Engagement measure |
|---|---|---|---|
| Bluesky | posts | `created_at` | likes + reposts + replies + quotes + bookmarks |
| YouTube | comments | `published_at` | comment likes |
| Twitch | clips / streams / chat | `created_at` / `started_at` / first message | views / average viewers / messages |
| GDELT | US protest-related events (cleaned CSV) | event date | — |

#### Hypotheses and decisions
Every test reports its p-value and a decision at α = {ALPHA}: **Reject H₀** if p < α, otherwise **Fail to reject H₀**.
"Agrees with hypothesis" checks the decision *and* the direction against our prediction.

| Test | H₀ | Our hypothesis | Agrees when |
|---|---|---|---|
| RQ1 chi-square | Class distribution is the same on all platforms | Platforms differ | H₀ rejected |
| RQ1 text vs video | Equal political share | Video platforms lower than Bluesky | H₀ rejected and video share < Bluesky |
| RQ2 Welch t-test | Window mean share = other-days mean | Share is higher around Thanksgiving | H₀ rejected and t > 0 |
| RQ3 regression (Before, During) | Slope = 0 | Positive association | H₀ rejected and r > 0 |
| RQ3 regression (After) | Slope = 0 | No association | H₀ not rejected |
| Negative control (Before, During, After) | Window mean share = other-days mean (generated posts) | No difference (pipeline adds no effect) | H₀ not rejected |

#### Statistical tests
- **RQ1:** chi-square test of independence (platform × class) with Cramér's V; a text-vs-video 2×2 test of political share; class × week tests per platform.
- **RQ2:** Welch two-sample t-tests of the daily class share in each five-day window against all days outside the windows.
- **RQ3:** linear regression of five-day centered ACTIVE averages (offsets −2, 0, +2 days) on daily GDELT record counts.
- Significance level α = {ALPHA}. Proportion base, minimum daily sample size and date range are set in the sidebar and apply to every test.

#### Limitations
GDELT records are machine-coded news events, not verified protests or attendance. Platform timestamps measure different
things. Collection gaps (Nov 14, Nov 20, Nov 27) reduce daily sample sizes. Associations are temporal, not causal.
""")

st.markdown('<div class="foot">Team 08 · Rachel Lacey, Charlie He, Jason Li · CS 415, Binghamton University &nbsp;·&nbsp; '
            'Data: team-08_labeled, team-08_bluesky, TwitchStreams, GDELT</div>', unsafe_allow_html=True)
