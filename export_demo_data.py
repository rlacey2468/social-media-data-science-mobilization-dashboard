"""Export an anonymized snapshot of the dashboard data into demo_data/ so the app can run without the databases.

What is exported: for each classified record only its platform, label, date and engagement count,
plus daily collection volumes, classifier confidence/cost, and GDELT event dates/categories/locations.
What is NOT exported: post or chat text, usernames, handles, DIDs, post/comment/message IDs.

Run on the VM from the project folder, after the dashboard has loaded once (so .cache/ exists):
    python export_demo_data.py
"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT / "demo_data"
GDELT_CSV = ROOT / "gdelt_us_protests_cleaned.csv"
GROUP = {"bluesky": "Bluesky", "youtube": "YouTube",
         "twitch_clips": "Twitch", "twitch_streams": "Twitch", "twitch_chat": "Twitch"}


def to_day(values):
    return pd.to_datetime(values, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()


def main():
    missing = [f for f in ("labels.pkl", "records_v2.pkl", "volume.pkl") if not (CACHE / f).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in .cache/. Open the dashboard once first, then rerun.")
    OUT.mkdir(exist_ok=True)

    # Classifications: no ids, only what the Data quality page uses.
    lab = pd.read_pickle(CACHE / "labels.pkl")
    labels = pd.DataFrame({
        "platform": lab["platform"],
        "platform_group": lab["platform"].map(GROUP).fillna("Other"),
        "label": lab["label"].fillna("NULL").astype(str).str.strip().str.upper(),
        "confidence": pd.to_numeric(lab["confidence"], errors="coerce").round(4),
        "cost_usd": pd.to_numeric(lab["cost_usd"], errors="coerce").fillna(0).round(8),
        "classified_day": to_day(lab["classified_at"]).dt.date,
    })
    labels.to_csv(OUT / "labels.csv.gz", index=False)

    # Source-dated records: platform, label, day, engagement only.
    rec, coverage, _ = pd.read_pickle(CACHE / "records_v2.pkl")
    rec = rec[["platform_group", "label", "day", "engagement", "metric"]].copy()
    rec["day"] = rec["day"].dt.date
    rec.to_csv(OUT / "records.csv.gz", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)

    volume, _ = pd.read_pickle(CACHE / "volume.pkl")
    volume.assign(day=pd.to_datetime(volume["day"]).dt.date).to_csv(OUT / "volume.csv.gz", index=False)

    meta = {"exported_at": datetime.now().strftime("%b %d, %Y"), "records": len(rec), "classifications": len(labels)}

    # Negative control (generated posts): platform, label, day only.
    neg_path = next(iter(sorted(CACHE.glob("negative_v*.pkl"), reverse=True)), None)
    if neg_path:
        neg, source = pd.read_pickle(neg_path)
        neg.assign(day=neg["day"].dt.date)[["platform_group", "label", "day"]].to_csv(OUT / "negative.csv.gz", index=False)
        meta["negative_source"] = source

    # GDELT is public data; keep only the columns the dashboard uses.
    if GDELT_CSV.exists():
        g = pd.read_csv(GDELT_CSV, low_memory=False)
        col = "Date" if "Date" in g else "SQLDATE"
        s = g[col]
        if pd.api.types.is_numeric_dtype(s) or s.astype(str).str.fullmatch(r"\d{8}").all():
            day = pd.to_datetime(pd.to_numeric(s, errors="coerce").astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
        else:
            day = to_day(s)
        out = pd.DataFrame({"Date": day.dt.date, "EventCategory": g.get("EventCategory", "Uncategorized")})
        if "ActionGeo_FullName" in g:
            out["ActionGeo_FullName"] = g["ActionGeo_FullName"]
        out.dropna(subset=["Date"]).to_csv(OUT / "gdelt.csv.gz", index=False)

    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:20s} {f.stat().st_size / 1e6:6.2f} MB")
    print("Done. Commit demo_data/ to the repository; never commit .env or .cache/.")


if __name__ == "__main__":
    main()
