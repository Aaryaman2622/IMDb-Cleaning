"""
clean_data.py  -  Clean the "IMDb Movies by Year (1920-2026)" dataset.

Usage:
    python clean_data.py --raw raw/ --out movies_clean.csv

What it does (each step is logged to cleaning_report.txt):
  1. Reads all merged_movies_data_<year>.csv files (only the columns we need).
  2. Removes duplicate films (same imdb_id appearing in two year files).
  3. Fixes data types (numbers, dates, booleans).
  4. Replaces impossible values with missing (bad runtime, rating, metascore).
  5. Converts money columns to clean USD-only columns (other currencies -> missing).
  6. Turns JSON list columns (genres, cast, ...) into readable "A|B|C" text.
  7. Adds helper columns (decade, primary genre, has_rating, profit flags...).
  8. Saves the cleaned table.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# Columns we keep (heavy text/JSON columns such as akas, release_dates,
# similar_movie_*, poster_url, *_ids and cast_characters are dropped on purpose).
KEEP = [
    "imdb_id", "search_year", "listing_rank", "title", "title_type", "release_year",
    "is_adult", "production_status", "plot", "certificate", "runtime_minutes",
    "first_release_date", "release_date_country",
    "imdb_rating", "imdb_votes", "metascore", "top_rated_rank",
    "user_reviews_count", "critic_reviews_count",
    "budget_amount", "budget_currency",
    "gross_us_canada_amount", "gross_us_canada_currency",
    "gross_worldwide_amount", "gross_worldwide_currency",
    "opening_weekend_us_canada_amount", "opening_weekend_us_canada_currency",
    "award_wins", "award_nominations",
    "prestigious_award_name", "prestigious_award_wins", "prestigious_award_nominations",
    "genres", "countries_of_origin", "languages", "production_companies",
    "sex_nudity_severity", "violence_gore_severity", "profanity_severity",
    "alcohol_drugs_smoking_severity", "frightening_intense_scenes_severity",
    "directors", "writers", "cast", "producers", "composers", "cinematographers",
    "cast_total", "credits_incomplete",
]

JSON_LIST_COLS = [
    "genres", "countries_of_origin", "languages", "production_companies",
    "directors", "writers", "cast", "producers", "composers", "cinematographers",
]

SEVERITY_COLS = [
    "sex_nudity_severity", "violence_gore_severity", "profanity_severity",
    "alcohol_drugs_smoking_severity", "frightening_intense_scenes_severity",
]

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


def json_list_to_text(value, sep="|"):
    """'["Drama", "Comedy"]' -> 'Drama|Comedy'.  Empty / bad values -> NaN."""
    if not isinstance(value, str) or not value.strip():
        return np.nan
    try:
        items = json.loads(value)
    except (ValueError, TypeError):
        return np.nan
    items = [str(i).strip() for i in items if str(i).strip()]
    return sep.join(items) if items else np.nan


def load_raw(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "**", "merged_movies_data_*.csv"), recursive=True))
    if not files:
        raise SystemExit(f"No merged_movies_data_*.csv files found in {raw_dir}")
    frames = []
    for f in files:
        # keep_default_na=False + na_values=[""] so the severity value 'none' is NOT turned into NaN
        frames.append(pd.read_csv(f, usecols=KEEP, keep_default_na=False,
                                  na_values=[""], low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    log(f"[1] Loaded {len(files)} files -> {len(df):,} rows, {df.shape[1]} columns kept")
    return df


def clean(df):
    n0 = len(df)

    # ---- 2. duplicates ------------------------------------------------------
    # Prefer the copy whose search_year equals release_year.
    df["_match"] = (df["search_year"] == df["release_year"]).astype(int)
    df = df.sort_values(["imdb_id", "_match"], ascending=[True, False])
    dup = df.duplicated("imdb_id").sum()
    df = df.drop_duplicates("imdb_id", keep="first").drop(columns="_match")
    log(f"[2] Removed {dup:,} duplicate imdb_id rows")

    # ---- drop rows with no usable identity ---------------------------------
    bad = df["title"].isna() | df["imdb_id"].isna()
    log(f"[2b] Dropped {bad.sum():,} rows with missing title/id")
    df = df[~bad]

    # ---- 3. types -----------------------------------------------------------
    num_cols = [
        "search_year", "listing_rank", "release_year", "runtime_minutes", "imdb_rating",
        "imdb_votes", "metascore", "top_rated_rank", "user_reviews_count",
        "critic_reviews_count", "budget_amount", "gross_us_canada_amount",
        "gross_worldwide_amount", "opening_weekend_us_canada_amount", "award_wins",
        "award_nominations", "prestigious_award_wins", "prestigious_award_nominations",
        "cast_total",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["is_adult"] = df["is_adult"].astype(str).str.lower().map({"true": True, "false": False})
    df["credits_incomplete"] = df["credits_incomplete"].astype(str).str.lower().map({"true": True, "false": False})
    df["first_release_date"] = pd.to_datetime(df["first_release_date"], errors="coerce")
    for c in ["title", "plot", "certificate", "release_date_country", "prestigious_award_name"]:
        df[c] = df[c].astype("string").str.strip()
    log("[3] Converted numeric, boolean and date columns")

    # ---- 4. impossible values ----------------------------------------------
    m = (df["runtime_minutes"] <= 0) | (df["runtime_minutes"] > 600)
    df.loc[m, "runtime_minutes"] = np.nan
    log(f"[4] runtime outside (0, 600] min set to missing: {m.sum():,}")

    m = (df["imdb_rating"] < 1) | (df["imdb_rating"] > 10)
    df.loc[m, "imdb_rating"] = np.nan
    log(f"[4] imdb_rating outside 1-10 set to missing: {m.sum():,}")

    # a rating backed by 0 votes is not a real rating
    m = df["imdb_votes"].fillna(0) == 0
    df.loc[m, "imdb_rating"] = np.nan
    log(f"[4] ratings with 0 votes set to missing: {m.sum():,}")

    m = (df["metascore"] < 0) | (df["metascore"] > 100)
    df.loc[m, "metascore"] = np.nan
    for c in ["budget_amount", "gross_us_canada_amount", "gross_worldwide_amount",
              "opening_weekend_us_canada_amount"]:
        bad_money = df[c] <= 0
        df.loc[bad_money, c] = np.nan
    log("[4] Non-positive money values set to missing")

    # counts: missing means 0 for awards
    for c in ["award_wins", "award_nominations", "prestigious_award_wins",
              "prestigious_award_nominations"]:
        df[c] = df[c].fillna(0).astype(int)

    # ---- 5. money: keep only USD figures ------------------------------------
    pairs = {
        "budget_usd": ("budget_amount", "budget_currency"),
        "gross_us_usd": ("gross_us_canada_amount", "gross_us_canada_currency"),
        "gross_ww_usd": ("gross_worldwide_amount", "gross_worldwide_currency"),
        "opening_us_usd": ("opening_weekend_us_canada_amount", "opening_weekend_us_canada_currency"),
    }
    for new, (amt, cur) in pairs.items():
        total = df[amt].notna().sum()
        df[new] = np.where(df[cur] == "USD", df[amt], np.nan)
        kept = pd.notna(df[new]).sum()
        log(f"[5] {new}: kept {kept:,} of {total:,} figures (non-USD set aside)")
    df = df.drop(columns=[c for pair in pairs.values() for c in pair])

    # ---- 6. JSON lists -> text ---------------------------------------------
    for c in JSON_LIST_COLS:
        df[c] = df[c].map(json_list_to_text)
    log("[6] Converted JSON list columns to 'A|B|C' text")

    # ---- severities -> ordered categories -----------------------------------
    order = ["none", "mild", "moderate", "severe"]
    for c in SEVERITY_COLS:
        df[c] = df[c].astype("string").str.lower().str.strip()
        df.loc[~df[c].isin(order), c] = pd.NA

    # ---- 7. helper columns --------------------------------------------------
    df["decade"] = (df["release_year"].fillna(df["search_year"]) // 10 * 10).astype("Int64")
    df["primary_genre"] = df["genres"].str.split("|").str[0]
    df["genre_count"] = df["genres"].str.count(r"\|").add(1).where(df["genres"].notna())
    df["primary_country"] = df["countries_of_origin"].str.split("|").str[0]
    df["primary_language"] = df["languages"].str.split("|").str[0]
    df["main_director"] = df["directors"].str.split("|").str[0]
    df["has_rating"] = df["imdb_rating"].notna()
    df["has_budget_and_gross"] = df["budget_usd"].notna() & df["gross_ww_usd"].notna()
    df["roi"] = (df["gross_ww_usd"] / df["budget_usd"]).where(df["has_budget_and_gross"])
    df["is_partial_year"] = df["search_year"] == 2026

    # sort and finish
    df = df.sort_values(["search_year", "listing_rank"]).reset_index(drop=True)
    log(f"[7] Added helper columns. Final: {len(df):,} rows (from {n0:,}), {df.shape[1]} columns")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw", help="folder holding the yearly CSV files")
    ap.add_argument("--out", default="movies_clean.csv", help="cleaned CSV to write")
    args = ap.parse_args()

    df = clean(load_raw(args.raw))
    df.to_csv(args.out, index=False)
    log(f"[8] Saved {args.out}")

    log("\nMissing values in key columns (%):")
    key = ["imdb_rating", "metascore", "runtime_minutes", "budget_usd", "gross_ww_usd",
           "genres", "directors", "plot"]
    for c in key:
        log(f"    {c:16s} {df[c].isna().mean() * 100:5.1f}")

    with open("cleaning_report.txt", "w") as fh:
        fh.write("\n".join(log_lines))


if __name__ == "__main__":
    main()
