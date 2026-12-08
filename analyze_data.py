"""
analyze_data.py  -  Exploratory analysis of the cleaned IMDb movies data.

Usage:
    python analyze_data.py --data movies_clean.csv --out analysis_output

Produces:
    analysis_output/summary.txt        text findings
    analysis_output/*.csv              result tables
    analysis_output/*.png              charts
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

out_lines = []


def say(msg=""):
    print(msg)
    out_lines.append(str(msg))


def explode_pipe(df, col):
    """One row per item of a 'A|B|C' column."""
    t = df.copy()
    t[col] = t[col].str.split("|")
    return t.explode(col).dropna(subset=[col])


def savefig(name, outdir):
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, name))
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="movies_clean.csv")
    ap.add_argument("--out", default="analysis_output")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data, low_memory=False)
    full = df[~df["is_partial_year"]]          # drop partial 2026 for trend charts
    rated = df[df["imdb_rating"].notna() & (df["imdb_votes"] >= 1000)]   # reliable ratings

    # ------------------------------------------------------------------ 1
    say("=" * 60)
    say("1. DATASET OVERVIEW")
    say("=" * 60)
    say(f"Films: {len(df):,}   Years: {int(df.search_year.min())}-{int(df.search_year.max())}")
    say(f"Films with a rating: {df.imdb_rating.notna().sum():,}  "
        f"(with >=1000 votes: {len(rated):,})")
    say(f"Films with budget & worldwide gross (USD): {df.has_budget_and_gross.sum():,}")
    say(f"Mean rating {df.imdb_rating.mean():.2f}, median {df.imdb_rating.median():.1f}, "
        f"std {df.imdb_rating.std():.2f}")
    say(f"Median runtime: {df.runtime_minutes.median():.0f} min")

    # ------------------------------------------------------------------ 2
    say("\n" + "=" * 60)
    say("2. RATINGS AND RUNTIME BY DECADE")
    say("=" * 60)
    dec = (full.groupby("decade")
           .agg(films=("imdb_id", "count"),
                mean_rating=("imdb_rating", "mean"),
                median_runtime=("runtime_minutes", "median"),
                mean_votes=("imdb_votes", "mean"))
           .round(2))
    say(dec.to_string())
    dec.to_csv(os.path.join(args.out, "by_decade.csv"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(dec.index, dec.mean_rating, marker="o", color="#2a6f97")
    ax[0].set_title("Average IMDb rating by decade"); ax[0].set_xlabel("Decade"); ax[0].set_ylabel("Rating")
    ax[1].plot(dec.index, dec.median_runtime, marker="o", color="#c1440e")
    ax[1].set_title("Median runtime by decade"); ax[1].set_xlabel("Decade"); ax[1].set_ylabel("Minutes")
    savefig("01_rating_runtime_by_decade.png", args.out)

    # ------------------------------------------------------------------ 3
    say("\n" + "=" * 60)
    say("3. GENRES (films with >=1000 votes for rating)")
    say("=" * 60)
    g_all = explode_pipe(df, "genres")
    g_rated = explode_pipe(rated, "genres")
    g_money = explode_pipe(df[df.has_budget_and_gross & (df.budget_usd >= 1e6)], "genres")
    genre = pd.DataFrame({
        "films": g_all.groupby("genres").size(),
        "mean_rating": g_rated.groupby("genres")["imdb_rating"].mean(),
        "median_roi": g_money.groupby("genres")["roi"].median(),
        "median_gross_ww_musd": g_all.groupby("genres")["gross_ww_usd"].median() / 1e6,
    }).dropna(subset=["films"]).sort_values("films", ascending=False).round(2)
    genre = genre[genre.films >= 200]
    say(genre.to_string())
    genre.to_csv(os.path.join(args.out, "by_genre.csv"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    top = genre.sort_values("mean_rating").dropna(subset=["mean_rating"])
    ax[0].barh(top.index, top.mean_rating, color="#2a6f97")
    ax[0].set_title("Mean rating by genre"); ax[0].set_xlim(top.mean_rating.min() - 0.3, top.mean_rating.max() + 0.2)
    top2 = genre.sort_values("median_roi").dropna(subset=["median_roi"])
    ax[1].barh(top2.index, top2.median_roi, color="#c1440e")
    ax[1].set_title("Median gross / budget by genre (budget >= $1M)")
    savefig("02_genres.png", args.out)

    # ------------------------------------------------------------------ 4
    say("\n" + "=" * 60)
    say("4. BUDGET vs GROSS")
    say("=" * 60)
    bg = df[df.has_budget_and_gross & (df.budget_usd >= 1e5)].copy()
    bg["log_budget"] = np.log10(bg.budget_usd)
    bg["log_gross"] = np.log10(bg.gross_ww_usd)
    r = bg["log_budget"].corr(bg["log_gross"])
    slope, intercept = np.polyfit(bg.log_budget, bg.log_gross, 1)
    say(f"Films used: {len(bg):,}")
    say(f"Correlation of log10(budget) and log10(worldwide gross): {r:.2f}")
    say(f"Fit: log10(gross) = {slope:.2f} * log10(budget) + {intercept:.2f}")
    say(f"Share of films whose worldwide gross exceeded budget: {(bg.roi > 1).mean() * 100:.0f}%")
    say(f"Median gross/budget ratio: {bg.roi.median():.2f}")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(bg.log_budget, bg.log_gross, s=6, alpha=0.3, color="#2a6f97")
    xs = np.linspace(bg.log_budget.min(), bg.log_budget.max(), 50)
    ax.plot(xs, slope * xs + intercept, color="#c1440e")
    ax.plot(xs, xs, ls="--", color="grey", label="gross = budget")
    ax.set_xlabel("log10 budget (USD)"); ax.set_ylabel("log10 worldwide gross (USD)")
    ax.set_title("Budget vs worldwide gross"); ax.legend()
    savefig("03_budget_vs_gross.png", args.out)

    best = (bg[bg.budget_usd >= 1e6].sort_values("roi", ascending=False)
            [["title", "release_year", "budget_usd", "gross_ww_usd", "roi"]].head(10))
    say("\nTop 10 gross/budget ratios (budget >= $1M):")
    say(best.round(1).to_string(index=False))
    best.to_csv(os.path.join(args.out, "top_roi.csv"), index=False)

    yearly = (bg.groupby("search_year").roi.median()
              .loc[lambda s: s.index < 2026])
    say(f"\nMedian gross/budget ratio in 2000s-2020s decades: "
        f"{bg[bg.decade >= 2000].roi.median():.2f}; 1980s-90s: "
        f"{bg[(bg.decade >= 1980) & (bg.decade < 2000)].roi.median():.2f}")

    # ------------------------------------------------------------------ 5
    say("\n" + "=" * 60)
    say("5. WHAT GOES WITH A HIGH RATING?  (correlations, films with >=1000 votes)")
    say("=" * 60)
    t = rated.copy()
    t["log_votes"] = np.log10(t.imdb_votes)
    t["log_gross"] = np.log10(t.gross_ww_usd)
    t["log_budget"] = np.log10(t.budget_usd)
    cols = ["imdb_rating", "metascore", "log_votes", "runtime_minutes", "award_wins",
            "award_nominations", "log_gross", "log_budget", "genre_count"]
    corr = t[cols].corr()["imdb_rating"].drop("imdb_rating").sort_values(ascending=False).round(2)
    say(corr.to_string())
    corr.to_csv(os.path.join(args.out, "rating_correlations.csv"))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(rated.imdb_rating, bins=40, color="#2a6f97", edgecolor="white")
    ax.axvline(rated.imdb_rating.mean(), color="#c1440e", ls="--", label=f"mean {rated.imdb_rating.mean():.2f}")
    ax.set_title("Distribution of IMDb ratings (>=1000 votes)"); ax.set_xlabel("Rating"); ax.legend()
    savefig("04_rating_distribution.png", args.out)

    # ------------------------------------------------------------------ 6
    say("\n" + "=" * 60)
    say("6. DIRECTORS (>=5 films, each with >=1000 votes)")
    say("=" * 60)
    dd = (rated.dropna(subset=["main_director"]).groupby("main_director")
          .agg(films=("imdb_id", "count"), mean_rating=("imdb_rating", "mean"),
               total_gross_musd=("gross_ww_usd", lambda s: s.sum() / 1e6))
          .query("films >= 5").sort_values("mean_rating", ascending=False).round(2))
    say("Top 10 by mean rating:")
    say(dd.head(10).to_string())
    dd.to_csv(os.path.join(args.out, "directors.csv"))

    # ------------------------------------------------------------------ 7
    say("\n" + "=" * 60)
    say("7. PARENTAL GUIDE: VIOLENCE & SEX/NUDITY vs RATING AND GROSS")
    say("=" * 60)
    order = ["none", "mild", "moderate", "severe"]
    for col in ["violence_gore_severity", "sex_nudity_severity", "profanity_severity"]:
        s = (rated.dropna(subset=[col]).groupby(col)
             .agg(films=("imdb_id", "count"), mean_rating=("imdb_rating", "mean"),
                  median_gross_musd=("gross_ww_usd", lambda x: x.median() / 1e6))
             .reindex(order).round(2))
        say(f"\n{col}:")
        say(s.to_string())

    # ------------------------------------------------------------------ 8
    say("\n" + "=" * 60)
    say("8. COUNTRIES AND LANGUAGES")
    say("=" * 60)
    ctry = (df.dropna(subset=["primary_country"]).groupby("primary_country")
            .agg(films=("imdb_id", "count"), mean_rating=("imdb_rating", "mean"))
            .sort_values("films", ascending=False).head(10).round(2))
    say(ctry.to_string())
    ctry.to_csv(os.path.join(args.out, "countries.csv"))

    # ------------------------------------------------------------------ 9
    say("\n" + "=" * 60)
    say("9. RELEASE MONTH vs WORLDWIDE GROSS (films with gross, 1990+)")
    say("=" * 60)
    mm = df[(df.search_year >= 1990) & df.gross_ww_usd.notna() & df.first_release_date.notna()].copy()
    mm["month"] = pd.to_datetime(mm.first_release_date).dt.month
    mon = (mm.groupby("month").agg(films=("imdb_id", "count"),
                                   median_gross_musd=("gross_ww_usd", lambda x: x.median() / 1e6),
                                   mean_gross_musd=("gross_ww_usd", lambda x: x.mean() / 1e6)).round(1))
    say(mon.to_string())
    mon.to_csv(os.path.join(args.out, "by_release_month.csv"))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(mon.index, mon.mean_gross_musd, color="#2a6f97")
    ax.set_xticks(range(1, 13)); ax.set_xlabel("Month of first release"); ax.set_ylabel("Mean worldwide gross ($M)")
    ax.set_title("Average worldwide gross by release month (1990+)")
    savefig("05_release_month.png", args.out)

    # ------------------------------------------------------------------ 10
    say("\n" + "=" * 60)
    say("10. AWARDS")
    say("=" * 60)
    aw = rated.assign(has_award=rated.award_wins > 0)
    say(aw.groupby("has_award").agg(films=("imdb_id", "count"),
                                    mean_rating=("imdb_rating", "mean")).round(2).to_string())
    top_aw = (df.sort_values("award_wins", ascending=False)
              [["title", "release_year", "award_wins", "award_nominations", "imdb_rating"]].head(10))
    say("\nMost award wins:")
    say(top_aw.to_string(index=False))

    # ------------------------------------------------------------------ 11
    say("\n" + "=" * 60)
    say("11. TOP-RATED FILMS (>=25,000 votes)")
    say("=" * 60)
    top = (df[df.imdb_votes >= 25000].sort_values("imdb_rating", ascending=False)
           [["title", "release_year", "imdb_rating", "imdb_votes", "primary_genre"]].head(15))
    say(top.to_string(index=False))
    top.to_csv(os.path.join(args.out, "top_rated.csv"), index=False)

    # ------------------------------------------------------------------ 12
    say("\n" + "=" * 60)
    say("12. SIMPLE MODEL: PREDICT IMDb RATING (linear regression, numpy only)")
    say("=" * 60)
    feats = ["log_votes", "runtime_minutes", "genre_count", "award_wins"]
    m = t.dropna(subset=feats + ["imdb_rating"])
    X = np.column_stack([np.ones(len(m))] + [m[f].values for f in feats])
    y = m["imdb_rating"].values
    # time-based split: train <2010, test >=2010
    tr = (m.search_year < 2010).values
    beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
    pred = X[~tr] @ beta
    ss_res = ((y[~tr] - pred) ** 2).sum()
    ss_tot = ((y[~tr] - y[~tr].mean()) ** 2).sum()
    say(f"Train films (<2010): {tr.sum():,}   Test films (>=2010): {(~tr).sum():,}")
    for name, b in zip(["intercept"] + feats, beta):
        say(f"  coef {name:16s} {b:8.3f}")
    say(f"Test R^2: {1 - ss_res / ss_tot:.3f}   Test RMSE: {np.sqrt(ss_res / (~tr).sum()):.3f}")

    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(out_lines))
    say(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
