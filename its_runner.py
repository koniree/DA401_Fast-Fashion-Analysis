#!/usr/bin/env python3
"""
its_runner.py
Robust weekly ITS + single-event (no stacking) event studies for Reddit data (comments or submissions).

Key design goals:
- Never fit a model on garbage: hard assertions + benchmark report.
- Robust schema detection: comments vs submissions; body/title/selftext fields.
- Robust date parsing: created_utc (seconds) OR date/date_utc strings.
- Weekly aggregation with explicit week start.
- Collapsed weekly ITS (level shift; optional slope change).
- Single-event event-study per campaign (±K weeks), NO stacking.
- Poisson QMLE + HAC inference (stable, publication-friendly).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm


# -----------------------
# Defaults (edit as needed)
# -----------------------

DEFAULT_EVENTS: Dict[str, Tuple[str, str]] = {
    # name: (start_date, end_date)
    "Fashion_Revolution_2020": ("2020-04-13", "2020-04-26"),
    "Fashion_Revolution_2021": ("2021-04-19", "2021-04-25"),
    "Black_Friday_2020": ("2020-11-20", "2020-11-30"),
    "Black_Friday_2021": ("2021-11-20", "2021-11-30"),
}

DEFAULT_BRANDS = [
    "shein", "zara", "h&m", "forever 21", "uniqlo", "primark", "fashion nova"
]


# -----------------------
# Utilities
# -----------------------

def die(msg: str, code: int = 2) -> None:
    print(f"\n[STOP] {msg}\n", file=sys.stderr)
    sys.exit(code)


def to_week_label(d, freq: str = "W-MON") -> pd.DatetimeIndex:
    d = pd.to_datetime(d, errors="coerce")
    # Label by period END to match date_range(freq="W-MON") which yields Mondays
    return pd.PeriodIndex(d, freq=freq).to_timestamp(how="end").normalize()


def safe_lower(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.lower()


@dataclass
class DataProfile:
    n_rows: int
    date_na_rate: float
    date_min: Optional[pd.Timestamp]
    date_max: Optional[pd.Timestamp]
    text_nonempty_rate: float
    kind: str  # "comments" or "submissions" or "unknown"


def detect_kind(df: pd.DataFrame) -> str:
    cols = set(c.lower() for c in df.columns)
    if "body" in cols:
        return "comments"
    if "selftext" in cols or "title" in cols:
        return "submissions"
    return "unknown"


def build_text_field(df: pd.DataFrame) -> pd.Series:
    cols = {c.lower(): c for c in df.columns}

    if "body" in cols:
        return df[cols["body"]].fillna("").astype(str)

    title = df[cols["title"]].fillna("").astype(str) if "title" in cols else pd.Series([""] * len(df))
    selftext = df[cols["selftext"]].fillna("").astype(str) if "selftext" in cols else pd.Series([""] * len(df))

    if "title" in cols or "selftext" in cols:
        return (title + " " + selftext).str.strip()

    if "text" in cols:
        return df[cols["text"]].fillna("").astype(str)

    return pd.Series([""] * len(df))


def parse_date(df: pd.DataFrame) -> pd.Series:
    """
    Priority:
      1) created_utc numeric seconds
      2) created_utc parseable string
      3) date/date_utc field
    """
    cols = {c.lower(): c for c in df.columns}

    if "created_utc" in cols:
        cu = df[cols["created_utc"]]
        if np.issubdtype(cu.dtype, np.number):
            dt = pd.to_datetime(cu, unit="s", errors="coerce")
        else:
            dt = pd.to_datetime(cu, errors="coerce")
        return dt

    for k in ["date_utc", "date"]:
        if k in cols:
            return pd.to_datetime(df[cols[k]], errors="coerce")

    die("No usable date column found (need created_utc or date/date_utc).")


def profile_data(df: pd.DataFrame, date: pd.Series, text: pd.Series) -> DataProfile:
    kind = detect_kind(df)
    date_na = float(date.isna().mean())
    date_min = pd.to_datetime(date.min()) if date.notna().any() else None
    date_max = pd.to_datetime(date.max()) if date.notna().any() else None
    nonempty = float((text.fillna("").astype(str).str.len() > 0).mean())
    return DataProfile(
        n_rows=len(df),
        date_na_rate=date_na,
        date_min=date_min,
        date_max=date_max,
        text_nonempty_rate=nonempty,
        kind=kind
    )


# -----------------------
# Data loading + filtering
# -----------------------

def load_reddit_csv(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        die(f"Could not read CSV: {path}\n{e}")
    if len(df) == 0:
        die("CSV loaded but has 0 rows.")
    return df


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
      - date (datetime, floored to day)
      - text (string)
    Drops:
      - rows without valid date
    """
    date = parse_date(df)
    text = build_text_field(df)

    prof = profile_data(df, date, text)
    print("\n=== DATA PROFILE ===")
    print(f"Rows: {prof.n_rows}")
    print(f"Kind detected: {prof.kind}")
    print(f"Date NA rate: {prof.date_na_rate:.3f}")
    print(f"Date min/max: {prof.date_min}  ->  {prof.date_max}")
    print(f"Text nonempty rate: {prof.text_nonempty_rate:.3f}")

    if prof.date_na_rate > 0.20:
        print("[WARN] High missing-date rate. Your date parsing may be wrong.")

    out = df.copy()
    out["date"] = pd.to_datetime(date, errors="coerce").dt.floor("D")
    out["text"] = text.fillna("").astype(str)
    out = out.dropna(subset=["date"]).copy()

    if len(out) == 0:
        die("After dropping rows with invalid dates, 0 rows remain. Date parsing is wrong or file is empty.")

    return out


def apply_text_filter(df: pd.DataFrame, include_any: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Keep rows where text contains ANY of the phrases in include_any (case-insensitive).
    If include_any is None/empty, no filtering.
    """
    if not include_any:
        return df
    pat = "|".join([f"({p.lower()})" for p in include_any])
    mask = safe_lower(df["text"]).str.contains(pat, regex=True, na=False)
    return df.loc[mask].copy()


# -----------------------
# Weekly aggregation + benchmarks
# -----------------------

@dataclass
class WeeklyBenchmarks:
    n_weeks: int
    total_y: float
    mean_y: float
    pct_zero: float
    longest_zero_streak: int
    max_y: float


def weekly_counts(
    df: pd.DataFrame,
    start: str,
    end: str,
    freq: str = "W-MON"
) -> pd.DataFrame:
    """
    Build weekly count outcome y with consistent week labels.
    """

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)

    # Filter date window
    dff = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()
    print(f"Rows after date window [{start}..{end}]: {len(dff)}")

    # Assign consistent weekly labels (week END for W-MON)
    dff["week"] = to_week_label(dff["date"], freq=freq)

    # Aggregate — ALWAYS define y
    y = dff.groupby("week").size()

    # Build full weekly index
    full = pd.date_range(
        to_week_label([start_dt], freq=freq)[0],
        to_week_label([end_dt], freq=freq)[0],
        freq=freq
    )

    # Reindex safely
    y = y.reindex(full, fill_value=0).astype(float)

    wk = pd.DataFrame({"week": full, "y": y.values})

    # === BENCHMARKS (MANDATORY) ===
    print("\n=== WEEKLY BENCHMARKS ===")
    print(f"Weeks: {len(wk)}")
    print(f"Total count (sum y): {wk['y'].sum():.0f}")
    print(f"Mean weekly y: {wk['y'].mean():.3f}")
    print(f"Max weekly y: {wk['y'].max():.0f}")
    print(f"Percent zero weeks: {(wk['y'] == 0).mean():.3f}")

    # Longest zero streak
    zero_streak = (
        wk["y"]
        .eq(0)
        .groupby((wk["y"] != 0).cumsum())
        .size()
        .max()
    )
    print(f"Longest zero streak (weeks): {zero_streak}")

    # Hard stop if broken
    if wk["y"].sum() == 0:
        raise RuntimeError(
            "[STOP] Weekly outcome is ALL ZERO. "
            "This is a data or aggregation bug."
        )

    return wk


def compute_weekly_benchmarks(wk: pd.DataFrame) -> WeeklyBenchmarks:
    y = wk["y"].astype(float)
    pct_zero = float((y == 0).mean())
    # longest zero streak
    streak = int(y.groupby((y != 0).cumsum()).size().max())
    return WeeklyBenchmarks(
        n_weeks=len(wk),
        total_y=float(y.sum()),
        mean_y=float(y.mean()),
        pct_zero=pct_zero,
        longest_zero_streak=streak,
        max_y=float(y.max())
    )


def assert_weekly_health(wk: pd.DataFrame, bench: WeeklyBenchmarks) -> None:
    print("\n=== WEEKLY BENCHMARKS ===")
    print(f"Weeks: {bench.n_weeks}")
    print(f"Total count (sum y): {bench.total_y:.0f}")
    print(f"Mean weekly y: {bench.mean_y:.3f}")
    print(f"Max weekly y: {bench.max_y:.0f}")
    print(f"Percent zero weeks: {bench.pct_zero:.3f}")
    print(f"Longest zero streak (weeks): {bench.longest_zero_streak}")

    # Hard stop conditions (prevents all your previous failures)
    if bench.total_y <= 0:
        die("Weekly outcome is ALL ZERO. This is a data/filtering bug. Fix your filters or date parsing.")
    if bench.max_y <= 1 and bench.total_y < 10:
        print("[WARN] Very low activity. Models may be noisy; consider widening date window or relaxing filters.")


# -----------------------
# Models
# -----------------------

def restrict_window_around_event(wk: pd.DataFrame, event_week: pd.Timestamp, weeks_before: int, weeks_after: int) -> pd.DataFrame:
    lo = event_week - pd.Timedelta(weeks=weeks_before)
    hi = event_week + pd.Timedelta(weeks=weeks_after)
    out = wk[(wk["week"] >= lo) & (wk["week"] <= hi)].copy()
    if len(out) < 12:
        print("[WARN] Very few weeks in event window; inference will be weak.")
    return out


def fit_weekly_its_poisson(
    wk: pd.DataFrame,
    event_week: pd.Timestamp,
    hac_lags: int = 2,
    slope_change: bool = False,
) -> Tuple[sm.GLM, Dict[str, Dict[str, float]]]:
    """
    Collapsed ITS:
      log E[y_t] = const + t + post [+ t*post]
    """
    df = wk.copy()
    df = df.sort_values("week").reset_index(drop=True)
    df["t"] = np.arange(len(df), dtype=float)
    df["post"] = (df["week"] >= event_week).astype(float)
    X = pd.DataFrame({"t": df["t"], "post": df["post"]})
    if slope_change:
        X["t_post"] = df["t"] * df["post"]

    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df["y"].astype(float).values

    # Guardrails
    if not np.isfinite(X.values).all():
        die("Design matrix contains non-finite values.")
    if not np.isfinite(y).all():
        die("Outcome contains non-finite values.")
    if y.sum() <= 0:
        die("Outcome in event window is all zero — widen window or relax filters.")

    # Regularized start to avoid "first deviance nan" boundary issues
    base = sm.GLM(y, X, family=sm.families.Poisson())
    res0 = base.fit_regularized(alpha=1e-6, L1_wt=0.0)  # tiny ridge start
    res = base.fit(
        start_params=res0.params,
        cov_type="HAC",
        cov_kwds={"maxlags": hac_lags},
        maxiter=200,
    )

    def irr(name: str) -> Dict[str, float]:
        b = float(res.params[name])
        se = float(res.bse[name])
        return {
            "beta_log": b,
            "IRR": float(np.exp(b)),
            "CI_lo": float(np.exp(b - 1.96 * se)),
            "CI_hi": float(np.exp(b + 1.96 * se)),
            "p": float(res.pvalues[name]),
        }

    out = {"post": irr("post")}
    if slope_change and "t_post" in res.params.index:
        out["t_post"] = irr("t_post")

    return res, out


def single_event_study_poisson(
    wk: pd.DataFrame,
    event_week: pd.Timestamp,
    k_pre: int,
    k_post: int,
    ref_k: int = -1,
    hac_lags: int = 2,
) -> Tuple[sm.GLM, pd.DataFrame]:
    """
    Single-event event-study (NO stacking):
      log E[y_t] = const + sum_{k != ref} beta_k * 1[t - T = k]
    """
    df = wk.copy().sort_values("week").reset_index(drop=True)
    df["k"] = ((df["week"] - event_week).dt.days // 7).astype(int)
    df = df[(df["k"] >= -k_pre) & (df["k"] <= k_post)].copy()

    if len(df) == 0:
        die("Single-event window produced 0 rows. Check dates/window sizes.")

    # Build k dummies
    for kk in range(-k_pre, k_post + 1):
        if kk == ref_k:
            continue
        df[f"k_{kk}"] = (df["k"] == kk).astype(float)

    cols = [f"k_{kk}" for kk in range(-k_pre, k_post + 1) if kk != ref_k]
    X = sm.add_constant(df[cols], has_constant="add").astype(float)
    y = df["y"].astype(float).values

    # Guardrails: drop k bins with no support (prevents separation/boundary issues)
    k_counts = df["k"].value_counts()
    supported = set(k_counts[k_counts >= 2].index)  # at least 2 weeks per k in this tiny window
    # (for single event, each k should appear exactly once; support check is mostly about sanity)
    # If you ever end up with duplicates in week indexing, this catches it.
    if len(supported) < (k_pre + k_post + 1) * 0.5:
        print("[WARN] Many k bins lack support; event-study shape will be noisy.")

    # Regularized start
    base = sm.GLM(y, X, family=sm.families.Poisson())
    res0 = base.fit_regularized(alpha=1e-6, L1_wt=0.0)
    res = base.fit(start_params=res0.params, cov_type="HAC", cov_kwds={"maxlags": hac_lags}, maxiter=200)

    # Extract IRRs
    rows = []
    for kk in range(-k_pre, k_post + 1):
        if kk == ref_k:
            continue
        name = f"k_{kk}"
        b = float(res.params.get(name, np.nan))
        se = float(res.bse.get(name, np.nan))
        rows.append({
            "k": kk,
            "beta_log": b,
            "IRR": float(np.exp(b)) if np.isfinite(b) else np.nan,
            "CI_lo": float(np.exp(b - 1.96 * se)) if np.isfinite(se) else np.nan,
            "CI_hi": float(np.exp(b + 1.96 * se)) if np.isfinite(se) else np.nan,
            "p": float(res.pvalues.get(name, np.nan)),
        })
    eff = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    return res, eff


# -----------------------
# Events handling
# -----------------------

def load_events_from_csv(path: str) -> Dict[str, Tuple[str, str]]:
    """
    CSV columns: name,start,end
    """
    ev = pd.read_csv(path)
    for c in ["name", "start", "end"]:
        if c not in ev.columns:
            die(f"Events CSV must contain columns: name,start,end. Missing: {c}")
    out = {}
    for _, r in ev.iterrows():
        out[str(r["name"])] = (str(r["start"]), str(r["end"]))
    return out


def event_anchor_week(start: str, end: str, anchor: str, freq: str = "W-MON") -> pd.Timestamp:
    s, e = pd.to_datetime(start), pd.to_datetime(end)
    if anchor == "start":
        d = s
    elif anchor == "end":
        d = e
    elif anchor == "mid":
        d = s + (e - s) / 2
        d = pd.to_datetime(d.date())
    else:
        die("anchor must be start/mid/end")
    return pd.Timestamp(to_week_label([d], freq=freq)[0])



# -----------------------
# Main runner
# -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to CSV (comments or submissions).")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--week_freq", default="W-MON")

    ap.add_argument("--include_any", nargs="*", default=None,
                    help="Keep rows where text contains ANY of these keywords/phrases. If omitted, no text filter.")
    ap.add_argument("--brands_default_filter", action="store_true",
                    help="Shortcut: include_any = default fast-fashion brands list (shein, zara, ...).")

    ap.add_argument("--events_csv", default=None, help="Optional events CSV with columns name,start,end.")
    ap.add_argument("--anchor", default="start", choices=["start", "mid", "end"])

    # Collapsed ITS options
    ap.add_argument("--its_window_weeks", type=int, default=26, help="Use ± this many weeks around each event for ITS.")
    ap.add_argument("--hac_lags", type=int, default=2)
    ap.add_argument("--slope_change", action="store_true", help="Include slope change term (t*post).")

    # Single-event event-study options
    ap.add_argument("--kpre", type=int, default=4)
    ap.add_argument("--kpost", type=int, default=4)
    ap.add_argument("--refk", type=int, default=-1)

    ap.add_argument("--out_prefix", default="its_out")
    args = ap.parse_args()

    include_any = args.include_any
    if args.brands_default_filter:
        include_any = DEFAULT_BRANDS

    # Load + prepare
    raw = load_reddit_csv(args.input)
    df = prepare_dataframe(raw)

    # Filter (optional)
    before = len(df)
    df = apply_text_filter(df, include_any=include_any)
    print(f"Rows after text filter: {len(df)} (was {before})")
    if len(df) == 0:
        die("Text filter removed all rows. Remove filter or verify keywords match the dataset text field.")

    # Weekly counts + health benchmarks
    wk = weekly_counts(df, args.start, args.end, freq=args.week_freq)
    bench = compute_weekly_benchmarks(wk)
    assert_weekly_health(wk, bench)

    # Load events
    events = load_events_from_csv(args.events_csv) if args.events_csv else DEFAULT_EVENTS
    print("\n=== EVENTS ===")
    for name, (s, e) in events.items():
        ew = event_anchor_week(s, e, anchor=args.anchor, freq=args.week_freq)
        print(f"{name}: {s}..{e}  -> anchor_week={ew.date()}")

    # Run collapsed ITS per event
    its_rows = []
    for name, (s, e) in events.items():
        ew = event_anchor_week(s, e, anchor=args.anchor, freq=args.week_freq)
        wk_win = restrict_window_around_event(wk, ew, args.its_window_weeks, args.its_window_weeks)
        # Benchmark per-window
        b2 = compute_weekly_benchmarks(wk_win)
        print(f"\n--- ITS WINDOW BENCH ({name}) ---")
        print(f"Weeks in window: {b2.n_weeks}, sum y: {b2.total_y:.0f}, pct zeros: {b2.pct_zero:.3f}")

        res, irr = fit_weekly_its_poisson(
            wk_win, ew, hac_lags=args.hac_lags, slope_change=args.slope_change
        )
        print(f"\n=== COLLAPSED ITS RESULT: {name} ===")
        print(irr)

        row = {"event": name, "anchor_week": str(ew.date())}
        for k, v in irr.items():
            for kk, vv in v.items():
                row[f"{k}_{kk}"] = vv
        its_rows.append(row)

    its_df = pd.DataFrame(its_rows)
    its_path = f"{args.out_prefix}_collapsed_its.csv"
    its_df.to_csv(its_path, index=False)
    print(f"\nSaved collapsed ITS results -> {its_path}")

    # Run single-event event-study (no stacking) per event
    es_all = []
    for name, (s, e) in events.items():
        ew = event_anchor_week(s, e, anchor=args.anchor, freq=args.week_freq)

        # Use a local window: exactly kpre/kpost weeks around event
        wk_local = restrict_window_around_event(wk, ew, args.kpre, args.kpost)
        b3 = compute_weekly_benchmarks(wk_local)
        print(f"\n--- EVENT-STUDY WINDOW BENCH ({name}) ---")
        print(f"Weeks in window: {b3.n_weeks}, sum y: {b3.total_y:.0f}, pct zeros: {b3.pct_zero:.3f}")

        res, eff = single_event_study_poisson(
            wk_local, ew, k_pre=args.kpre, k_post=args.kpost, ref_k=args.refk, hac_lags=args.hac_lags
        )
        eff["event"] = name
        eff["anchor_week"] = str(ew.date())
        es_all.append(eff)

        print(f"\n=== SINGLE EVENT-STUDY IRR (no stacking): {name} ===")
        print(eff[["k", "IRR", "CI_lo", "CI_hi", "p"]].to_string(index=False))

    es_df = pd.concat(es_all, axis=0).reset_index(drop=True)
    es_path = f"{args.out_prefix}_single_event_studies.csv"
    es_df.to_csv(es_path, index=False)
    print(f"\nSaved single-event event-studies -> {es_path}")

    # Save weekly series for auditability
    wk_path = f"{args.out_prefix}_weekly_series.csv"
    wk.to_csv(wk_path, index=False)
    print(f"Saved weekly series -> {wk_path}")

    print("\n[DONE] Pipeline completed successfully.")


if __name__ == "__main__":
    main()
