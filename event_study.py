#!/usr/bin/env python3
"""
Weekly Event-Study ITS with Negative Binomial GLM (publication-ready)

Fixes vs daily version:
- Aggregates outcome to weekly counts (W-MON), which stabilizes NB estimation
- Event-time measured in weeks, not days
- Parsimonious seasonality: year FE + month FE (from week start date)
- Avoids high-dimensional week-of-year FE that caused non-identification

Placebo:
- Uses Poisson QMLE + HAC by default (more stable for randomized event dates)
  (Main results remain NB.)
"""

from __future__ import annotations
import argparse
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ----------------------------
# Configure campaigns
# ----------------------------

CAMPAIGNS_DEFAULT: Dict[str, Tuple[str, str]] = {
    "Fashion_Revolution_2020": ("2020-04-13", "2020-04-26"),
    "Fashion_Revolution_2021": ("2021-04-19", "2021-04-25"),
    "Black_Friday_2020": ("2020-11-20", "2020-11-30"),
    "Black_Friday_2021": ("2021-11-20", "2021-11-30"),
}

BRANDS_DEFAULT = ["shein", "zara", "H&M", "forever 21", "uniqlo", "primark", "fashion nova"]


# ----------------------------
# Load + prep
# ----------------------------

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    elif "date_iso" in df.columns:
        df["date"] = pd.to_datetime(df["date_iso"])
    elif "created_utc" in df.columns:
        if np.issubdtype(df["created_utc"].dtype, np.number):
            df["date"] = pd.to_datetime(df["created_utc"], unit="s")
        else:
            df["date"] = pd.to_datetime(df["created_utc"])
    else:
        raise ValueError("No recognizable date column found (date/date_iso/created_utc).")

    if "text" not in df.columns:
        if {"title", "selftext"}.issubset(df.columns):
            df["text"] = df["title"].fillna("").astype(str) + " " + df["selftext"].fillna("").astype(str)
        elif "body" in df.columns:
            df["text"] = df["body"].fillna("").astype(str)
        else:
            df["text"] = ""

    df["date"] = df["date"].dt.floor("D")
    return df


def add_brand_mentions(df: pd.DataFrame, brands: List[str]) -> pd.DataFrame:
    txt = df["text"].astype(str).str.lower()
    for b in brands:
        col = f"mentions_{b.lower().replace(' ', '_').replace('&','and')}"
        df[col] = txt.str.contains(b.lower(), na=False).astype(int)
    return df


def to_week_start(d: pd.Series | pd.DatetimeIndex, week_freq: str = "W-MON") -> pd.Series:
    """
    Convert dates to a consistent weekly bucket start (Monday) as a Timestamp.
    """
    # Period('W-MON') starts on Tuesday by default; to_timestamp('start') gives start-of-period.
    return pd.to_datetime(pd.PeriodIndex(pd.to_datetime(d), freq=week_freq).to_timestamp(how="start"))


def build_weekly_counts(
    df: pd.DataFrame,
    start: str,
    end: str,
    brand: Optional[str] = None,
    week_freq: str = "W-MON",
    exposure_weekly: Optional[pd.Series] = None,
) -> pd.DataFrame:
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    dff = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()

    if brand is not None:
        col = f"mentions_{brand.lower().replace(' ', '_').replace('&','and')}"
        if col not in dff.columns:
            raise ValueError(f"Brand mention column missing: {col}")
        dff = dff[dff[col] == 1]

    dff["week"] = to_week_start(dff["date"], week_freq=week_freq)

    y = dff.groupby("week").size().rename("y").to_frame()

    full_idx = pd.date_range(
        to_week_start(pd.Series([start_dt]), week_freq=week_freq)[0],
        to_week_start(pd.Series([end_dt]), week_freq=week_freq)[0],
        freq=week_freq,
    )


    y = y.reindex(full_idx).fillna(0.0)
    y.index.name = "week"

    if exposure_weekly is not None:
        exp = exposure_weekly.reindex(full_idx).astype(float)
        y["exposure"] = exp.values

    return y


def campaigns_to_events(campaigns: Dict[str, Tuple[str, str]], event_anchor: str = "start", week_freq: str = "W-MON") -> pd.DataFrame:
    rows = []
    for name, (s, e) in campaigns.items():
        sdt, edt = pd.to_datetime(s), pd.to_datetime(e)
        if event_anchor == "start":
            event_date = sdt
        elif event_anchor == "end":
            event_date = edt
        elif event_anchor == "mid":
            event_date = sdt + (edt - sdt) / 2
            event_date = pd.to_datetime(event_date.date())
        else:
            raise ValueError("event_anchor must be start/mid/end")
        # align to week bucket
        event_week = to_week_start(pd.Series([event_date]), week_freq=week_freq)[0]
        rows.append({"event_name": name, "event_week": event_week})
    return pd.DataFrame(rows)


# ----------------------------
# Event-study panel (weekly)
# ----------------------------

def make_event_study_panel_weekly(
    weekly: pd.DataFrame,  # index=week, columns y (+ exposure)
    events: pd.DataFrame,  # event_week
    K_pre: int = 8,
    K_post: int = 8,
    ref_k: int = -1,
) -> pd.DataFrame:
    idx = weekly.index
    out = []

    for _, row in events.iterrows():
        eweek = pd.to_datetime(row["event_week"])
        k = ((idx - eweek).days // 7).astype(int)

        mask = (k >= -K_pre) & (k <= K_post)
        tmp = weekly.loc[mask].copy()
        tmp["event_name"] = row["event_name"]
        tmp["event_week"] = eweek
        tmp["k"] = k[mask]
        out.append(tmp)

    panel = pd.concat(out, axis=0).reset_index().rename(columns={"index": "week"})
    panel["week"] = pd.to_datetime(panel["week"])

    # event-time dummies (omit ref_k)
    for kk in range(-K_pre, K_post + 1):
        if kk == ref_k:
            continue
        panel[f"k_{kk}"] = (panel["k"] == kk).astype(int)

    # parsimonious seasonality: month + year from week start
    panel["month"] = panel["week"].dt.month.astype(int)
    panel["year"] = panel["week"].dt.year.astype(int)

    return panel


def build_design_matrix_weekly(
    panel: pd.DataFrame,
    K_pre: int,
    K_post: int,
    ref_k: int = -1,
    include_month_fe: bool = True,
    include_year_fe: bool = True,
) -> pd.DataFrame:
    cols = [f"k_{kk}" for kk in range(-K_pre, K_post + 1) if kk != ref_k]
    X = panel[cols].copy()

    if include_month_fe:
        X = pd.concat([X, pd.get_dummies(panel["month"], prefix="m", drop_first=True, dtype=float)], axis=1)
    if include_year_fe:
        X = pd.concat([X, pd.get_dummies(panel["year"], prefix="yr", drop_first=True, dtype=float)], axis=1)

    X = sm.add_constant(X, has_constant="add")
    X = X.apply(pd.to_numeric, errors="raise").astype(float)
    return X


# ----------------------------
# Model fit: NB (main), Poisson QMLE (placebo)
# ----------------------------

def fit_nb_hac(panel: pd.DataFrame, X: pd.DataFrame, y_col: str = "y", offset_col: Optional[str] = None, hac_lags: int = 2):
    y = panel[y_col].astype(float).values

    offset = None
    if offset_col is not None:
        exp = panel[offset_col].astype(float).values
        if np.any(exp <= 0):
            raise ValueError("Exposure must be positive for log-offset.")
        offset = np.log(exp)

    model = sm.GLM(
        y, X,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=offset
    )

    # HAC robust SE during fit (statsmodels GLM-safe)
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags}, maxiter=200)

    # report overdispersion diagnostic (not used to re-fit alpha, but useful to report)
    pearson_chi2 = float(np.sum(res.resid_pearson ** 2))
    df_resid = float(res.df_resid)
    alpha_hat = max((pearson_chi2 - df_resid) / df_resid, 0.0)
    print(f"Overdispersion diagnostic (Pearson-based) alpha_hat ≈ {alpha_hat:.3f}")

    return res


def fit_poisson_qmle_hac(panel: pd.DataFrame, X: pd.DataFrame, y_col: str = "y", offset_col: Optional[str] = None, hac_lags: int = 2):
    y = panel[y_col].astype(float).values

    offset = None
    if offset_col is not None:
        exp = panel[offset_col].astype(float).values
        if np.any(exp <= 0):
            raise ValueError("Exposure must be positive for log-offset.")
        offset = np.log(exp)

    model = sm.GLM(
        y, X,
        family=sm.families.Poisson(),
        offset=offset
    )
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags}, maxiter=200)
    return res


def extract_event_time_effects(res, K_pre: int, K_post: int, ref_k: int = -1) -> pd.DataFrame:
    rows = []
    for kk in range(-K_pre, K_post + 1):
        if kk == ref_k:
            continue
        name = f"k_{kk}"
        if name not in res.params.index:
            continue
        b = float(res.params[name])
        se = float(res.bse[name])
        lo = b - 1.96 * se
        hi = b + 1.96 * se

        # prevent overflow in exp for display; keep logs too
        irr = np.exp(np.clip(b, -20, 20))
        irr_lo = np.exp(np.clip(lo, -20, 20))
        irr_hi = np.exp(np.clip(hi, -20, 20))

        rows.append({
            "k": kk,
            "beta_log": b,
            "se": se,
            "ci_lo_log": lo,
            "ci_hi_log": hi,
            "IRR": float(irr),
            "IRR_ci_lo": float(irr_lo),
            "IRR_ci_hi": float(irr_hi),
            "p": float(res.pvalues[name]),
        })
    return pd.DataFrame(rows).sort_values("k")


# ----------------------------
# Placebo (weekly)
# ----------------------------

def placebo_event_weeks(
    weekly_index: pd.DatetimeIndex,
    n_events: int,
    K_pre: int,
    K_post: int,
    rng: np.random.Generator,
) -> List[pd.Timestamp]:
    min_week = weekly_index.min() + pd.Timedelta(weeks=K_pre)
    max_week = weekly_index.max() - pd.Timedelta(weeks=K_post)
    candidates = weekly_index[(weekly_index >= min_week) & (weekly_index <= max_week)]
    picks = rng.choice(candidates, size=n_events, replace=False)
    return [pd.Timestamp(p) for p in picks]


def run_placebo_distribution_weekly(
    weekly: pd.DataFrame,
    events: pd.DataFrame,
    K_pre: int,
    K_post: int,
    ref_k: int,
    reps: int = 500,
    target_k: int = 0,
    hac_lags: int = 2,
    seed: int = 123,
    placebo_model: str = "poisson",  # "poisson" (recommended) or "nb"
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    betas = []

    for _ in range(reps):
        placebo_dates = placebo_event_weeks(weekly.index, len(events), K_pre, K_post, rng)
        placebo_events = events.copy()
        placebo_events["event_week"] = placebo_dates

        panel_p = make_event_study_panel_weekly(weekly, placebo_events, K_pre, K_post, ref_k)
        Xp = build_design_matrix_weekly(panel_p, K_pre, K_post, ref_k)

        if placebo_model == "nb":
            res_p = fit_nb_hac(panel_p, Xp, hac_lags=hac_lags)
        else:
            res_p = fit_poisson_qmle_hac(panel_p, Xp, hac_lags=hac_lags)

        name = f"k_{target_k}"
        if name in res_p.params.index and np.isfinite(res_p.params[name]):
            betas.append(float(res_p.params[name]))

    return pd.DataFrame({"beta_placebo": betas})


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", type=str)
    ap.add_argument("--start", type=str, default="2019-01-01")
    ap.add_argument("--end", type=str, default="2023-12-31")
    ap.add_argument("--brand", type=str, default=None)
    ap.add_argument("--kpre", type=int, default=8)
    ap.add_argument("--kpost", type=int, default=8)
    ap.add_argument("--refk", type=int, default=-1)
    ap.add_argument("--event_anchor", type=str, default="start", choices=["start", "mid", "end"])
    ap.add_argument("--hac_lags", type=int, default=2)  # weekly: 2–4 is typical
    ap.add_argument("--placebo_reps", type=int, default=500)
    ap.add_argument("--placebo_model", type=str, default="poisson", choices=["poisson", "nb"])
    args = ap.parse_args()

    df = load_data(args.csv_path)
    df = add_brand_mentions(df, BRANDS_DEFAULT)

    weekly = build_weekly_counts(df, args.start, args.end, brand=args.brand, week_freq="W-MON")
    events = campaigns_to_events(CAMPAIGNS_DEFAULT, event_anchor=args.event_anchor, week_freq="W-MON")

    panel = make_event_study_panel_weekly(weekly, events, K_pre=args.kpre, K_post=args.kpost, ref_k=args.refk)
    X = build_design_matrix_weekly(panel, args.kpre, args.kpost, ref_k=args.refk)

    print("\n=== Weekly Poisson QMLE Event-Study (HAC SE) ===")
    res = fit_poisson_qmle_hac(panel, X, hac_lags=args.hac_lags)
    print(res.summary())

    eff = extract_event_time_effects(res, args.kpre, args.kpost, ref_k=args.refk)
    print("\n=== Event-time effects (IRR, clipped for display) ===")
    print(eff[["k", "IRR", "IRR_ci_lo", "IRR_ci_hi", "p"]].to_string(index=False))

    placebo = run_placebo_distribution_weekly(
        weekly=weekly,
        events=events,
        K_pre=args.kpre,
        K_post=args.kpost,
        ref_k=args.refk,
        reps=args.placebo_reps,
        target_k=0,
        hac_lags=args.hac_lags,
        seed=123,
        placebo_model=args.placebo_model
    )

    if len(placebo) > 20 and "k_0" in res.params.index:
        beta_real = float(res.params["k_0"])
        p_emp = float(np.mean(np.abs(placebo["beta_placebo"].values) >= np.abs(beta_real)))
        print(f"\nPlacebo benchmark (k=0): real beta={beta_real:.4f}, empirical p≈{p_emp:.4f}")

    eff.to_csv("weekly_event_study_effects.csv", index=False)
    placebo.to_csv("weekly_placebo_beta_k0.csv", index=False)
    print("\nSaved: weekly_event_study_effects.csv, weekly_placebo_beta_k0.csv")


if __name__ == "__main__":
    main()
