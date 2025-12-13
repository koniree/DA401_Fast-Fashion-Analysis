import numpy as np
import pandas as pd
import statsmodels.api as sm

def load_comments(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    elif "created_utc" in df.columns:
        if np.issubdtype(df["created_utc"].dtype, np.number):
            df["date"] = pd.to_datetime(df["created_utc"], unit="s")
        else:
            df["date"] = pd.to_datetime(df["created_utc"])
    else:
        raise ValueError("Need a date or created_utc column.")
    df["date"] = df["date"].dt.floor("D")
    return df

def to_week_start(d, freq="W-MON"):
    d = pd.to_datetime(d)
    return pd.PeriodIndex(d, freq=freq).to_timestamp(how="start")

def weekly_counts(df: pd.DataFrame, start: str, end: str, freq="W-MON") -> pd.DataFrame:
    start_dt, end_dt = pd.to_datetime(start), pd.to_datetime(end)
    dff = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()
    dff["week"] = to_week_start(dff["date"], freq=freq)
    y = dff.groupby("week").size().rename("y").to_frame()

    full = pd.date_range(
        to_week_start([start_dt], freq=freq)[0],
        to_week_start([end_dt], freq=freq)[0],
        freq=freq
    )
    y = y.reindex(full).fillna(0.0)
    y.index.name = "week"
    y = y.reset_index()
    return y

def fit_weekly_its_poisson(
    weekly_df: pd.DataFrame,
    event_week: str,
    hac_lags: int = 2,
    include_slope_change: bool = True,
    include_month_fe: bool = False
):
    df = weekly_df.copy()
    df["week"] = pd.to_datetime(df["week"])
    eweek = to_week_start([pd.to_datetime(event_week)])[0]

    df["t"] = np.arange(len(df), dtype=float)
    df["post"] = (df["week"] >= eweek).astype(float)

    X = pd.DataFrame({
        "t": df["t"].astype(float),
        "post": df["post"].astype(float),
    })
    if include_slope_change:
        X["t_post"] = (df["t"] * df["post"]).astype(float)

    if include_month_fe:
        df["month"] = df["week"].dt.month.astype(int)
        X = pd.concat([X, pd.get_dummies(df["month"], prefix="m", drop_first=True, dtype=float)], axis=1)

    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df["y"].astype(float).values

    res = sm.GLM(y, X, family=sm.families.Poisson()).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}, maxiter=200
    )

    # IRRs for key params
    out = {}
    for name in ["post", "t_post"]:
        if name in res.params.index:
            b = float(res.params[name])
            se = float(res.bse[name])
            out[name] = {
                "beta_log": b,
                "IRR": float(np.exp(b)),
                "CI_lo": float(np.exp(b - 1.96*se)),
                "CI_hi": float(np.exp(b + 1.96*se)),
                "p": float(res.pvalues[name]),
            }
    return res, out
