from weekly_its import load_comments, weekly_counts, fit_weekly_its_poisson

df = load_comments("./data/sustainablefashion_sub.csv")
wk = weekly_counts(df, start="2019-01-01", end="2023-12-31")

# Fashion Revolution 2021 start week
res, irr = fit_weekly_its_poisson(
    wk, event_week="2021-04-19",
    hac_lags=2,
    include_slope_change=True,
    include_month_fe=False
)

print(res.summary())
print(irr)
