"""Steps 2-4: audit the series, then ask how far ahead world food prices can be forecast and how much of them reaches US shoppers.

    ./venv/bin/python analyze.py
        -> results/audit.csv  overview.csv  forecast.csv  groups.csv  subperiods.csv  passthrough.csv  passthrough_summary.csv  inflation.csv  episode.csv  summary.csv

Data: the FAO Food Price Index (2014-2016 = 100) and its five groups, monthly, January 1990 to September 2026; the US consumer price indices for food and for food at home (FRED), to August 2026. Forecasts of the change in the log index over the next h months (h = 1, 2, 3, 6, 9, 12) are made every month from
January 2005, each time using only the months up to then: "naive" (no change), "drift" (the average monthly change so far), "AR(1)" (an autoregression of the monthly change on the previous month's, fitted by least squares on all months so far and iterated h months ahead) and "momentum" (the h-month change regressed on last month's change
and the last twelve months' change, fitted separately for each h). Skill is 1 - MSE / MSE of the naive forecast; the Diebold-Mariano test uses Bartlett weights with h-1 lags. Pass-through is the regression of the monthly log change of a US food price index on the FAO index's change this month and the 12 months before (Newey-West,
12 lags). The inflation forecast is for the next 12 months' change in the US food index, from the last 12 months' change and, in the second model, the FAO index's last 12 months' change, with models refitted each month.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
H, START, LAGS_PT = (1, 2, 3, 6, 9, 12), "2005-01", 12
GROUPS = ["Food Price Index", "Meat", "Dairy", "Cereals", "Oils", "Sugar"]
METHODS = ["naive", "drift", "AR(1)", "momentum"]


def ffpi():
    f = pd.read_csv(D / "food_price_indices_data.csv", skiprows=2, usecols=range(7)); f = f.dropna(subset=["Date"]); f = f[f["Date"].astype(str).str.match(r"\d{4}-\d{2}")]; f["Date"] = pd.PeriodIndex(f["Date"], freq="M"); return f.set_index("Date").astype(float)


def fred(sid):
    d = pd.read_csv(D / f"{sid}.csv"); d.columns = ["date", "v"]; d["m"] = pd.PeriodIndex(pd.to_datetime(d["date"]), freq="M"); return d.set_index("m")["v"].astype(float)


def ols(X, y):
    Xa = np.c_[np.ones(len(y)), X]; inv = np.linalg.inv(Xa.T @ Xa); b = inv @ Xa.T @ y; return b, inv, y - Xa @ b, Xa


def hac_cov(Xa, e, inv, lags):
    n, k = Xa.shape; u = Xa * e[:, None]; S = u.T @ u
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1); G = u[l:].T @ u[:-l]; S += w * (G + G.T)
    return inv @ S @ inv * n / (n - k)


def dm(d, lags):
    n = len(d); e = d - d.mean(); g = lambda l: float((e[l:] * e[:n - l]).sum() / n); var = (g(0) + 2 * sum((1 - l / (lags + 1)) * g(l) for l in range(1, lags + 1))) / n; t = d.mean() / np.sqrt(var); return float(t), float(2 * stats.norm.sf(abs(t)))


def forecast_errors(y, hs, start):
    """errors (actual minus forecast) of the h-month change in the log index, for each method and horizon, origins start .. n-1-h"""
    n = len(y); dd = np.r_[np.nan, np.diff(y)]; out = {(m, h): [] for m in METHODS for h in hs}
    for h in hs:
        for t in range(start, n - h):
            act = y[t + h] - y[t]; mu = np.nanmean(dd[1:t + 1]); s = np.arange(2, t + 1); c0, ph = ols(dd[s - 1][:, None], dd[s])[0]; m_ = c0 / (1 - ph); fc = sum(m_ + ph ** j * (dd[t] - m_) for j in range(1, h + 1))
            ss = np.arange(13, t - h + 1); b = ols(np.c_[dd[ss], y[ss] - y[ss - 12]], y[ss + h] - y[ss])[0]; fc2 = b[0] + b[1] * dd[t] + b[2] * (y[t] - y[t - 12])
            out[("naive", h)].append(act); out[("drift", h)].append(act - h * mu); out[("AR(1)", h)].append(act - fc); out[("momentum", h)].append(act - fc2)
    return {k: np.array(v) for k, v in out.items()}


def main():
    R.mkdir(exist_ok=True)
    f = ffpi(); idx = f.index; n = len(f); cpi = {s: fred(s) for s in ("CPIUFDSL", "CUSR0000SAF11", "CPIAUCSL")}
    audit = [("months in the FAO index", n), ("first month", int(str(idx[0]).replace("-", ""))), ("last month", int(str(idx[-1]).replace("-", ""))), ("missing values", int(f.isna().sum().sum())), ("base period 2014-2016 mean of the index", float(f.loc["2014-01":"2016-12", "Food Price Index"].mean()))]
    for s, v in cpi.items(): audit += [(f"{s} months", len(v)), (f"{s} last month", int(str(v.index[-1]).replace("-", ""))), (f"{s} months with no value since 1990", int(v.loc["1990-01":].isna().sum())), (f"{s} first of them", int(str(v.loc["1990-01":][v.loc["1990-01":].isna()].index[0]).replace("-", "")) if v.loc["1990-01":].isna().any() else 0)]
    pd.DataFrame(audit, columns=["check", "value"]).to_csv(R / "audit.csv", index=False)
    art = (21 ** 2 - 1) / (4 * 21 ** 2 + 2); ov = []
    for g in GROUPS:
        s = f[g]; d = np.log(s).diff().dropna(); ov.append({"series": g, "first": float(s.iloc[0]), "latest": float(s.iloc[-1]), "peak": float(s.max()), "peak_month": int(str(s.idxmax()).replace("-", "")), "low": float(s.min()), "low_month": int(str(s.idxmin()).replace("-", "")), "annualised_volatility": float(d.std(ddof=1) * np.sqrt(12)), "lag1_autocorrelation": float(d.autocorr(1)), "averaging_alone": art})
    pd.DataFrame(ov).to_csv(R / "overview.csv", index=False)
    start = list(idx.astype(str)).index(START); fe = {}; rows = []
    for g in GROUPS: fe[g] = forecast_errors(np.log(f[g].to_numpy()), H if g == "Food Price Index" else (1, 3, 12), start)
    for h in H:
        en = fe["Food Price Index"][("naive", h)]
        for m in METHODS:
            e = fe["Food Price Index"][(m, h)]; row = {"horizon": h, "method": m, "n": len(e), "rmse": float(np.sqrt((e ** 2).mean())), "skill_vs_naive": 1 - float((e ** 2).sum() / (en ** 2).sum())}
            if m != "naive": t_, p_ = dm(en ** 2 - e ** 2, h - 1); row.update({"dm_t": t_, "dm_p": p_})
            rows.append(row)
    pd.DataFrame(rows).to_csv(R / "forecast.csv", index=False)
    pd.DataFrame([{"group": g, "horizon": h, "naive_rmse": float(np.sqrt((fe[g][("naive", h)] ** 2).mean())), "skill_ar1": 1 - float((fe[g][("AR(1)", h)] ** 2).sum() / (fe[g][("naive", h)] ** 2).sum())} for g in GROUPS for h in (1, 3, 12)]).to_csv(R / "groups.csv", index=False)
    split = list(idx.astype(str)).index("2020-01") - start; sp = []
    for name, sl in (("origins 2005-01 to 2019-12", lambda e, h: e[:split]), ("origins 2020-01 on", lambda e, h: e[split:])):
        for h in (1, 3, 6, 12):
            en, ea = sl(fe["Food Price Index"][("naive", h)], h), sl(fe["Food Price Index"][("AR(1)", h)], h); sp.append({"period": name, "horizon": h, "n": len(en), "naive_rmse": float(np.sqrt((en ** 2).mean())), "skill_ar1": 1 - float((ea ** 2).sum() / (en ** 2).sum())})
    pd.DataFrame(sp).to_csv(R / "subperiods.csv", index=False)
    # pass-through to US consumer food prices
    ld = np.log(f["Food Price Index"]).diff(); pt, pts = [], []
    for sid in ("CPIUFDSL", "CUSR0000SAF11"):
        df = pd.DataFrame({"y": np.log(cpi[sid]).diff(), **{f"x{k}": ld.shift(k) for k in range(LAGS_PT + 1)}}).loc["1991-02":"2026-08"]; df = df.dropna()          # the October 2025 CPI was never published: that month and the next one, whose change spans the gap, are left out
        b, inv, e, Xa = ols(df[[f"x{k}" for k in range(LAGS_PT + 1)]].to_numpy(), df["y"].to_numpy()); V = hac_cov(Xa, e, inv, LAGS_PT); se = np.sqrt(np.diag(V)); c = np.r_[0, np.ones(LAGS_PT + 1)]; cum = np.cumsum(b[1:])
        for k in range(LAGS_PT + 1): pt.append({"series": sid, "lag": k, "coefficient": float(b[1 + k]), "se": float(se[1 + k]), "cumulative": float(cum[k])})
        pts.append({"series": sid, "months": len(df), "cumulative_0_12": float(c @ b), "se_cumulative": float(np.sqrt(c @ V @ c)), "r2": 1 - float(e @ e) / float(((df["y"] - df["y"].mean()) ** 2).sum()), "cumulative_0_6": float(b[1:8].sum())})
    pd.DataFrame(pt).to_csv(R / "passthrough.csv", index=False); pd.DataFrame(pts).to_csv(R / "passthrough_summary.csv", index=False)
    # forecasting the next twelve months of US food inflation
    common = pd.period_range("1990-01", "2026-08", freq="M"); yc = np.log(cpi["CPIUFDSL"].reindex(common)).to_numpy(); yf = np.log(f["Food Price Index"].reindex(common)).to_numpy(); m = len(common); st = list(common.astype(str)).index(START); act, pr = [], {k: [] for k in ("mean", "last year's inflation", "AR (direct)", "AR + FAO index")}
    for t in range(st, m - 12):
        s = np.arange(12, t - 11); y = yc[s + 12] - yc[s]; pi = yc[s] - yc[s - 12]; fx = yf[s] - yf[s - 12]; ok = np.isfinite(y) & np.isfinite(pi); s, y, pi, fx = s[ok], y[ok], pi[ok], fx[ok]; pit, fxt = yc[t] - yc[t - 12], yf[t] - yf[t - 12]
        if not np.isfinite(yc[t + 12] - yc[t] + pit): continue
        act.append(yc[t + 12] - yc[t])
        pr["mean"].append(y.mean()); pr["last year's inflation"].append(pit); b = ols(pi[:, None], y)[0]; pr["AR (direct)"].append(b[0] + b[1] * pit); b = ols(np.c_[pi, fx], y)[0]; pr["AR + FAO index"].append(b[0] + b[1] * pit + b[2] * fxt)
    act = np.array(act); em = act - np.array(pr["mean"]); ea = act - np.array(pr["AR (direct)"]); inf = []
    for k, p in pr.items():
        e = act - np.array(p); row = {"model": k, "months": len(e), "rmse": float(np.sqrt((e ** 2).mean())), "r2_oos_vs_mean": 1 - float((e ** 2).sum() / (em ** 2).sum())}
        if k == "AR + FAO index": t_, p_ = dm(ea ** 2 - e ** 2, 11); row.update({"dm_t_vs_ar": t_, "dm_p_vs_ar": p_})
        inf.append(row)
    pd.DataFrame(inf).to_csv(R / "inflation.csv", index=False)
    # the 2020-2022 spike
    ff = f["Food Price Index"]; low = ff.loc["2019-01":"2021-12"].idxmin(); pk = ff.idxmax(); lc = np.log(cpi["CPIUFDSL"]); lg = np.log(ff)
    ep = {"low month": int(str(low).replace("-", "")), "low": float(ff[low]), "peak month": int(str(pk).replace("-", "")), "peak": float(ff[pk]), "months from low to peak": (pk - low).n, "log rise of the FAO index, low to peak": float(lg[pk] - lg[low]), "log rise of US food prices, low to 12 months after the peak": float(lc[pk + 12] - lc[low]), "log rise of US food prices, low to the peak": float(lc[pk] - lc[low]),
          "log change of the FAO index, peak to latest": float(lg.iloc[-1] - lg[pk])}
    pd.DataFrame(list(ep.items()), columns=["key", "value"]).to_csv(R / "episode.csv", index=False)
    pd.DataFrame(list(({"origins": len(fe["Food Price Index"][("naive", 1)]), "inflation_forecast_months": len(act), "averaging_alone_lag1": art}).items()), columns=["key", "value"]).to_csv(R / "summary.csv", index=False)
    for fn in ("audit", "overview", "forecast", "groups", "subperiods", "passthrough_summary", "inflation", "episode"):
        print("==", fn); print(pd.read_csv(R / f"{fn}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
