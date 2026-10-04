"""Step 5: the project's check. Recompute with different code, in plain Python straight from the downloaded files (csv, math and loops: no pandas, numpy or scipy), and compare with results/:

    ./venv/bin/python check.py

the audit; the overview of each FAO series (peak, low, volatility, lag-1 autocorrelation); every rolling-origin forecast of the h-month change in the log index (4 methods, 6 horizons for the overall index and 3 for each group, from January 2005, about 260 origins each, every fit by normal equations solved by Gauss-Jordan
elimination) with RMSE, skill against the naive forecast and Diebold-Mariano p-values; the two subperiods; the distributed-lag pass-through regressions with Newey-West errors (and the standard error of the cumulative effect); the 12-month food-inflation forecasts and their test; and the 2020 to 2022 episode.
Comparisons are at a relative tolerance of 1e-8.
"""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
H, START, LAGS_PT = (1, 2, 3, 6, 9, 12), "2005-01", 12
GROUPS = ["Food Price Index", "Meat", "Dairy", "Cereals", "Oils", "Sugar"]
METHODS = ["naive", "drift", "AR(1)", "momentum"]
n_ok = 0


def same(label, got, want, rel=1e-8):
    global n_ok
    n_ok += 1; want = float(want)
    assert abs(got - want) <= rel * abs(want) + 1e-12, f"{label}: recount {got} != results {want}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def mean(v):
    return sum(v) / len(v)


def inverse(a):
    n = len(a); m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c])); m[c], m[p] = m[p], m[c]; d = m[c][c]; m[c] = [x / d for x in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]; m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [row[n:] for row in m]


def ols(X, y):
    n = len(y); Xa = [[1.0] + list(r) for r in X]; k = len(Xa[0]); xtx = [[sum(Xa[i][a] * Xa[i][b] for i in range(n)) for b in range(k)] for a in range(k)]; inv = inverse(xtx)
    xty = [sum(Xa[i][a] * y[i] for i in range(n)) for a in range(k)]; b = [sum(inv[a][c] * xty[c] for c in range(k)) for a in range(k)]; e = [y[i] - sum(Xa[i][a] * b[a] for a in range(k)) for i in range(n)]
    return b, inv, e, Xa


def hac_cov(Xa, e, inv, lags):
    n, k = len(Xa), len(Xa[0]); u = [[Xa[i][a] * e[i] for a in range(k)] for i in range(n)]; S = [[sum(u[i][a] * u[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        for a in range(k):
            for b in range(k):
                S[a][b] += w * (sum(u[i][a] * u[i - l][b] for i in range(l, n)) + sum(u[i][b] * u[i - l][a] for i in range(l, n)))
    return [[sum(inv[a][p] * S[p][q] * inv[q][b] for p in range(k) for q in range(k)) * n / (n - k) for b in range(k)] for a in range(k)]


def dm(d, lags):
    n = len(d); m = mean(d); e = [v - m for v in d]; g = lambda l: sum(e[i] * e[i - l] for i in range(l, n)) / n
    var = (g(0) + 2 * sum((1 - l / (lags + 1)) * g(l) for l in range(1, lags + 1))) / n; t = m / math.sqrt(var); return t, math.erfc(abs(t) / math.sqrt(2))


def forecast_errors(y, hs, start):
    n = len(y); dd = [None] + [y[i] - y[i - 1] for i in range(1, n)]; out = {(m, h): [] for m in METHODS for h in hs}
    for h in hs:
        for t in range(start, n - h):
            act = y[t + h] - y[t]; mu = mean(dd[1:t + 1]); s = list(range(2, t + 1)); c0, ph = ols([[dd[i - 1]] for i in s], [dd[i] for i in s])[0][:2]; m_ = c0 / (1 - ph); fc = sum(m_ + ph ** j * (dd[t] - m_) for j in range(1, h + 1))
            ss = list(range(13, t - h + 1)); b = ols([[dd[i], y[i] - y[i - 12]] for i in ss], [y[i + h] - y[i] for i in ss])[0]; fc2 = b[0] + b[1] * dd[t] + b[2] * (y[t] - y[t - 12])
            out[("naive", h)].append(act); out[("drift", h)].append(act - h * mu); out[("AR(1)", h)].append(act - fc); out[("momentum", h)].append(act - fc2)
    return out


def rmse(e):
    return math.sqrt(sum(v * v for v in e) / len(e))


def sse(e):
    return sum(v * v for v in e)


def pidx(s):
    y, m = int(s[:4]), int(s[5:7]); return y * 12 + m - 1


def code(i):
    return (i // 12) * 100 + i % 12 + 1


def main():
    rows = list(csv.reader(open(D / "food_price_indices_data.csv"))); data = [r for r in rows if re.match(r"\d{4}-\d{2}$", r[0])]; months = [pidx(r[0]) for r in data]; f = {g: [float(r[1 + j]) for r in data] for j, g in enumerate(GROUPS)}; n = len(months)
    assert months == list(range(months[0], months[0] + n)); first = months[0]
    cpi = {}
    for sid in ("CPIUFDSL", "CUSR0000SAF11", "CPIAUCSL"):
        cpi[sid] = {pidx(r[0][:7]): (float(r[1]) if r[1] != "" else None) for r in list(csv.reader(open(D / f"{sid}.csv")))[1:]}
    aud = {r["check"]: float(r["value"]) for r in table("audit")}
    same("months", n, aud["months in the FAO index"]); same("first", code(months[0]), aud["first month"]); same("last", code(months[-1]), aud["last month"]); same("missing", 0, aud["missing values"]); same("base", mean([f["Food Price Index"][i] for i in range(n) if 2014 <= months[i] // 12 <= 2016]), aud["base period 2014-2016 mean of the index"])
    for sid, v in cpi.items():
        ms = sorted(v); late = [m for m in ms if m >= pidx("1990-01") and v[m] is None]; same(sid + " months", len(ms), aud[f"{sid} months"]); same(sid + " last", code(ms[-1]), aud[f"{sid} last month"]); same(sid + " none", len(late), aud[f"{sid} months with no value since 1990"]); same(sid + " first none", code(late[0]) if late else 0, aud[f"{sid} first of them"])
    art = (21 ** 2 - 1) / (4 * 21 ** 2 + 2)
    for r in table("overview"):
        s = f[r["series"]]; d = [math.log(s[i]) - math.log(s[i - 1]) for i in range(1, n)]; m = mean(d); sd = math.sqrt(sum((v - m) ** 2 for v in d) / (len(d) - 1)); a, b = d[1:], d[:-1]; ma, mb = mean(a), mean(b)
        pk = max(range(n), key=lambda i: (s[i], -i)); lo = min(range(n), key=lambda i: (s[i], i))
        same("first", s[0], r["first"]); same("latest", s[-1], r["latest"]); same("peak", s[pk], r["peak"]); same("peak month", code(months[pk]), r["peak_month"]); same("low", s[lo], r["low"]); same("low month", code(months[lo]), r["low_month"]); same("vol", sd * math.sqrt(12), r["annualised_volatility"])
        same("autocorr", sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)), r["lag1_autocorrelation"]); same("artefact", art, r["averaging_alone"])
    start = months.index(pidx(START)); fe = {g: forecast_errors([math.log(v) for v in f[g]], H if g == "Food Price Index" else (1, 3, 12), start) for g in GROUPS}
    for r in table("forecast"):
        h = int(r["horizon"]); e = fe["Food Price Index"][(r["method"], h)]; en = fe["Food Price Index"][("naive", h)]; same("n", len(e), r["n"]); same(f"rmse {r['method']} {h}", rmse(e), r["rmse"]); same(f"skill {r['method']} {h}", 1 - sse(e) / sse(en), r["skill_vs_naive"])
        if r["method"] != "naive":
            t_, p_ = dm([a * a - b * b for a, b in zip(en, e)], h - 1); same("dm t", t_, r["dm_t"]); same("dm p", p_, r["dm_p"], 1e-7)
    for r in table("groups"):
        g, h = r["group"], int(r["horizon"]); same(f"naive rmse {g} {h}", rmse(fe[g][("naive", h)]), r["naive_rmse"]); same(f"skill ar1 {g} {h}", 1 - sse(fe[g][("AR(1)", h)]) / sse(fe[g][("naive", h)]), r["skill_ar1"])
    split = months.index(pidx("2020-01")) - start
    for r in table("subperiods"):
        h = int(r["horizon"]); sl = (lambda e: e[:split]) if r["period"].startswith("origins 2005") else (lambda e: e[split:]); en, ea = sl(fe["Food Price Index"][("naive", h)]), sl(fe["Food Price Index"][("AR(1)", h)]); same("n", len(en), r["n"]); same("naive rmse", rmse(en), r["naive_rmse"]); same("skill", 1 - sse(ea) / sse(en), r["skill_ar1"])
    lf = [None] + [math.log(f["Food Price Index"][i]) - math.log(f["Food Price Index"][i - 1]) for i in range(1, n)]; pts = {r["series"]: r for r in table("passthrough_summary")}; ptc = table("passthrough")
    for sid in ("CPIUFDSL", "CUSR0000SAF11"):
        Xr, yr = [], []
        for t in range(pidx("1991-02"), pidx("2026-08") + 1):
            c1, c0 = cpi[sid].get(t), cpi[sid].get(t - 1)
            if c1 is None or c0 is None: continue
            Xr.append([lf[t - k - first] for k in range(LAGS_PT + 1)]); yr.append(math.log(c1) - math.log(c0))
        b, inv, e, Xa = ols(Xr, yr); V = hac_cov(Xa, e, inv, LAGS_PT); cum = 0.0; ps = pts[sid]
        for r in [r for r in ptc if r["series"] == sid]:
            k = int(r["lag"]); cum += b[1 + k]; same(f"coef {sid} {k}", b[1 + k], r["coefficient"]); same("se", math.sqrt(V[1 + k][1 + k]), r["se"]); same("cumulative", cum, r["cumulative"])
        c = [0.0] + [1.0] * (LAGS_PT + 1); my = mean(yr); same("months", len(yr), ps["months"]); same("cum 0-12", sum(b[1:]), ps["cumulative_0_12"]); same("se cum", math.sqrt(sum(c[a] * V[a][bb] * c[bb] for a in range(len(c)) for bb in range(len(c)))), ps["se_cumulative"]); same("r2", 1 - sse(e) / sum((v - my) ** 2 for v in yr), ps["r2"]); same("cum 0-6", sum(b[1:8]), ps["cumulative_0_6"])
    common = list(range(pidx("1990-01"), pidx("2026-08") + 1)); yc = [math.log(cpi["CPIUFDSL"][i]) if cpi["CPIUFDSL"].get(i) is not None else None for i in common]; yf = [math.log(f["Food Price Index"][i - first]) for i in common]; m_ = len(common); st = common.index(pidx(START))
    act, pr = [], {k: [] for k in ("mean", "last year's inflation", "AR (direct)", "AR + FAO index")}
    for t in range(st, m_ - 12):
        if yc[t + 12] is None or yc[t] is None or yc[t - 12] is None: continue
        tr = [s for s in range(12, t - 11) if yc[s + 12] is not None and yc[s] is not None and yc[s - 12] is not None]; y = [yc[s + 12] - yc[s] for s in tr]; pi = [yc[s] - yc[s - 12] for s in tr]; fx = [yf[s] - yf[s - 12] for s in tr]; pit, fxt = yc[t] - yc[t - 12], yf[t] - yf[t - 12]
        act.append(yc[t + 12] - yc[t]); pr["mean"].append(mean(y)); pr["last year's inflation"].append(pit); b = ols([[p] for p in pi], y)[0]; pr["AR (direct)"].append(b[0] + b[1] * pit); b = ols([[p, q] for p, q in zip(pi, fx)], y)[0]; pr["AR + FAO index"].append(b[0] + b[1] * pit + b[2] * fxt)
    em = [a - p for a, p in zip(act, pr["mean"])]; ea = [a - p for a, p in zip(act, pr["AR (direct)"])]
    for r in table("inflation"):
        e = [a - p for a, p in zip(act, pr[r["model"]])]; same("months", len(e), r["months"]); same(f"rmse {r['model']}", rmse(e), r["rmse"]); same(f"r2 {r['model']}", 1 - sse(e) / sse(em), r["r2_oos_vs_mean"])
        if r["model"] == "AR + FAO index":
            t_, p_ = dm([a * a - b * b for a, b in zip(ea, e)], 11); same("dm t", t_, r["dm_t_vs_ar"]); same("dm p", p_, r["dm_p_vs_ar"], 1e-7)
    ff = f["Food Price Index"]; lows = [i for i in range(n) if pidx("2019-01") <= months[i] <= pidx("2021-12")]; low = min(lows, key=lambda i: (ff[i], i)); pk = max(range(n), key=lambda i: (ff[i], -i)); lc = lambda i: math.log(cpi["CPIUFDSL"][months[i]]); lg = lambda i: math.log(ff[i])
    ep = {r["key"]: float(r["value"]) for r in table("episode")}
    same("low month", code(months[low]), ep["low month"]); same("low", ff[low], ep["low"]); same("peak month", code(months[pk]), ep["peak month"]); same("peak", ff[pk], ep["peak"]); same("months", pk - low, ep["months from low to peak"]); same("rise", lg(pk) - lg(low), ep["log rise of the FAO index, low to peak"])
    same("us rise 12 after", lc(pk + 12) - lc(low), ep["log rise of US food prices, low to 12 months after the peak"]); same("us rise to peak", lc(pk) - lc(low), ep["log rise of US food prices, low to the peak"]); same("peak to latest", lg(n - 1) - lg(pk), ep["log change of the FAO index, peak to latest"])
    sm = {r["key"]: float(r["value"]) for r in table("summary")}; same("origins", len(fe["Food Price Index"][("naive", 1)]), sm["origins"]); same("inflation months", len(act), sm["inflation_forecast_months"]); same("artefact", art, sm["averaging_alone_lag1"])
    print(f"check.py: {n_ok} recomputed numbers agree with results/; everything is written out in plain Python from the downloaded files")


if __name__ == "__main__":
    main()
