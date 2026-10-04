"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_index.png, 02_skill.png, 03_groups.png, 04_passthrough.png, 05_inflation.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import GROUPS, ffpi

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
F = ffpi(); OV = pd.read_csv(R / "overview.csv").set_index("series"); FC = pd.read_csv(R / "forecast.csv"); GR = pd.read_csv(R / "groups.csv"); SP = pd.read_csv(R / "subperiods.csv"); PT = pd.read_csv(R / "passthrough.csv"); PS = pd.read_csv(R / "passthrough_summary.csv").set_index("series")
IN = pd.read_csv(R / "inflation.csv").set_index("model"); EP = pd.read_csv(R / "episode.csv").set_index("key")["value"]
H = (1, 2, 3, 6, 9, 12); COL = {"Meat": "#c9b458", "Dairy": GRAY, "Cereals": GREEN, "Oils": ORANGE, "Sugar": "#b06bd0"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def fc(m, h, k): return float(FC[(FC["method"] == m) & (FC["horizon"] == h)][k].iloc[0])


def index(ax, fs=9):
    x = F.index.to_timestamp(); ax.plot(x, F["Food Price Index"], color=BLUE, linewidth=2.2); pk = F["Food Price Index"].idxmax(); ax.scatter([pk.to_timestamp()], [F["Food Price Index"].max()], color=ORANGE, s=44, zorder=4)
    ax.annotate(f"{pk.strftime('%B %Y')}: {F['Food Price Index'].max():.0f}", (pk.to_timestamp(), F["Food Price Index"].max()), xytext=(-110, -4), textcoords="offset points", color=INK, fontsize=fs); ax.axhline(100, color=DIM, linestyle=":", linewidth=1); ax.text(x[0], 102, "2014-2016 = 100", color=DIM, fontsize=8.5)
    ax.set_ylim(40, 170); ax.set_ylabel("FAO Food Price Index"); ax.set_title("World food prices, monthly", fontsize=12)


def skill_bars(ax, fs=10):
    x = np.arange(len(H)); v = [fc("AR(1)", h, "skill_vs_naive") for h in H]; p = [fc("AR(1)", h, "dm_p") for h in H]; ax.bar(x, [100 * a for a in v], color=BLUE, width=0.6)
    for xi, vi, pi, h in zip(x, v, p, H):
        ax.text(xi, 100 * vi + (1.2 if vi >= 0 else -1.2), f"{100 * vi:.0f}%", ha="center", va="bottom" if vi >= 0 else "top", fontsize=fs, color=INK)
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(x); ax.set_xticklabels([f"{h} month" + ("s" if h > 1 else "") + f"\n±{100 * fc('naive', h, 'rmse'):.0f}%" for h in H], fontsize=9); ax.set_ylim(-4, 32); ax.set_ylabel("how much better than 'no change' (skill, %)"); ax.grid(axis="x", visible=False)
    ax.set_xlabel("months ahead, and the typical error of 'no change' over that horizon (±)", fontsize=9.5)


def groups_overview(axes):
    ax = axes[0]; x = F.index.to_timestamp(); ax.plot(x, F["Food Price Index"], color=BLUE, linewidth=2.4, label="all food")
    for g in ("Meat", "Dairy", "Cereals", "Oils", "Sugar"): ax.plot(x, F[g], color=COL[g], linewidth=1.0, label=g)
    ax.set_ylim(0, 260); ax.set_ylabel("index (2014-2016 = 100)"); ax.legend(frameon=False, labelcolor=INK, fontsize=8, ncol=3, loc="upper left"); ax.set_title("The five groups", fontsize=12)
    ax = axes[1]; names = GROUPS; xs = np.arange(len(names)); ax.bar(xs, [100 * OV.loc[g, "lag1_autocorrelation"] for g in names], color=[BLUE if g == "Food Price Index" else COL[g] for g in names], width=0.6)
    for xi, g in zip(xs, names): ax.text(xi, 100 * OV.loc[g, "lag1_autocorrelation"] + 1, f"{OV.loc[g, 'lag1_autocorrelation']:.2f}", ha="center", fontsize=9, color=INK)
    ax.axhline(100 * OV["averaging_alone"].iloc[0], color=ORANGE, linestyle="--", linewidth=1.3, label="what averaging alone gives (0.25)"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right"); ax.set_xticks(xs); ax.set_xticklabels(["all food", "meat", "dairy", "cereals", "oils", "sugar"], fontsize=9); ax.set_ylim(0, 58)
    ax.set_ylabel("correlation with last month's change (%)"); ax.grid(axis="x", visible=False); ax.set_title("Prices have momentum", fontsize=12)


def skill(axes):
    ax = axes[0]
    for m, lab, c, ls in (("AR(1)", "AR(1) on the monthly change", BLUE, "-"), ("momentum", "last month and last year", GREEN, "-"), ("drift", "average drift", GRAY, "--")):
        ax.plot(H, [100 * fc(m, h, "skill_vs_naive") for h in H], color=c, linewidth=2.2, linestyle=ls, marker="o", markersize=4, label=lab)
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(H); ax.set_xlabel("months ahead"); ax.set_ylabel("skill against 'no change' (%)"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right"); ax.set_title("Which forecasts beat 'no change'", fontsize=12)
    ax = axes[1]; v = [100 * fc("naive", h, "rmse") for h in H]; ax.bar(range(6), v, color=ORANGE, width=0.6)
    for i, vi in enumerate(v): ax.text(i, vi + 0.4, f"{vi:.1f}%", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{h}" for h in H]); ax.set_xlabel("months ahead"); ax.set_ylabel("typical error of 'no change' (%)"); ax.grid(axis="x", visible=False); ax.set_title("How uncertain the index is", fontsize=12)


def groups(axes):
    ax = axes[0]; names = ["Meat", "Dairy", "Cereals", "Oils", "Sugar", "Food Price Index"]; x = np.arange(6); w = 0.27
    for dx, h, c in ((-w, 1, "#2a6dba"), (0, 3, BLUE), (w, 12, "#9ec5f2")):
        v = [100 * GR[(GR["group"] == g) & (GR["horizon"] == h)]["skill_ar1"].iloc[0] for g in names]; ax.bar(x + dx, v, width=w * 0.92, color=c, label=f"{h} month" + ("s" if h > 1 else ""))
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(x); ax.set_xticklabels(["meat", "dairy", "cereals", "oils", "sugar", "all food"], fontsize=9); ax.set_ylabel("AR(1) skill against 'no change' (%)"); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left"); ax.grid(axis="x", visible=False); ax.set_title("Skill by group", fontsize=12)
    ax = axes[1]; v = [100 * GR[(GR["group"] == g) & (GR["horizon"] == 12)]["naive_rmse"].iloc[0] for g in names]; ax.barh(x, v, color=[COL.get(g, BLUE) for g in names], height=0.6)
    for xi, vi in zip(x, v): ax.text(vi + 0.5, xi, f"{vi:.0f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(x); ax.set_yticklabels(["meat", "dairy", "cereals", "oils", "sugar", "all food"], fontsize=9); ax.invert_yaxis(); ax.set_xlabel("typical error of 'no change' a year ahead (%)"); ax.grid(axis="y", visible=False); ax.set_title("A year ahead, by group", fontsize=12)


def passthrough(axes):
    ax = axes[0]
    for sid, lab, c in (("CUSR0000SAF11", "food at home", ORANGE), ("CPIUFDSL", "all food", BLUE)):
        d = PT[PT["series"] == sid]; ax.plot(d["lag"], 100 * d["cumulative"], color=c, linewidth=2.2, marker="o", markersize=4, label=lab)
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(range(0, 13, 2)); ax.set_xlabel("months after a change in the FAO index"); ax.set_ylabel("US food price change per 100% world rise (%)"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left"); ax.set_title("Passing it on to the shop", fontsize=12)
    ax = axes[1]; v = [100 * EP["log rise of the FAO index, low to peak"], 100 * EP["log rise of US food prices, low to the peak"], 100 * EP["log rise of US food prices, low to 12 months after the peak"]]; ax.bar(range(3), v, color=[BLUE, ORANGE, ORANGE], width=0.6, alpha=1)
    for i, vi in enumerate(v): ax.text(i, vi + 1, f"{vi:.0f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["FAO index,\nMay 2020 to\nMarch 2022", "US food prices,\nsame months", "US food prices,\nto March 2023"], fontsize=9); ax.set_ylim(0, 65); ax.set_ylabel("rise (log points, %)"); ax.grid(axis="x", visible=False); ax.set_title("The 2020 to 2022 spike", fontsize=12)


def inflation(axes):
    ax = axes[0]; order = ["last year's inflation", "AR (direct)", "mean", "AR + FAO index"]; labs = ["last year's\ninflation", "AR on last\nyear's inflation", "average\ninflation", "AR + world\nfood prices"]; v = [100 * IN.loc[m, "r2_oos_vs_mean"] for m in order]
    ax.bar(range(4), v, color=[GRAY, GRAY, GRAY, GREEN], width=0.6)
    for i, vi in enumerate(v): ax.text(i, vi + (1 if vi >= 0 else -1), f"{vi:.0f}%", ha="center", va="bottom" if vi >= 0 else "top", fontsize=10, color=INK)
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5); ax.set_ylim(-35, 40); ax.set_ylabel("out-of-sample R² against the average (%)"); ax.grid(axis="x", visible=False); ax.set_title("Forecasting US food inflation a year ahead", fontsize=12)
    ax = axes[1]; hs = (1, 3, 6, 12); x = np.arange(4); w = 0.38
    for dx, per, c, lab in ((-w / 2, "origins 2005-01 to 2019-12", GRAY, "2005 to 2019"), (w / 2, "origins 2020-01 on", BLUE, "from 2020")):
        v = [100 * SP[(SP["period"] == per) & (SP["horizon"] == h)]["skill_ar1"].iloc[0] for h in hs]; ax.bar(x + dx, v, width=w * 0.92, color=c, label=lab)
        for xi, vi in zip(x + dx, v): ax.text(xi, vi + (0.8 if vi >= 0 else -0.8), f"{vi:.0f}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=8.5, color=INK)
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(x); ax.set_xticklabels([f"{h} month" + ("s" if h > 1 else "") for h in hs], fontsize=9); ax.set_ylabel("AR(1) skill for the FAO index (%)"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right"); ax.grid(axis="x", visible=False); ax.set_title("Before and after 2020", fontsize=12)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.15, 1]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1]); index(a, 10.5); a.set_title("World food prices, monthly", fontsize=14); skill_bars(b, 11); b.set_title("Forecasting the FAO index: skill and error, by months ahead", fontsize=14)
    fig.suptitle(f"World food prices can be forecast a month or two ahead; a year ahead the typical error is {100 * fc('naive', 12, 'rmse'):.0f}%", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9)); groups_overview(axes); save(fig, "01_index.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); skill(axes); save(fig, "02_skill.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9)); groups(axes); save(fig, "03_groups.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1)); passthrough(axes); save(fig, "04_passthrough.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0)); inflation(axes); save(fig, "05_inflation.png")


if __name__ == "__main__":
    main()
