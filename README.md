# How far ahead can world food prices be forecast?

The FAO Food Price Index, monthly since 1990, with its five commodity groups, and the US consumer price indices for food. Five questions:
- how far ahead can the index be forecast better than by saying "no change", and how large is the error beyond that;
- whether the five groups differ;
- whether the same holds in the 2020s;
- how much of a rise in world food prices reaches US shoppers, and how fast;
- whether the world index helps forecast US food inflation a year ahead, even though it cannot itself be forecast that far.

The questions follow GeeksforGeeks' "Food Price Forecasting" (a food price index and its forecast), answered with a rolling-origin test that only ever uses the past. The page with the results and the charts is the build log:

Build log: https://mrrishit909.github.io/projects/food-price-forecast/

## Data

FAO's Food Price Index (FFPI), monthly since January 1990, 2014-2016 = 100, with its meat, dairy, cereals, oils and sugar groups (https://www.fao.org/worldfoodsituation/foodpricesindex/en/, the file `food_price_indices_data.csv`, which FAO replaces every month; the file used runs to September 2026). FAO's Statistical Database Terms of Use put its datasets under CC BY 4.0 unless the dataset's page says otherwise, with additional terms (no use in the promotion of a commercial enterprise); the FFPI page states no other licence. Cite: FAO, Food Price Index. And from FRED (Federal Reserve Bank of St. Louis; source US Bureau of Labor Statistics): CPIUFDSL (the consumer price index for food), CUSR0000SAF11 (food at home) and CPIAUCSL (all items), seasonally adjusted, to August 2026. The files are about 0.10 MB and are fetched by `download.py` (checksums in `results/pull.json`), not committed.

```
./venv/bin/pip install pandas numpy scipy matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/*
./venv/bin/python analyze.py     # results/*   (a few seconds)
./venv/bin/python check.py       # a few seconds
./venv/bin/python charts.py
```

## Steps

1. **Download** the FAO file and the three FRED series, with their checksums.
2. **Audit.** Months, missing values and the base period of the FAO index. The US consumer price index for October 2025 was never published (the federal shutdown), so the three CPI series each have one gap, which the regressions and forecasts skip.
3. **Overview.** For each group: peak, low, annualised volatility, and the lag-1 autocorrelation of its monthly change, against the exact value (0.249) that averaging a daily random walk over 21 days gives.
4. **Rolling-origin forecasts of the FAO index.** Every month from January 2005 (260 origins at one month ahead), using only the months up to then, the change of the log index over the next 1, 2, 3, 6, 9 and 12 months is forecast four ways: "no change"; the average monthly change so far (drift); an AR(1) on the monthly change, refitted every month and iterated; and "momentum", the h-month change regressed on last month's change and the last twelve months' change (refitted for each h). Skill is one minus the ratio of mean squared errors to "no change"; Diebold-Mariano tests with Bartlett weights. The same for each group at 1, 3 and 12 months, and for before and after 2020.
5. **Pass-through.** The monthly log change of US food prices (and of food at home) regressed on the FAO index's change this month and the 12 months before, 1991 to 2026, with Newey-West errors and the standard error of the cumulative effect.
6. **US food inflation, a year ahead.** The next twelve months' change in US food prices forecast from the last twelve months' change alone, and with the FAO index's last twelve months' change too; refitted every month, scored out of sample against the average, with a Diebold-Mariano test of the second model against the first.
7. **Check.** `check.py` recomputes everything in plain Python (csv, math and loops: no pandas, numpy or scipy), every fit by Gauss-Jordan elimination: 353 numbers, to a relative tolerance of 1e-8.
8. **Charts.**

## Results

- **The index.** 441 months, January 1990 to September 2026. It peaked at 160 in March 2022 and was lowest, at 51, in May 2002; the latest value is 136. Its volatility is 8.2% a year, and for the groups meat 8%, dairy 14%, cereals 13%, oils 19%, sugar 24%.
- **Prices have momentum.** The correlation of a month's change with the last month's is 0.46 for the whole index and 0.24 to 0.41 for the groups. Averaging a random walk over a month would give 0.25 by itself, so the momentum is more than an artefact for the whole index, cereals, dairy and oils, and no more than one for meat (0.24) and sugar (0.26).
- **A month or two ahead, yes; a year ahead, no.** The AR(1) beats "no change" by 26% of the mean squared error one month ahead (Diebold-Mariano p = 0.001), 19% at two months, 13% at three (p = 0.03), 6% at six (p = 0.26), 1% at nine and -1% at twelve. The average drift never helps (-2.5% at twelve months), and the momentum regression is worse than "no change" from six months on (-24% at twelve).
- **The error of "no change" grows with the horizon.** Its root-mean-square error in the log index is 2.7% at one month, 6.5% at three, 10.9% at six and 16.9% at twelve; that is the scale of the uncertainty about next year's index, and the AR(1) does not reduce it.
- **The groups differ in size, not in kind.** At one month the AR(1) skill is 11% for meat, 22% for dairy, 16% for cereals, 13% for oils and 7% for sugar; at twelve months it is within 7 points of zero for all of them. The error of "no change" a year ahead runs from 10% for meat to 29% for oils.
- **The 2020s are not different.** For origins from 2020 the AR(1) skill is 16% at one month, 11% at three, 8% at six and 5% at twelve (before 2020: 29%, 14%, 5%, -3%); the later sample has only 69 twelve-month origins.
- **Little of a world price rise reaches the shop, slowly.** A 100% rise in the FAO index goes with a rise of 8.8% in US food prices over the same month and the twelve after (standard error 2.0) and of 12.8% in food at home (2.5); 42% of it within six months. The FAO index explains 24% of the monthly variation of US food prices. The 2020 to 2022 episode is larger than that suggests: the index rose 56% (log points) from May 2020 to March 2022, US food prices 10% over the same months and 18% by twelve months after the peak, as energy, labour and general inflation moved too.
- **Yet the world index helps forecast US food inflation.** Over 247 months, the next twelve months' US food inflation forecast from last year's inflation alone has an out-of-sample R-squared against the average of -4% (and -28% if last year's inflation is simply repeated); adding the FAO index's last twelve months' change lifts it to 30%, an improvement over the first model that a Diebold-Mariano test puts at p = 0.014.

## Not done, and caveats

- The FAO index is built from export price quotations, averaged over each month, and re-based in 2020 (the base period 2014-2016 and wider price coverage began with July 2020); the history is as FAO publishes it now.
- All forecasts are of the index, not of any one commodity's market price; nothing about supply, weather, stocks, energy or policy was used. "No change" is a deliberately hard benchmark.
- The evaluation starts in 2005 with 15 years of data and pools all origins; neighbouring origins and horizons overlap, so the Diebold-Mariano p-values rest on a few independent episodes (2007 to 2008, 2010 to 2011, 2021 to 2022).
- The pass-through regression is a distributed lag on monthly changes, with no control for energy, wages or general inflation, which move with world food prices and are partly why the 2020 to 2022 pass-through looks larger.
- The US food inflation test has 247 origins and one model comparison; the forecast improvement could be a feature of the 2021 to 2023 spike. Other countries were not examined.
- The October 2025 CPI is missing; the two months around the gap are skipped in the regression and the forecast origins that need them.
- Nothing from the data is committed, only summaries; the FAO and FRED terms are as above.
