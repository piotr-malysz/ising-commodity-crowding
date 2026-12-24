# Results

Written by `isingcrowd run` and `isingcrowd after`; read with [DETAILS.md](../DETAILS.md).

| Folder or file | Contents |
|---|---|
| `research/` | August 2001 to December 2019, can be rerun |
| `holdout/` | January 2020 to December 2026, scored once on 24 December 2026 |
| `after/` | questions asked after the holdout, for both samples; descriptive |
| `.scored_holdout` | the commit and the time of the run on the holdout |
| `data.csv` | every snapshot: source, first and last day, rows, SHA-256 |

## In each sample folder

| File | Contents |
|---|---|
| `verdicts.csv` | H1 to H6: estimate, t-statistic or interval, p-value, p-value from the placebo, and whether the hypothesis holds |
| `where.csv` | H1 and H4: slopes on crowding and its controls, one and four weeks ahead, in basis points at 10% volatility |
| `when.csv` | H2 and H6c: the next four weeks of momentum, value and trend on their crowding, their own or by the Ising field |
| `money.csv` | H3: Sharpe ratio, worst fall, turnover and leverage of each book, and the change that leaning makes |
| `risk.csv` | H5: volatility of the next four weeks on crowding |
| `ties.csv` | H6a: share of the squared spins explained by the field and by plain averages |
| `ising.csv` | H6b: penalty, largest eigenvalue, number of ties and share explained, year by year; chance only for the last year |
| `couplings.csv` | the couplings fitted in the last January of the sample |
| `placebo.csv` | H1, H2, H3 and H6c with the positions of other markets |
| `next_moves.csv` | where a spin goes next: on itself, its field and past prices |
| `index_exploratory.csv` | all markets together on the crowd index |
| `robustness.csv` | H1, H2, H3 and H6c with managed money, with later positions and without one sector at a time |
| `weekly.csv` | weekly returns of the books after costs, and the crowd index |
| `power.csv` | research only: the chance of each test to pass on 360 new weeks |
| `both_samples.csv` | holdout only: the two samples side by side, the size of the change and their average |

In `after/`: `by_year.csv`, `by_market.csv` and `controls.csv` split the slope of H1; `thirds.csv` holds the average
return of the most crowded, the middle and the least crowded third of the markets.

Markets are named by their futures: CL crude oil, HO heating oil, RB gasoline, NG natural gas, GC gold, SI silver, HG
copper, PL platinum, PA palladium, ZC corn, ZW Chicago wheat, KE Kansas wheat, MW Minneapolis wheat, ZS soybeans, ZM
soybean meal, ZL soybean oil, SB sugar, KC coffee, CC cocoa, CT cotton, LE live cattle, GF feeder cattle, HE lean hogs.
