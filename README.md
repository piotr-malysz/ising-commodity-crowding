# ising-commodity-crowding

Speculators tend to pile into the same commodities at the same time. Should a portfolio manager lean against them? An
Ising model measures the crowd: every market is a spin that points to where its speculators stand, and couplings say
which markets they enter and leave together.

**Answer: no. The published effect has changed its sign.** Until 2019 crowded markets lost, as [Kang, Rouwenhorst and
Tang (2021)](https://doi.org/10.2139/ssrn.3803954) found. In the seven years after their data end crowded markets
gained, and momentum that leaned against the crowd fell behind plain momentum. What held up is the map that the Ising
model draws: which markets share a crowd. It helps to count common risk; it is not a signal.

21 commodity futures and the CFTC's weekly reports on positions. Research sample 2001 to 2019; holdout January 2020 to
December 2026, scored once, after the tests had been committed.

## Key results

| Claim | Research sample | Holdout | Holds? |
|---|---|---|---|
| **Crowded markets earn less** over four weeks, at equal momentum | -21 bp (t = -2.7) | **+29 bp** (t = 2.8) | no, the sign turned |
| **Crowded strategies earn less** over four weeks: momentum and value | -0.28 pp (t = -2.1) | -0.17 pp (t = -0.9) | not proven |
| **Leaning against the crowd helps momentum**: Sharpe ratio after costs | +0.30 (0.02 to 0.58) | **-0.56** (-1.07 to -0.13) | no, it hurt |
| **A crowded book is more volatile** over the next four weeks | +4.5% (t = 3.5) | +1.3% (t = 0.5) | not proven |
| **Ising: the couplings explain positions** better than the average of all markets | +9 pp (6 to 13) | +12 pp (8 to 16) | yes |
| and better than the average of the sector | +3 pp (-1 to 7) | 0 pp (-3 to 4) | not proven |
| **Ising: the ties are real, but the crowd does not hold itself up**: largest eigenvalue, critical at 1 | 0.67 (chance: up to 0.39) | 0.65 (chance: up to 0.33) | yes |
| **Ising: strategies crowded by their neighbours earn less** over four weeks | -0.33 pp (t = -2.7) | +0.04 pp (t = 0.2) | no |

*bp: the most crowded market against the middle of the ranking, at 10% volatility a year. pp of return: per standard
deviation of crowding, for a book at 10% volatility. In brackets t-statistics or 90% intervals.*

- **It was not one bad year.** Crowded markets did worse in 13 of the 19 years of the research sample and better in all
  seven of the holdout. The new sign stays without controls, without any one sector, with managed money alone and with
  positions known one or three weeks later.
- **What the rule would have cost.** A book short the crowded markets and long the others had a Sharpe ratio of 0.18
  after costs in the research sample and -0.88 in the holdout.
- **The new sign is no rule either.** It was found in the holdout, not predicted, so nothing has tested it yet.
- **The crowd follows prices, not its neighbours.** Speculators go where prices went in the past month, and an unusual
  position loses a quarter to a third of its size in four weeks. What the coupled markets say does not foretell the next
  move: the ties are common news, not contagion.
- **Who shares a crowd.** Soybeans with meal, live with feeder cattle, the wheats with each other, gold with silver. A
  fifth of the coupling runs between sectors: copper goes with cotton and heating oil.

![What the most crowded market earned, by year](figures/by_year.png)

*Dots: average of the year; lines: 90% intervals. The first weeks of the sample, in 2001, are left out.*

![The crowd as an Ising network](figures/network.png)

*Couplings learned to the end of 2025, positions of 8 December 2026. Speculators stood below their habits in 19 of 23
markets, and the crowd index, the average spin on a scale from 0 to 100, was at 26.*

## How it was done

- **Data:** positions of large speculators in 23 markets from the CFTC's Commitments of Traders, used from the first
  session of the week after publication; front futures of 21 of them from Yahoo Finance, without the jumps between
  contracts.
- **Spins:** net position over open interest, minus its mean of the past year, in standard deviations, squeezed to
  between -1 and 1.
- **Couplings:** a mean-field Ising model, `m = tanh(W s)`, fitted each January on earlier years only, with a penalty
  that is chosen on those years as well.
- **Tests:** Fama-MacBeth regressions, books after costs with a block bootstrap, a placebo that gives every market the
  positions of another one, and code that refuses to score the holdout twice.

## Reproduce

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
isingcrowd data                       # downloads the snapshots and compares their hashes with results/data.csv
isingcrowd run --sample research      # about a minute
isingcrowd figures
isingcrowd now                        # where the crowd stands in the latest report
```

`isingcrowd run --sample holdout` is refused: the sample has been scored.

## More

- [DETAILS.md](DETAILS.md): the model, hypotheses, every result, what it means for a portfolio manager, limitations,
  literature
- [results/](results/README.md): all tables; `verdicts.csv` in each sample holds the tests above

## Data and licence

The CFTC's reports and Yahoo's prices are downloaded at run time and not redistributed. Code: MIT. Not investment
advice.
