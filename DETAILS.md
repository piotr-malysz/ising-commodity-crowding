# ising-commodity-crowding: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Data](#data) · [The crowd as an Ising model](#the-crowd-as-an-ising-model) · [Hypotheses](#hypotheses) · [Method](#method) · [Results](#results) · [After the holdout](#after-the-holdout) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [Related literature](#related-literature) · [Files](#files) · [Usage](#usage) · [References](#references)

Every week the CFTC publishes how speculators stand in US futures markets. Kang, Rouwenhorst and Tang (2021) find that a
commodity into which they have piled earns less over the next weeks, and that momentum and value earn less when
speculators crowd into them. Their data end on 31 December 2019. This study asks what a portfolio manager would want to
know before trading on it: does it hold in the years after, and does it help to see the crowd as a whole, market tied to
market, the way an Ising model does?

## Data

| Series | What it is | Source |
|---|---|---|
| Legacy report | long and short futures of non-commercial traders and open interest, weekly from October 1992 | [CFTC](https://publicreporting.cftc.gov/), dataset 6dca-aqww |
| Disaggregated report | the same for managed money, from June 2006 | CFTC, dataset 72hh-3qpy |
| Prices | daily closes of front futures from June 2000 | Yahoo Finance |

- **Markets.** The Ising model has 23: crude oil, heating oil, gasoline, natural gas; gold, silver, copper, platinum,
  palladium; corn, Chicago, Kansas and Minneapolis wheat, soybeans, soybean meal and oil; sugar, coffee, cocoa, cotton;
  live cattle, feeder cattle, lean hogs. The books trade 21: Yahoo has no prices for cocoa and Minneapolis wheat.
- **Publication.** A report shows positions of Tuesday and comes out three federal business days later, usually on
  Friday. It is used from the first session of the week after. The 34 reports that came out late (the shutdowns of 2013,
  2018-19 and 2025, the cyber incident of 2023) are used after the day they did come out; `dates.py` lists them with
  their sources. For October 2013 only the weeks are known, and the last possible day is taken. The study ends with the
  report of 8 December 2026, the last one of the old weekly schedule: from 16 December 2026 the CFTC [publishes twice a
  week](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm).
- **Returns.** The front contract is held to its last trading day. The first session of the next contract is left out,
  because the series jumps there. Closes at or below zero are left out as well, which concerns one: crude oil on 20
  April 2020.
- **Snapshots.** Every file is stored on the first download and its SHA-256 is in [results/data.csv](results/data.csv).
  Nothing is redistributed.
- **Checks.** From 2020 there are 362 reports without a gap, each with all 23 markets, and 1,755 to 1,757 sessions a
  market without empty or double days. Weekly returns of twelve markets agree with those of the funds that hold the same
  futures: the correlation runs from 0.88 in corn to 0.98 in gold, silver and palladium. The average return is furthest
  apart in natural gas, by 19 points a year: the front contract goes through the squeezes at expiry, the fund rolls
  before.

## The crowd as an Ising model

In the Ising model of a magnet every atom has a spin, up or down, and is pulled by the spins of its neighbours. Here the
atoms are markets and the spin says where speculators stand compared with their own habits:

- lean = (long - short) / open interest,
- crowding = lean minus its mean over the 52 weeks before, the measure of Kang, Rouwenhorst and Tang,
- spin = tanh(crowding / its standard deviation over three years).

A spin of +1 means that speculators have piled into the market, -1 that they have fled it, 0 that nothing is unusual.
Spins are graded, not just up or down, so they play the part of magnetizations. The mean-field equation ties them
together:

    m_i = tanh( sum_j W_ij s_j )

- **Couplings** W_ij are symmetric, and a market has none with itself. A positive one means that speculators go into
  both markets or out of both. Temperature is not separate: it is part of W.
- **The field** m_i is what the positions in the other markets say about market i.
- **The largest eigenvalue** of W tells whether the crowd can hold itself up. Above 1, the critical point, a crowd can
  stay on one side with no news at all. Below 1 it fades unless something feeds it.
- **The crowd index** is the magnetization of the whole system on a scale from 0 to 100: 50 (1 + mean spin).

W is learned from the past, which makes this an inverse Ising problem. It minimizes the mean squared gap between spins
and fields plus an L1 penalty that keeps weak couplings at zero. It is fitted each January on all reports of earlier
years. The penalty is the one, of six, whose earlier fits explained the year after them best. A field therefore never
uses its own year. A penalty that is too weak misleads: with the weakest one the couplings explain 42% of the past but
14% of the next year, and their largest eigenvalue comes out above 1, a false sign of a critical crowd.

## Hypotheses

The research sample runs from August 2001 to December 2019, the holdout from January 2020 to December 2026. The tests
and their settings were committed first ([10bcab9](../../commit/10bcab95b6a77a31e64e7cbda9eb3d59f23d476b)) and the
holdout was scored once: the code refuses a second run, and [results/.scored_holdout](results/.scored_holdout) records
the commit and the time.

| | Hypothesis | It holds if |
|---|---|---|
| H1 | Crowded markets earn less over the next four weeks, at equal momentum | the slope on crowding is below zero, one-sided test at 5% |
| H2 | Momentum and value earn less when they are crowded | the common slope is below zero, same test |
| H3 | Momentum that leans against the crowd beats plain momentum after costs | the 90% interval of the change in Sharpe ratio is above zero |
| H4 | Positions say more than prices: H1 also stands next to the price move of the past quarter | as H1 |
| H5 | A crowded momentum book is more volatile over the next four weeks than its past volatility suggests | the slope is above zero, one-sided test at 5% |
| H6a | The Ising field explains positions better than a plain average of the other markets: of all, and of the same sector | the 90% interval of the difference is above zero |
| H6b | The ties are real, but the crowd does not hold itself up | the largest eigenvalue is above 95% of those from histories shifted in time, and below 1 |
| H6c | H2 with crowding read from the Ising field, that is from the markets coupled to those of the strategy | as H2 |

## Method

**Crowded markets (H1, H4).** Each week the returns of the next four weeks are regressed across the 21 markets on ranks
of four things: crowding, momentum (the return of the past year), the usual lean (its mean over the past year) and the
return of the past month. Ranks run from -1 to 1, so a slope is the return of the most crowded market against the middle
of the ranking. Returns are scaled to 10% volatility a year. The slope is the average over weeks (Fama and MacBeth
1973), with Newey-West errors of 8 lags.

**Crowded strategies (H2, H6c).** Momentum is long the upper half of the markets by the return of the past year and
short the lower half; value does the same by the fall in price over three years. The crowding of a strategy is the
average crowding of its longs minus that of its shorts, in standard deviations of the past three years. The return of
the next four weeks is regressed on it, with one slope for both strategies. A trend book, long what rose over the past
year and short what fell, is reported next to them.

**Books (H3).** The signal is the rank of momentum, or that rank minus the rank of crowding. The position is 10% x
signal / volatility, divided by the sum of the absolute signals, and a quarter of the book is renewed each week.
Volatility is exponentially weighted with a half-life of 60 sessions. At least 12 markets are needed. Costs per unit
traded are 6 basis points in energy and metals, 8 in grains and livestock and 10 in softs, also on both legs of 5 to 12
rolls a year, as in [commodity-sleeve-pl](https://github.com/piotr-malysz/commodity-sleeve-pl). The interval comes from
a block bootstrap: 26 weeks a block, 5,000 draws, both books in the same weeks.

**Risk (H5).** The log volatility of a book over the next 20 sessions is regressed on the crowding of its positions and
on its past volatility.

**Ising (H6).** The share explained is one minus the squared gaps between spins and fields over the squared spins. The
rivals are averages of the other spins, all or of the same sector, with a slope learned on past years. For chance, every
market keeps its own history but the histories are shifted against each other, 300 times.

**Placebo.** H1, H2, H3 and H6c are repeated 300 times with every market given the positions of another one. The p-value
is the share of these draws that do at least as well as the real positions.

## Results

| | Test | Research sample | Holdout | Holds? |
|---|---|---|---|---|
| H1 | slope on crowding, four weeks | -20.8 bp (t = -2.7), placebo p = 0.010 | +28.7 bp (t = 2.8), placebo p = 0.993 | no, the sign turned |
| H2 | momentum and value on their crowding | -0.28 pp (t = -2.1), placebo p = 0.053 | -0.17 pp (t = -0.9), placebo p = 0.270 | not proven |
| H3 | change in Sharpe ratio | +0.30 (0.02 to 0.58), placebo p = 0.010 | -0.56 (-1.07 to -0.13), placebo p = 0.963 | no, it hurt |
| H4 | H1 next to the past quarter's price move | -18.4 bp (t = -2.1) | +28.5 bp (t = 2.8) | no, the sign turned |
| H5 | volatility of the momentum book | +4.5% (t = 3.5) | +1.3% (t = 0.5) | not proven |
| H6a | field against the average of all markets | +9.3 pp (6.0 to 12.8) | +11.9 pp (8.0 to 15.6) | **yes** |
| | field against the average of the sector | +3.1 pp (-0.8 to 7.5) | +0.4 pp (-3.4 to 4.3) | not proven |
| H6b | largest eigenvalue, and 95% of the shifted ones | 0.67, 0.39 | 0.65, 0.33 | **yes** |
| H6c | momentum and value on their crowding by the field | -0.33 pp (t = -2.7), placebo p = 0.007 | +0.04 pp (t = 0.2), placebo p = 0.570 | no |

In brackets t-statistics or 90% intervals. Everything but one half of H6a held in the research sample, and in the
holdout only what describes positions did. A second program, written separately from the raw files on, gives the same
H1, H2 and H3 in both samples.

**The change is larger than chance allows.** From one sample to the other the slope of H1 moved by 3.9 standard errors,
H4 by 3.5 and the Sharpe ratio of H3 by 2.6. For H2, H5 and H6c the two samples are compatible (0.4, 1.1 and 1.4). Both
together, weighted by precision, leave H1 at -3 bp (t = -0.5), H3 at +0.07 (t = 0.5), H2 at -0.25 pp (t = -2.2), H5 at
+4.0% (t = 3.4) and H6c at -0.25 pp (t = -2.3). These averages flatter: the research sample shaped the tests.

### Crowded markets

| Slope over four weeks, bp (t) | Research sample | Holdout |
|---|---|---|
| Crowding | -20.8 (-2.7) | +28.7 (2.8) |
| Momentum | +20.6 (2.3) | -9.1 (-0.7) |
| Usual lean | +2.5 (0.3) | +11.3 (0.9) |
| Past month | -1.1 (-0.2) | +16.7 (1.4) |

Over one week the slope on crowding was -6.1 bp (t = -2.7) and is now +8.5 bp (t = 2.6).

| Slope of H1 under other choices | Research sample | Holdout |
|---|---|---|
| Managed money instead of all speculators | -3.6 (-0.4), from 2007 | +21.5 (2.1) |
| All speculators in the same years | -22.2 (-2.3), from 2007 | +28.7 (2.8) |
| Positions known 1 week later | -20.3 (-2.8) | +27.1 (2.7) |
| Positions known 3 weeks later | -23.2 (-3.2) | +18.7 (1.9) |
| Without energy | -13.7 (-1.7) | +36.4 (3.2) |
| Without metals | -13.1 (-1.6) | +22.9 (1.8) |
| Without grains | -20.6 (-2.4) | +26.1 (2.0) |
| Without softs | -25.8 (-3.1) | +20.8 (1.9) |
| Without livestock | -26.8 (-3.6) | +27.1 (2.4) |

The research sample had already shown a weak spot: managed money, the traders whom one would call the crowd, had no
effect in 2007 to 2019.

### Crowded strategies

| Four weeks after, pp per standard deviation (t) | Own crowding: research | Holdout | By the Ising field: research | Holdout |
|---|---|---|---|---|
| Momentum | -0.34 (-2.0) | -0.22 (-1.1) | -0.32 (-2.1) | -0.12 (-0.5) |
| Value | -0.22 (-1.3) | -0.13 (-0.5) | -0.33 (-2.2) | +0.18 (0.7) |
| Trend | -0.08 (-0.4) | -0.14 (-0.7) | +0.10 (0.5) | -0.03 (-0.1) |

Unlike single markets, crowded strategies kept their sign: momentum and value still earned less when crowded, by about
two thirds of the earlier amount. Seven years are too short to tell this from nothing.

### Books

Research sample / holdout in every cell, each book scaled to 10% volatility a year:

| Book | Sharpe ratio after costs | Before costs | Worst fall | Traded, times a year |
|---|---|---|---|---|
| Momentum | -0.01 / 0.16 | 0.15 / 0.30 | 51% / 17% | 6.9 / 5.6 |
| Against the crowd | 0.18 / -0.88 | 0.40 / -0.69 | 34% / 73% | 12.3 / 10.2 |
| Momentum, leaning against the crowd | 0.29 / -0.40 | 0.49 / -0.22 | 33% / 33% | 11.5 / 9.3 |
| Momentum, leaning on the Ising field | 0.16 / -0.31 | 0.37 / -0.13 | 30% / 30% | 11.4 / 9.2 |

![Momentum with and without the crowd](figures/books.png)

### Risk

| Volatility of the next four weeks, per standard deviation (t) | Own crowding: research | Holdout | By the Ising field: research | Holdout |
|---|---|---|---|---|
| Momentum book | +4.5% (3.5) | +1.3% (0.5) | +3.3% (2.1) | +4.6% (1.8) |
| Trend book | +3.3% (2.2) | -0.8% (-0.3) | +3.5% (2.2) | +4.1% (1.8) |

The verdict of H5 rests on the first pair. The Ising field was reported next to it and is the steadier of the two: when
the coupled markets are crowded on the side of the book, volatility comes out 3% to 5% higher in both samples and both
books.

### The Ising model

- **The map holds.** The field explains 17.7% of the squared spins in the research sample and 19.2% in the holdout,
  always from couplings of earlier years. The average of all markets explains 8.4% and 7.3%, the average of the sector
  14.6% and 18.7%. So most of the map is sectors, and in the holdout nearly all of it.
- **It is not reliable every year.** In the holdout the share runs from 16% to 29%, but in 2025 it was below zero (-3%):
  the usual groups did not hold.
- **No critical crowd.** The largest eigenvalue was between 0.46 and 0.67 in every year since 2001. The ties are too
  strong for chance and too weak for the crowd to stay up by itself.
- **Prices move the crowd, neighbours do not.** Next to the price move of the past month (t = 26 and 11 for the week
  after) the field says nothing about where a spin goes next (t = 0.2 and 0.5; over four weeks -1.0 and 1.1). Four weeks
  on, a spin has lost 33% of its size in the research sample and 26% in the holdout.
- **The strongest couplings** learned to the end of 2025: soybeans and meal 0.44, live and feeder cattle 0.42, Kansas
  wheat with Chicago and Minneapolis wheat 0.34 each, gold and silver 0.34, crude and heating oil 0.23. 79% of the
  coupling is within sectors. Of the rest copper with cotton (0.17), and heating oil with copper (0.10), are the
  strongest.

![The crowd as an Ising network](figures/network.png)

**The crowd index** was lowest in autumn 2008 and highest in March 2014. On 8 December 2026 it stood at 26, with
speculators below their habits in 19 of 23 markets. It is a description, not a signal. Tested as a side question, a high
index did not come before losses: all markets together earned 0.44 pp more over four weeks per standard deviation in the
research sample (t = 2.5) and 0.11 pp in the holdout (t = 0.4).

![Crowd index](figures/crowd_index.png)

## After the holdout

These questions were asked once the result was known. They describe the change; they are no tests.

- **When.** The slope of H1 was negative in 13 of the 19 years to 2019 and positive in each of the seven after, from +2
  bp in 2022 to +68 bp in 2026. The last seven are not one episode, but 2025 and 2026 weigh most.

![What the most crowded market earned, by year](figures/by_year.png)

- **Controls play no part.** With crowding alone the slope is -13.9 bp (t = -2.1) and +24.3 bp (t = 2.4).
- **Thirds of the ranking.** In the research sample the most crowded third of the markets earned 4 bp in four weeks and
  the least crowded 22 bp. In the holdout it was 37 bp against 6 bp.
- **Where.** The sign turned in metals (-30 to +31 bp, average of the markets of the sector) and grains (-25 to +27 bp).
  In livestock (+20 to +57) and softs (+6 to +35) it had been positive before. In energy crowded markets lost in both
  samples (-16 and -21), in the holdout almost only through natural gas. Lean hogs, gold and sugar added most to the new
  sign.

Why it turned is open. Three readings fit: the published effect was partly luck of its sample; it was traded away after
publication, which would explain zero but not a gain; or speculators were better informed in these years. The data here
cannot tell them apart.

## What this means for a portfolio manager

1. **Do not lean against the crowd by rule.** The effect stood for 19 years, survived costs, a placebo and a delay of
   three weeks, and then cost a momentum book half a point of Sharpe ratio in seven years. Being long what speculators
   have fled needs a reason of its own.
2. **Do not follow the crowd by rule either.** The new sign has had no test.
3. **Count markets that share a crowd as one position.** Speculators enter and leave wheat with corn, soybeans with
   meal, live with feeder cattle, gold with silver, crude with heating oil. A risk limit per sector catches most of it.
   The couplings show what it misses: copper sits with cotton and heating oil.
4. **Expect somewhat more risk, not less return, when a book stands where the crowd stands.** Per standard deviation of
   the Ising field volatility was 3% to 5% higher, a side result but the same in both samples. That is worth a small cut
   in size, not a change of side.
5. **Judge a published signal by the years after its sample.** All that this study adds to the original paper is seven
   years of data and a rule that they are looked at once. They reversed the main result.

## Limitations

- **One holdout of seven years.** It has a pandemic, an inflation and an oil shock in it. It is used up: anything tried
  on these years from now on is exploratory.
- **The tests had modest power.** With effects as large as in the research sample they would have passed on the holdout
  with a chance of 28% (H3) to 69% (H5). For H2 and H5 "not proven" does not mean "no effect". H1, H3 and H4 are
  different: there the holdout speaks against the hypothesis.
- **The research sample is no second opinion.** It covers mostly the same years as the paper, so only the holdout is
  independent evidence.
- **The holdout is blind for positions, not for prices.** What 12-month momentum earned in these markets from 2021 was
  known from [commodity-momentum-analysis](https://github.com/piotr-malysz/commodity-momentum-analysis). How speculators
  stood after 2019 had not been looked at.
- **Two p-values are a little too kind.** With positions of the wrong market H2 and H6c pass a 5% test in 9% and 8% of
  the draws in the research sample, and in 10% and 9% in the holdout.
- **Front contracts are held to expiry.** A desk that rolls earlier has other returns, most of all in natural gas.
- **Costs are assumptions,** and the books are not made to be traded: plain momentum across these markets barely earned
  its costs.
- **The CFTC shows groups, not traders.** Non-commercial traders are a mix. Brent, the base metals of the LME and the
  Chinese markets are missing.
- **The Ising model describes, it does not explain.** Mean-field couplings say who moves together, not who moves whom.

## Related literature

Works marked with \* are cited from their abstract or parts of the text.

- **The effect.** Kang, Rouwenhorst and Tang (2021) report it for 26 commodities from 1993 to 2019, with t-statistics of
  about -5 for the week after and -3.5 for the three weeks that follow, and no test outside the sample. Maréchal
  (2023)\* finds the same sign to 2017. In his regressions the coefficient falls from -0.96 (t = -3.5) to -0.63 (t =
  -1.8) once the years 2018 to 2020 are added, an early sign of what the holdout shows. Uhl (2025)\* finds that trend
  following earns a little less where speculators are aligned with it, and little to exploit, which is the picture of H2
  and H3.
- **After 2019.** No published test of the effect on later years was found. Closest is Kathiravelu (2026)\*: a measure
  of synchronization from physics, computed from positions in 32 futures, predicts neither returns nor drawdowns nor
  volatility. In commodities high synchronization came before continuation, not reversal. That is the sign of H1 in the
  holdout, and it was not confirmed on six other markets either.
- **Published signals fade.** For 97 signals on US stocks McLean and Pontiff (2016)\* find returns 26% lower outside the
  sample and 58% lower after publication.
- **Speculators follow prices.** Past returns explain about a third of the weekly changes in speculators' positions in
  23 commodities (Boos and Grob 2023), and short-term changes in positions come from speculators who demand liquidity
  (Kang, Rouwenhorst and Tang 2020)\*. In managed futures the crowd need not be the losing side: CTAs whose returns
  resemble those of their peers do better (Bollen, Hutchinson and O'Brien 2021)\*.
- **Ties without imitation.** Adrangi and Chatrath (2008)\* find positions in four commodities highly related over
  twenty years, but short of herding: common supply and demand explain almost all of it. H6b and the test of the next
  moves say the same for 23 markets.
- **Crowding and risk.** Evidence from stocks is split: hedge funds in crowded stocks fall more in bad times (Brown,
  Howard and Lundblad 2022)\*, while crowding does not foretell crashes of momentum (Barroso, Edelen and Karehnke
  2022)\*.
- **Ising models of markets.** Kaizoji (2000)\* and Bornholdt (2001) treat traders as spins and get bubbles, crashes and
  clustered volatility from their pull on each other; Sornette (2014)\* reviews this line. Learning couplings from data
  is the inverse Ising problem (Nguyen, Zecchina and Berg 2017)\*. Campajola, Lillo and Tantari (2020)\* solve it for
  single clients of a currency dealer. Here the spins are markets, because the CFTC publishes only totals.

## Files

| File in `src/isingcrowd/` | Holds |
|---|---|
| `config.py` | every choice of the study: markets, samples, windows, costs, test levels |
| `data.py` | snapshots from the CFTC and Yahoo Finance; the cut at the end of a sample |
| `dates.py` | when each report came out and when each contract stopped trading |
| `positions.py` | lean, crowding, spins; what was known on each day |
| `prices.py` | returns without the jumps between contracts, trading days, volatility |
| `ising.py` | couplings, fields, eigenvalue, yearly fits, shifted histories |
| `books.py` | ranks, weights, costs, returns of the books |
| `stats.py` | Fama-MacBeth, Newey-West, pooled slope, block bootstrap |
| `study.py` | the hypotheses on one sample, from data to verdicts |
| `guard.py` | the holdout is scored once |
| `after.py` | the questions asked after the holdout |
| `now.py` | where the crowd stands in the latest report |
| `figures.py`, `cli.py` | figures, the `isingcrowd` command |

69 tests run on simulated markets: a planted price of crowding must be found and its absence must not be mistaken for
one, planted ties between markets must be found with their sign and nothing else, no position may be known before its
publication, and nothing after the end of a sample may be read.

## Usage

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q
isingcrowd data                       # downloads the snapshots into data/ and compares them with results/data.csv
isingcrowd run --sample research      # H1 to H6 on 2001-2019, about a minute; can be rerun at will
isingcrowd after                      # H1 by year, market and controls, for both samples
isingcrowd figures
isingcrowd now                        # downloads the latest reports and prints spin and field of every market
```

`isingcrowd run --sample holdout` stops with a message. `--force` overrides it, and the rerun is recorded in
`results/.scored_holdout`.

## References

- Adrangi B., Chatrath A. (2008), [Do commodity traders herd?](https://doi.org/10.1111/j.1540-6288.2008.00202.x),
  Financial Review 43(3), 461-476.
- Barroso P., Edelen R. M., Karehnke P. (2022), [Crowding and tail risk in momentum
  returns](https://doi.org/10.1017/s0022109021000624), Journal of Financial and Quantitative Analysis 57(4), 1313-1342.
- Bollen N. P. B., Hutchinson M. C., O'Brien J. (2021), [When it pays to follow the crowd: strategy conformity and CTA
  performance](https://doi.org/10.1002/fut.22199), Journal of Futures Markets 41(6), 875-894.
- Boos D., Grob L. (2023), [Tracking speculative trading](https://doi.org/10.1016/j.finmar.2022.100774), Journal of
  Financial Markets 64, 100774.
- Bornholdt S. (2001), [Expectation bubbles in a spin model of markets: intermittency from frustration across
  scales](https://doi.org/10.1142/S0129183101001845), International Journal of Modern Physics C 12(5), 667-674.
- Brown G. W., Howard P., Lundblad C. T. (2022), [Crowded trades and tail risk](https://doi.org/10.1093/rfs/hhab107),
  Review of Financial Studies 35(7), 3231-3271.
- Campajola C., Lillo F., Tantari D. (2020), [Unveiling the relation between herding and liquidity with trader lead-lag
  networks](https://doi.org/10.1080/14697688.2020.1763442), Quantitative Finance 20(11), 1765-1778.
- Fama E. F., MacBeth J. D. (1973), [Risk, return, and equilibrium: empirical tests](https://doi.org/10.1086/260061),
  Journal of Political Economy 81(3), 607-636.
- Kaizoji T. (2000), [Speculative bubbles and crashes in stock markets: an interacting-agent model of speculative
  activity](https://doi.org/10.1016/S0378-4371%2800%2900388-5), Physica A 287(3-4), 493-506.
- Kang W., Rouwenhorst K. G., Tang K. (2020), [A tale of two premiums: the role of hedgers and speculators in commodity
  futures markets](https://doi.org/10.1111/jofi.12845), Journal of Finance 75(1), 377-417.
- Kang W., Rouwenhorst K. G., Tang K. (2021), [Crowding and factor returns](https://doi.org/10.2139/ssrn.3803954), SSRN
  working paper.
- Kathiravelu A. (2026), [Does Kuramoto synchronization predict crowding unwinds? A pre-registered test on futures
  positioning](https://doi.org/10.2139/ssrn.6378278), SSRN preprint.
- Maréchal L. (2023), [A tale of two premiums revisited](https://doi.org/10.1002/fut.22396), Journal of Futures Markets
  43(5), 580-614.
- McLean R. D., Pontiff J. (2016), [Does academic research destroy stock return
  predictability?](https://doi.org/10.1111/jofi.12365), Journal of Finance 71(1), 5-32.
- Newey W. K., West K. D. (1987), [A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent
  covariance matrix](https://doi.org/10.2307/1913610), Econometrica 55(3), 703-708.
- Nguyen H. C., Zecchina R., Berg J. (2017), [Inverse statistical problems: from the inverse Ising problem to data
  science](https://doi.org/10.1080/00018732.2017.1341604), Advances in Physics 66(3), 197-261.
- Sornette D. (2014), [Physics and financial economics (1776-2014): puzzles, Ising and agent-based
  models](https://doi.org/10.1088/0034-4885/77/6/062001), Reports on Progress in Physics 77(6), 062001.
- Uhl B. (2025), [Speculators and time series momentum in commodity futures markets](https://doi.org/10.1002/rfe.1228),
  Review of Financial Economics 43(2), 213-230.
