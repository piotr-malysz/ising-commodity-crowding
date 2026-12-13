# ising-fear-greed: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Model](#model) · [Validation](#validation) · [Results](#results) · [Related literature](#related-literature) · [Usage](#usage) · [References](#references) · [Disclaimer](#disclaimer)

A market sentiment index for the US equity market built as a mean-field Ising model.
Cross-asset sentiment indicators act as spins, their interactions are estimated as a sparse
coupling matrix, and a liquidity shock acts as an external magnetic field. The index is the
mean-field magnetization of the network, validated walk-forward from 2013 onward and
benchmarked against the VIX.

![Ising Fear & Greed Index](ising_fear_greed.png)

## Model

| Spin | Definition | Positive value means | Set |
|---|---|---|---|
| `SPY_Mom` | SPY / 63-day moving average | price above trend | base |
| `Credit` | HYG / LQD | high yield outperforming investment grade | base |
| `SafeHaven` | −(TLT / SPY) | equities outperforming Treasuries | base |
| `VIX` | −VIX | low implied volatility | base |
| `Size` | IWM / SPY | small caps outperforming | base |
| `VIX_Mom` | −(VIX / 21-day moving average of VIX) | VIX falling | base |
| `Volume` | −(SPY volume / 63-day average) | calm trading | base |
| `TermStructure` | −(VIX / VIX3M) | VIX curve in contango (no panic) | extended |
| `Breadth` | RSP / SPY | equal-weight index outperforming (broad rally) | extended |
| `Gold` | −(GLD / SPY) | equities outperforming gold | extended |

The `extended` set adds the last three spins to the seven `base` spins. They were chosen
up front for economic reasons, not by searching for the best-performing combination.

Each indicator is turned into a spin `s_i(t) = tanh(z_i(t))`, where `z_i` is a causal 63-day rolling z-score.
The external field is a liquidity shock: the 5-day average of normalized SPY volume × daily range,
z-scored over 126 days and clipped to `[0, 5]`.

```
Hamiltonian:      H(s) = −Σ_{i<j} W_ij s_i s_j + γ · stress(t) · Σ_i s_i
Mean field:       m_i(t) = tanh( Σ_j W_ij s_j(t) − γ · stress(t) )
Fear & Greed:     M(t) = mean_i m_i(t) ∈ (−1, 1)  →  0–100 scale: 50 · (1 + M)
```

`W` (symmetric couplings with a zero diagonal: 21 for `base`, 45 for `extended`) and `γ` are fitted by minimizing the mean-field
self-consistency error `mean (s_i − m_i)²` plus an L1 penalty on `W`, using differential evolution
with population evaluation parallelized in Numba.

| Regime | Condition on M | 0–100 scale |
|---|---|---|
| BULL | M > 0.30 | > 65 |
| NEUTRAL | −0.30 < M ≤ 0.30 | 35–65 |
| BEAR | −0.50 < M ≤ −0.30 | 25–35 |
| CRASH | M ≤ −0.50 | ≤ 25 |

## Validation

- **Walk-forward:** for every year from 2013 on, the model is fitted only on data before
  January 1 of that year (expanding window) and applied unchanged to that year. 2008–2012 is the
  initial in-sample training period.
- **No look-ahead in features:** all indicators use trailing windows only.
- **Statistics:** 21-day forward SPY returns overlap, so all t-statistics use Newey-West
  (HAC) standard errors. Because Newey-West with 21 lags tends to understate the error of overlapping
  returns, the predictive tests also report Hansen-Hodrick errors (equal weights up to lag 20) and a
  regression on non-overlapping returns (every 21st day, median and range over the 21 possible start days,
  about 160 observations).
- **Baselines:** the Ising index is compared with the naive average of the spins, the VIX alone
  (inverted VIX z-score) and the VIX term structure alone (VIX / VIX3M).
- **Incremental value:** a joint regression of forward returns on the Ising index and the VIX
  signal shows whether the index carries information beyond the VIX, and a joint regression on the
  Ising index and the raw spin average shows whether the coupling model adds anything to a plain average.

## Results

Data: 2008-01-02 to 2026-11-27. Out-of-sample period: 2013–2026 (14 yearly refits).

### Ising index vs the VIX (`base` set, out-of-sample)

| Signal | 21-day SPY return per +1σ of signal | Newey-West t |
|---|---|---|
| Fear & Greed (Ising model) | −0.52 pp | −1.96 |
| Raw spin average | −0.35 pp | −1.36 |
| VIX alone | −0.34 pp | −1.43 |
| VIX term structure alone | −0.22 pp | −0.92 |

In a joint regression (the two signals correlate at 0.83), the Ising index keeps its point estimate
(−0.75 pp, t = −1.90) while the VIX coefficient becomes insignificant (+0.28 pp, t = +0.81). That is
suggestive, not evidence that the index adds to the VIX: the t-statistic is below 2, it falls to −1.09 with
the `extended` spins, and on non-overlapping 21-day returns the median t of the Ising index is about −1.5,
with a range over the 21 possible start days that includes zero (−2.6 to +0.2, run of December 2026).

### Spin sets

| | `base` (7 spins) | `extended` (10 spins) |
|---|---|---|
| R² in-sample (2008–2012) | 0.483 | 0.499 |
| R² out-of-sample (2013–2026) | 0.425 | 0.446 |
| λ_max(W) across refits | 0.72–0.79 | 0.67–0.72 |
| Active couplings, latest model | 6 / 21 | 11 / 45 |
| Ising index → 21d return | −0.52 pp per +1σ (t = −1.96) | −0.43 pp per +1σ (t = −1.53) |
| Ising index, controlling for VIX | t = −1.90 | t = −1.09 |
| Run time on 8 cores | about 2 min | about 7 min |

The R² values measure the fit to different sets of spins, so they are not directly comparable.
The extended spins form clear new couplings (Size ↔ Breadth +0.47, VIX ↔ TermStructure +0.42,
SafeHaven ↔ Gold +0.29) and improve the fit, but they weaken the predictive signal. `base` therefore
stays the default.

### Regimes (`base` set, out-of-sample)

| Regime | Days | Mean 21-day return | vs other days |
|---|---|---|---|
| BULL | 778 | +0.60% | −0.79 pp (t = −1.97) |
| NEUTRAL | 2156 | +1.21% | +0.01 pp (t = +0.03) |
| BEAR | 328 | +1.94% | +0.80 pp (t = +1.45) |
| CRASH | 236 | +2.25% | +1.11 pp (t = +1.05) |

Six couplings are active in all 14 refits, the strongest being Credit ↔ SafeHaven (+0.62) and
SPY_Mom ↔ VIX (+0.43). λ_max stays below 1 in every refit, so sentiment extremes are driven by
external shocks rather than self-sustaining herding.

### Interpretation

The index behaves as a weak contrarian signal: forward returns are lower after greed and higher
after fear, as the sentiment literature predicts (Baker and Wurgler 2006, 2007). Its point estimates are larger
than those of the naive spin average and of the VIX, but its significance is
borderline at the 5% level, several signals were compared on the same period, and the relationship
did not hold during 2008–2012. Treat the results as indicative rather than conclusive. The joint regression on
the Ising index and the raw spin average gives large coefficients of opposite sign (t ≈ −4 and +4) on two signals
that correlate at 0.97; with that much collinearity the split is not informative about whether the couplings
add value.

## Related literature

- **Sentiment and returns.** Baker and Wurgler (2006, 2007) build a sentiment index from market-based proxies and
  find that high sentiment predicts low subsequent returns, the contrarian sign found here. Huang, Jiang, Tu and
  Zhou (2015) show that extracting the component of the proxies that is relevant for returns (partial least
  squares) gives a much stronger predictor than their first principal component; that is the natural benchmark
  for a model that weights cross-asset spins.
- **The VIX as a fear gauge.** Whaley (2000) popularised the VIX as the market's "fear gauge", the baseline used
  here.
- **Ising models of markets.** Kaizoji (2000) and Bornholdt (2001) model speculative markets as interacting spins,
  and Sornette (2014) reviews this line of work. Nguyen, Zecchina and Berg (2017) review the inverse Ising problem,
  estimating couplings from data, which is what the mean-field fit here does.
- **Inference with overlapping returns.** Hansen and Hodrick (1980) and Newey and West (1987) give the standard
  errors used for the 21-day forecasts.

## Usage

```bash
pip install -r requirements.txt
python ising_fear_greed.py
```

```bash
python ising_fear_greed.py --spins extended --no-plot
```

```bash
python ising_fear_greed.py --spins SPY_Mom,Credit,VIX,TermStructure --output custom.png
```

| Option | Default | Meaning |
|---|---|---|
| `--spins` | `base` | spin set (`base`, `extended`) or a comma-separated list of spin names |
| `--output` | `ising_fear_greed.png` | chart file name |
| `--no-plot` | off | print the diagnostics only |
| `--refresh` | off | download prices again instead of using the snapshot in `data/` |

A full run downloads data from Yahoo Finance once (stored in `data/` with its SHA-256 printed, so reruns see the
same prices), performs 14 yearly fits, prints the diagnostics and saves the chart. `pytest` runs the unit tests
and an end-to-end run on simulated prices.

Main settings at the top of `ising_fear_greed.py`:

| Setting | Default | Meaning |
|---|---|---|
| `START_DATE` / `END_DATE` | `2008-01-01` / `None` | analysis range; `None` means the last completed session |
| `FIRST_TEST_YEAR` | `2013` | first out-of-sample year |
| `TRAIN_WINDOW_YEARS` | `None` | `None` = expanding window, a number = rolling window in years |
| `LAMBDA_L1` | `0.03` | L1 penalty on couplings |
| `FWD_DAYS` | `21` | forward return horizon used for evaluation |

## References

- Baker M., Wurgler J. (2006), Investor sentiment and the cross-section of stock returns, Journal of Finance 61(4),
  1645-1680.
- Baker M., Wurgler J. (2007), Investor sentiment in the stock market, Journal of Economic Perspectives 21(2),
  129-151.
- Bornholdt S. (2001), Expectation bubbles in a spin model of markets: intermittency from frustration across
  scales, International Journal of Modern Physics C 12(5), 667-674.
- Hansen L. P., Hodrick R. J. (1980), Forward exchange rates as optimal predictors of future spot rates: an
  econometric analysis, Journal of Political Economy 88(5), 829-853.
- Huang D., Jiang F., Tu J., Zhou G. (2015), Investor sentiment aligned: a powerful predictor of stock returns,
  Review of Financial Studies 28(3), 791-837.
- Kaizoji T. (2000), Speculative bubbles and crashes in stock markets: an interacting-agent model of speculative
  activity, Physica A 287(3-4), 493-506.
- Newey W. K., West K. D. (1987), A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix, Econometrica 55(3), 703-708.
- Nguyen H. C., Zecchina R., Berg J. (2017), Inverse statistical problems: from the inverse Ising problem to data
  science, Advances in Physics 66(3), 197-261.
- Sornette D. (2014), Physics and financial economics (1776-2014): puzzles, Ising and agent-based models, Reports
  on Progress in Physics 77(6), 062001.
- Whaley R. E. (2000), The investor fear gauge, Journal of Portfolio Management 26(3), 12-17.

## Disclaimer

This is a research model, not investment advice. Results ignore transaction costs and depend on
the sample period.
