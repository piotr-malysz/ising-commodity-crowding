# ising-fear-greed

Can a fear and greed index for US equities, built as a mean-field Ising model of cross-asset sentiment, predict SPY
returns better than the VIX?

**Answer: weakly at best.** The index is a contrarian signal, with lower returns after greed and higher after fear,
and its point estimates beat the VIX and a plain average of the same indicators. But its significance is borderline
and does not survive the robustness checks, so the result is indicative, not conclusive.

## Key results

Walk-forward out of sample 2013-2026 (14 yearly refits on data from 2008), `base` set of seven spins, 21-day SPY
returns per +1σ of the signal, Newey-West t.

| Signal | 21-day SPY return per +1σ | t |
|---|---|---|
| Fear & Greed (Ising model) | **-0.52 pp** | -1.96 |
| Raw spin average | -0.35 pp | -1.36 |
| VIX alone | -0.34 pp | -1.43 |
| VIX term structure alone | -0.22 pp | -0.92 |
| Ising index, controlling for the VIX | -0.75 pp | -1.90 (-1.09 with the `extended` spins) |

On non-overlapping 21-day returns the Ising index's median t is about -1.5, and its range over the 21 possible start
days includes zero (-2.6 to +0.2). Mean 21-day return rises from +0.60 % in the BULL regime to +2.25 % in CRASH. The largest eigenvalue of the coupling
matrix stays below 1 in every refit, so sentiment extremes come from outside shocks, not self-sustaining herding.

## How it was done

- **Spins:** seven cross-asset indicators (SPY trend, credit HYG/LQD, Treasuries vs equities, VIX level and momentum,
  small caps, volume), each the tanh of a causal 63-day z-score; a liquidity shock acts as the external field.
- **Model:** sparse symmetric couplings and the field strength fitted to mean-field self-consistency with an L1
  penalty (differential evolution in Numba); the index is the network's magnetization on a 0-100 scale.
- **Validation:** refitted each year on an expanding window, with Newey-West, Hansen-Hodrick and non-overlapping
  regressions, against the VIX, the VIX term structure and the raw spin average.

## More

- [DETAILS.md](DETAILS.md): spin definitions, the Hamiltonian, regimes, both spin sets, all options, literature and
  references

## Quick start

```bash
pip install -r requirements.txt
python ising_fear_greed.py                     # 14 yearly fits, diagnostics and chart, about 2 min on 8 cores
python ising_fear_greed.py --spins extended --no-plot
pytest
```

## Data and licence

Prices come from Yahoo Finance once and are stored in `data/` (ignored by git) with their SHA-256 printed, so reruns
see the same prices; `--refresh` downloads them again. A research model, not investment advice: results ignore
transaction costs. Code: MIT.
