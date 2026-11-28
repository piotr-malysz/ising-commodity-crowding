# Ising Fear & Greed Index

A market sentiment index for the US equity market built as a mean-field Ising model.
Seven cross-asset sentiment indicators act as spins, their interactions are estimated as a sparse
coupling matrix, and a liquidity shock acts as an external magnetic field. The index is the
mean-field magnetization of the network, validated walk-forward from 2013 onward.

![Ising Fear & Greed Index](ising_fear_greed.png)

## Model

| Spin | Definition | Positive value means |
|---|---|---|
| `SPY_Mom` | SPY / 63-day moving average | price above trend |
| `Credit` | HYG / LQD | high yield outperforming investment grade |
| `SafeHaven` | −(TLT / SPY) | equities outperforming Treasuries |
| `VIX` | −VIX | low implied volatility |
| `Size` | IWM / SPY | small caps outperforming |
| `VIX_Mom` | −(VIX / 21-day moving average of VIX) | VIX falling |
| `Volume` | −(SPY volume / 63-day average) | calm trading |

Each indicator is turned into a spin `s_i(t) = tanh(z_i(t))`, where `z_i` is a causal 63-day rolling z-score.
The external field is a liquidity shock: the 5-day average of normalized SPY volume × daily range,
z-scored over 126 days and clipped to `[0, 5]`.

```
Hamiltonian:      H(s) = −Σ_{i<j} W_ij s_i s_j + γ · stress(t) · Σ_i s_i
Mean field:       m_i(t) = tanh( Σ_j W_ij s_j(t) − γ · stress(t) )
Fear & Greed:     M(t) = mean_i m_i(t) ∈ (−1, 1)  →  0–100 scale: 50 · (1 + M)
```

`W` (21 symmetric couplings, zero diagonal) and `γ` are fitted by minimizing the mean-field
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
  (HAC) standard errors.
- **Baseline:** the Ising index is compared with the naive average of the seven spins.

## Results

Data: 2008-01-02 to 2026-11-25.

| Metric | Value |
|---|---|
| R² in-sample (2008–2012) | 0.483 |
| R² out-of-sample (2013–2026) | 0.425 |
| λ_max(W) across 14 refits | 0.72–0.79 (always below 1: disordered phase) |
| Out-of-sample slope, Ising index → 21d return | −0.52 pp per +1σ (t = −1.96) |
| Out-of-sample slope, naive spin average → 21d return | −0.35 pp per +1σ (t = −1.36) |

Out-of-sample mean 21-day SPY return by regime (2013–2026):

| Regime | Days | Mean return | vs other days |
|---|---|---|---|
| BULL | 775 | +0.61% | −0.78 pp (t = −1.96) |
| NEUTRAL | 2161 | +1.22% | +0.01 pp (t = +0.04) |
| BEAR | 326 | +1.92% | +0.78 pp (t = +1.41) |
| CRASH | 235 | +2.25% | +1.11 pp (t = +1.05) |

Six couplings are active in all 14 refits, the strongest being Credit ↔ SafeHaven (+0.62) and
SPY_Mom ↔ VIX (+0.43). The index behaves as a weak contrarian signal, and the coupling network
adds predictive power over the naive average. Significance is borderline at the 5% level and the
relationship did not hold during 2008–2012.

## Usage

```bash
pip install -r requirements.txt        # or requirements-lock.txt for the exact tested versions
python ising_fear_greed.py
```

A full run downloads data from Yahoo Finance, performs 14 yearly fits (about 2 minutes on 8 cores),
prints the diagnostics and saves `ising_fear_greed.png`.

Main settings at the top of `ising_fear_greed.py`:

| Setting | Default | Meaning |
|---|---|---|
| `START_DATE` / `END_DATE` | `2008-01-01` / `None` | analysis range; `None` means the last completed session |
| `FIRST_TEST_YEAR` | `2013` | first out-of-sample year |
| `TRAIN_WINDOW_YEARS` | `None` | `None` = expanding window, a number = rolling window in years |
| `LAMBDA_L1` | `0.03` | L1 penalty on couplings |
| `FWD_DAYS` | `21` | forward return horizon used for evaluation |
| `SHOW_PLOT` | `True` | open the chart window after saving it (skipped on non-interactive backends) |

From Python, `run(data)` takes a frame in yfinance's `(field, ticker)` layout and returns the panel, the
fitted refits and the index, so the model can be used without downloading:

```python
import ising_fear_greed as ifg
result = ifg.run(ifg.download_data(), plot_path=None)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline on a synthetic market: they check that the spins use past data only, the loss
against a NumPy reference, the Newey-West errors, the walk-forward training windows and a full run.

## Disclaimer

This is a research model, not investment advice. Results ignore transaction costs and depend on
the sample period.
