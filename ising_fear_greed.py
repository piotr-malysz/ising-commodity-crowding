import math
import sys
import time
import warnings
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
from numba import njit, prange

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

TICKERS     = ["SPY", "HYG", "LQD", "TLT", "^VIX", "IWM"]
START_DATE  = "2008-01-01"
END_DATE    = None
WARMUP_DAYS = 400

FIRST_TEST_YEAR    = 2013
TRAIN_WINDOW_YEARS = None
FWD_DAYS           = 21
ZOOM_DAYS          = 252

NORM_WIN    = 63
STRESS_WIN  = 126
VIX_MOM_WIN = 21
LAMBDA_L1   = 0.03
LINK_THRESH = 0.05
DE_MAXITER  = 300
DE_POPSIZE  = 15

OUT_PNG   = "ising_fear_greed.png"
SHOW_PLOT = True

INDICATOR_NAMES = ["SPY_Mom", "Credit", "SafeHaven", "VIX", "Size", "VIX_Mom", "Volume"]
N_INDICATORS    = len(INDICATOR_NAMES)
N_W             = N_INDICATORS * (N_INDICATORS - 1) // 2
N_PARAMS        = N_W + 1
PAIRS           = [(i, j) for i in range(N_INDICATORS) for j in range(i + 1, N_INDICATORS)]
BOUNDS          = [(-1.5, 1.5)] * N_W + [(0.0, 3.0)]

THRESH_BULL  =  0.30
THRESH_BEAR  = -0.30
THRESH_CRASH = -0.50
REGIMES      = [("BULL", "█"), ("NEUTRAL", "▒"), ("BEAR", "░"), ("CRASH", "■")]


class DataError(RuntimeError):
    pass


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    spins: np.ndarray
    stress: np.ndarray
    spy_prices: pd.Series
    years: np.ndarray


def download_data(tickers=TICKERS, start=START_DATE, end=END_DATE, warmup_days=WARMUP_DAYS) -> pd.DataFrame:
    import yfinance as yf

    fetch_start = (pd.Timestamp(start) - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
    print(f"[INFO] Downloading time series {fetch_start} – {end or 'today'} "
          f"(analysis from {start})...", flush=True)
    try:
        data = yf.download(tickers, start=fetch_start, end=end, progress=False, auto_adjust=True)
    except Exception as exc:
        raise DataError(f"Download failed: {exc}") from exc
    if data is None or data.empty:
        raise DataError("Empty data frame. Check the input parameters.")
    if end is None:
        data = data[data.index.normalize() < pd.Timestamp.today().normalize()]
    return data


def rolling_zscore(x, window: int):
    return (x - x.rolling(window).mean()) / (x.rolling(window).std() + 1e-8)


def build_panel(data: pd.DataFrame, start=START_DATE, first_test_year=FIRST_TEST_YEAR) -> Panel:
    """Spins (tanh of trailing z-scores of the seven indicators) and the liquidity-stress field.

    `data` has yfinance's (field, ticker) column layout. Every value in row t uses data up to t only.
    """
    data = data[data["Close"]["SPY"].notna()]
    closes = data["Close"].reindex(columns=TICKERS).ffill()
    missing = [t for t in TICKERS if closes[t].isna().all()]
    if missing:
        raise DataError(f"No data for: {missing}")

    spy_close  = closes["SPY"]
    spy_high   = data["High"]["SPY"].ffill()
    spy_low    = data["Low"]["SPY"].ffill()
    spy_volume = data["Volume"]["SPY"].ffill()

    spy_vol_norm     = spy_volume / spy_volume.rolling(NORM_WIN).mean()
    spy_spread       = (spy_high - spy_low) / spy_close
    liquidity_stress = (spy_vol_norm * spy_spread).rolling(5).mean()

    raw = pd.DataFrame({
        "SPY_Mom":   spy_close / spy_close.rolling(NORM_WIN).mean(),
        "Credit":    closes["HYG"] / closes["LQD"],
        "SafeHaven": -(closes["TLT"] / spy_close),
        "VIX":       -closes["^VIX"],
        "Size":      closes["IWM"] / spy_close,
        "VIX_Mom":   -(closes["^VIX"] / closes["^VIX"].rolling(VIX_MOM_WIN).mean()),
        "Volume":    -spy_vol_norm,
    })[INDICATOR_NAMES]

    spins_df = np.tanh(rolling_zscore(raw, NORM_WIN))
    stress_s = rolling_zscore(liquidity_stress, STRESS_WIN).clip(lower=0, upper=5)

    panel = pd.concat(
        [spins_df, stress_s.rename("STRESS"), spy_close.rename("SPY_PRICE")], axis=1
    ).dropna().loc[start:]

    dates = panel.index
    years = np.asarray(dates.year)
    test_years = [y for y in set(years) if y >= first_test_year]
    if not test_years or (years < first_test_year).sum() < 2 * NORM_WIN:
        raise DataError(f"Not enough data before {first_test_year} or no test years. "
                        f"Adjust FIRST_TEST_YEAR / START_DATE.")
    return Panel(
        dates=dates,
        spins=np.ascontiguousarray(panel[INDICATOR_NAMES].to_numpy(dtype=np.float64)),
        stress=np.ascontiguousarray(panel["STRESS"].to_numpy(dtype=np.float64)),
        spy_prices=panel["SPY_PRICE"],
        years=years,
    )


@njit(cache=True)
def unpack_couplings(params: np.ndarray, n: int) -> np.ndarray:
    W = np.zeros((n, n))
    p = 0
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = params[p]
            W[j, i] = params[p]
            p += 1
    return W


@njit(cache=True)
def mean_field_mse(params: np.ndarray, spins: np.ndarray, stress: np.ndarray) -> float:
    T, N = spins.shape
    W = unpack_couplings(params, N)
    gamma = params[params.shape[0] - 1]
    sse = 0.0
    for t in range(T):
        for i in range(N):
            h = -gamma * stress[t]
            for j in range(N):
                h += W[i, j] * spins[t, j]
            d = spins[t, i] - math.tanh(h)
            sse += d * d
    return sse / (T * N)


@njit(cache=True)
def network_loss(params: np.ndarray, spins: np.ndarray,
                 stress: np.ndarray, lambda_l1: float) -> float:
    n_w = params.shape[0] - 1
    l1 = 0.0
    for k in range(n_w):
        l1 += abs(params[k])
    return mean_field_mse(params, spins, stress) + lambda_l1 * l1


@njit(parallel=True, cache=True)
def network_loss_batch(population: np.ndarray, spins: np.ndarray,
                       stress: np.ndarray, lambda_l1: float) -> np.ndarray:
    S = population.shape[0]
    out = np.empty(S)
    for k in prange(S):
        out[k] = network_loss(population[k], spins, stress, lambda_l1)
    return out


def de_objective(x, spins, stress, lambda_l1):
    if x.ndim == 1:
        return network_loss(np.ascontiguousarray(x, dtype=np.float64), spins, stress, lambda_l1)
    return network_loss_batch(np.ascontiguousarray(x.T), spins, stress, lambda_l1)


def fit_ising(spins_tr: np.ndarray, stress_tr: np.ndarray, x0=None,
              maxiter: int = DE_MAXITER, popsize: int = DE_POPSIZE):
    return opt.differential_evolution(
        de_objective,
        bounds=BOUNDS,
        args=(np.ascontiguousarray(spins_tr), np.ascontiguousarray(stress_tr), LAMBDA_L1),
        seed=42,
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-5,
        polish=True,
        vectorized=True,
        updating="deferred",
        x0=x0,
    )


def ising_magnetization(params, s, st):
    W = unpack_couplings(params, s.shape[1])
    return np.tanh(s @ W - params[N_W] * st[:, None])


def r2_vs_null(s, m):
    return 1.0 - np.mean((s - m) ** 2) / np.mean(s ** 2)


def window_label(train_window_years=TRAIN_WINDOW_YEARS) -> str:
    return ("expanding window" if train_window_years is None
            else f"rolling {train_window_years}-year window")


def walk_forward(panel: Panel, first_test_year=FIRST_TEST_YEAR, train_window_years=TRAIN_WINDOW_YEARS,
                 maxiter: int = DE_MAXITER, popsize: int = DE_POPSIZE, verbose: bool = True):
    """Yearly refits: the model for year Y is fitted only on dates before January 1 of Y.

    Returns the model magnetization per indicator (in-sample for the years before the first test year)
    and one row of diagnostics per refit.
    """
    dates, spins, stress, years = panel.dates, panel.spins, panel.stress, panel.years
    test_years = sorted(y for y in set(years) if y >= first_test_year)
    if verbose:
        print(f"\n[WALK-FORWARD] Yearly re-estimation ({window_label(train_window_years)}), "
              f"out-of-sample test {test_years[0]}–{test_years[-1]}:\n", flush=True)
        print("  Year | Train (days) | R² train | R² test |   γ    | λ_max |  Links  |  Time")
        print("  -----+--------------+----------+---------+--------+-------+---------+-------")

    m_model = np.full_like(spins, np.nan)
    refits  = []
    prev_x  = None

    for Y in test_years:
        y_start = pd.Timestamp(f"{Y}-01-01")
        train = np.asarray(dates < y_start)
        if train_window_years is not None:
            train &= np.asarray(dates >= pd.Timestamp(f"{Y - train_window_years}-01-01"))
        test = years == Y

        t0  = time.perf_counter()
        res = fit_ising(spins[train], stress[train], x0=prev_x, maxiter=maxiter, popsize=popsize)
        p   = res.x
        prev_x = p

        if Y == test_years[0]:
            ins = np.asarray(dates < y_start)
            m_model[ins] = ising_magnetization(p, spins[ins], stress[ins])
        m_model[test] = ising_magnetization(p, spins[test], stress[test])

        W = unpack_couplings(p, N_INDICATORS)
        row = dict(
            year=Y, params=p, n_train=int(train.sum()),
            r2_train=r2_vs_null(spins[train], ising_magnetization(p, spins[train], stress[train])),
            r2_test=r2_vs_null(spins[test], m_model[test]),
            gamma=p[N_W], lam=float(np.linalg.eigvalsh(W).max()),
            links=int((np.abs(p[:N_W]) > LINK_THRESH).sum()),
        )
        refits.append(row)
        if verbose:
            print(f"  {Y} | {row['n_train']:^12d} | {row['r2_train']:^8.3f} | {row['r2_test']:^7.3f} | "
                  f"{row['gamma']:.4f} | {row['lam']:^5.2f} | {row['links']:>3d}/{N_W:<3d} | "
                  f"{time.perf_counter() - t0:4.1f}s", flush=True)
    return m_model, refits, test_years


def assign_regime(m: float) -> str:
    if m > THRESH_BULL:  return "BULL"
    if m > THRESH_BEAR:  return "NEUTRAL"
    if m > THRESH_CRASH: return "BEAR"
    return "CRASH"


def forward_returns(prices: pd.Series, days: int = FWD_DAYS) -> np.ndarray:
    return (prices.shift(-days) / prices - 1.0).to_numpy()


def ols_newey_west(y: np.ndarray, X: np.ndarray, lags: int):
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    Xu = X * (y - X @ beta)[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        G = Xu[L:].T @ Xu[:-L]
        S += (1.0 - L / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return beta, beta / se


def regime_report(regimes: np.ndarray, fwd_ret: np.ndarray, mask: np.ndarray, title: str) -> None:
    has_fwd = ~np.isnan(fwd_ret)
    ok = mask & has_fwd
    y_all = fwd_ret[ok]
    print(f"\n[INFO] {title}:")
    print(f"  {'Regime':<8}   {'Days':>4}  {'Share':>7} | mean {FWD_DAYS}d ret | "
          f"vs other days (Newey-West t)")
    for label, color_char in REGIMES:
        n   = int((regimes[mask] == label).sum())
        pct = 100 * n / mask.sum()
        bar = color_char * int(pct / 2)
        d   = (regimes[ok] == label).astype(float)
        if d.sum() < FWD_DAYS or d.sum() == len(d):
            print(f"  {label:<8}: {n:4d}  ({pct:5.1f}%) |      n/a      |  "
                  f"too few observations   {bar}")
            continue
        beta, t = ols_newey_west(y_all, np.column_stack([np.ones_like(d), d]), FWD_DAYS)
        mean_r = beta[0] + beta[1]
        print(f"  {label:<8}: {n:4d}  ({pct:5.1f}%) |    {100 * mean_r:+6.2f}%    | "
              f"{100 * beta[1]:+6.2f} pp (t = {t[1]:+5.2f})   {bar}")
    print(f"  {'TOTAL':<8}: {mask.sum():4d}  (100.0%) |    {100 * y_all.mean():+6.2f}%")


def predictive_test(signal: np.ndarray, fwd_ret: np.ndarray, mask: np.ndarray, label: str):
    ok = mask & ~np.isnan(fwd_ret)
    x = signal[ok]
    x = (x - x.mean()) / x.std()
    beta, t = ols_newey_west(fwd_ret[ok], np.column_stack([np.ones_like(x), x]), FWD_DAYS)
    print(f"  {label:<32}: {100 * beta[1]:+.3f} pp of {FWD_DAYS}d return per +1σ of signal "
          f"(t = {t[1]:+.2f})")
    return beta[1], t[1]


def print_couplings(refits) -> None:
    P_hist      = np.array([r["params"][:N_W] for r in refits])
    active_frac = (np.abs(P_hist) > LINK_THRESH).mean(axis=0)
    mean_w      = P_hist.mean(axis=0)

    print(f"\n[RESULTS] Stable couplings (active, |W| > {LINK_THRESH}, in ≥ 50% of "
          f"{len(refits)} refits):\n")
    for k in np.argsort(-np.abs(mean_w)):
        if active_frac[k] < 0.5:
            continue
        i, j = PAIRS[k]
        rel_type = "Ferro (+)" if mean_w[k] > 0 else "Antiferro (−)"
        print(f"  {INDICATOR_NAMES[i]:>12} ↔ {INDICATOR_NAMES[j]:<12}: "
              f"mean W = {mean_w[k]:+.3f}  [range {P_hist[:, k].min():+.3f} … "
              f"{P_hist[:, k].max():+.3f}]  active {100 * active_frac[k]:3.0f}%  {rel_type}")

    last = refits[-1]
    phase = ("ordered (λ_max > 1: self-sustaining herding regimes possible)"
             if last["lam"] > 1 else
             "disordered (λ_max < 1: sentiment decays without external forcing)")
    lam_all = [r["lam"] for r in refits]
    print(f"\n[INFO] Latest model ({last['year']}): γ = {last['gamma']:.4f} | "
          f"λ_max = {last['lam']:.3f} → phase: {phase}")
    print(f"[INFO] λ_max across refits: {min(lam_all):.2f} … {max(lam_all):.2f}")


def plot_results(panel: Panel, fear_greed, magnetization, regimes, oos, refits, r2_ins, r2_oos,
                 path=OUT_PNG, show=SHOW_PLOT) -> None:
    dates, stress, spy_prices = panel.dates, panel.stress, panel.spy_prices
    fear_greed_100 = 50.0 * (1.0 + fear_greed)
    last = refits[-1]

    plt.style.use("ggplot")
    fig, axes = plt.subplots(4, 1, figsize=(16, 16),
                             gridspec_kw={"height_ratios": [1, 1, 1.3, 1]})
    for ax in axes[1:3]:
        ax.sharex(axes[0])
    for ax in axes[:2]:
        ax.tick_params(labelbottom=False)

    fig.suptitle(
        f"Ising Model: Fear & Greed Index — walk-forward validation ({window_label()})\n"
        f"R² in-sample = {r2_ins:.3f} | R² out-of-sample = {r2_oos:.3f} | "
        f"Refits: {len(refits)} | Latest model: γ = {last['gamma']:.3f}, "
        f"λ_max = {last['lam']:.2f}, couplings {last['links']}/{N_W}",
        fontsize=12, fontweight="bold", y=0.99,
    )

    oos_start = dates[oos][0]
    for ax in axes[:3]:
        ax.axvspan(dates[0], oos_start, color="#6A5ACD", alpha=0.08, zorder=0,
                   label="In-sample (initial training)" if ax is axes[2] else None)
        ax.axvline(oos_start, color="#6A5ACD", linestyle="--", linewidth=1.0)

    ax1 = axes[0]
    ax1.plot(dates, spy_prices.values, color="#4682B4", linewidth=1.0, label="SPY Close (USD)")
    ax1.set_yscale("log")
    ax1.set_title("S&P 500 (SPY) — Price (log scale)", fontsize=10)
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", fontsize=9)

    ax2 = axes[1]
    ax2.plot(dates, stress, color="#D2691E", linewidth=0.8, label="Normalized liquidity shock")
    ax2.fill_between(dates, stress, 0, color="#D2691E", alpha=0.3)
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.7)
    ax2.set_title("External field: SPY volume × daily range", fontsize=10)
    ax2.set_ylabel("Standard deviations (σ)")
    ax2.legend(loc="upper left", fontsize=9)

    ax3 = axes[2]
    ax3.plot(dates, magnetization, color="gray", linewidth=0.5, alpha=0.5,
             label="Raw magnetization (spin average)", zorder=2)
    ax3.plot(dates, fear_greed, color="#1A6B3A", linewidth=0.9,
             label="Fear & Greed (Ising model)", zorder=3)

    thresh_cfg = [
        (THRESH_BULL,  f"Greed / Bull ({THRESH_BULL:+.2f})",          "#228B22", ":"),
        (THRESH_BEAR,  f"Fear / Bear ({THRESH_BEAR:+.2f})",           "#FF8C00", ":"),
        (THRESH_CRASH, f"Extreme fear / Crash ({THRESH_CRASH:+.2f})", "#B22222", ":"),
        (0,            "Equilibrium (0.00)",                          "gray",    "--"),
    ]
    for thresh, label, col, ls in thresh_cfg:
        ax3.axhline(thresh, color=col, linestyle=ls, linewidth=1.2, label=label, alpha=0.85)

    ax3.fill_between(dates, fear_greed, THRESH_CRASH, where=(fear_greed < THRESH_CRASH),
                     color="#B22222", alpha=0.40, label="Crash zone", zorder=2)
    ax3.fill_between(dates, fear_greed, THRESH_BULL, where=(fear_greed > THRESH_BULL),
                     color="#228B22", alpha=0.20, label="Greed zone", zorder=2)

    ax3.set_title("Mean-field magnetization = Fear & Greed Index (full history)", fontsize=10)
    ax3.set_ylabel("Magnetization M")
    ax3.set_ylim([-1.05, 1.05])
    sec = ax3.secondary_yaxis("right", functions=(lambda m: 50 * (1 + m), lambda f: f / 50 - 1))
    sec.set_ylabel("Fear & Greed (0–100)")

    ax4 = axes[3]
    zd, zf = dates[-ZOOM_DAYS:], fear_greed_100[-ZOOM_DAYS:]
    ax4.plot(zd, zf, color="#1A6B3A", linewidth=1.4, zorder=3)
    for thresh, _, col, ls in thresh_cfg:
        ax4.axhline(50 * (1 + thresh), color=col, linestyle=ls, linewidth=1.2, alpha=0.85)
    ax4.fill_between(zd, zf, 50 * (1 + THRESH_CRASH), where=(zf < 50 * (1 + THRESH_CRASH)),
                     color="#B22222", alpha=0.40, zorder=2)
    ax4.fill_between(zd, zf, 50 * (1 + THRESH_BULL), where=(zf > 50 * (1 + THRESH_BULL)),
                     color="#228B22", alpha=0.20, zorder=2)
    ax4.annotate(f"{zf[-1]:.0f}/100 ({regimes[-1]})", xy=(zd[-1], zf[-1]),
                 xytext=(-160, 60), textcoords="offset points", fontsize=10, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="black"))
    ax4.set_title(f"Last {ZOOM_DAYS} sessions — Fear & Greed (out-of-sample)", fontsize=10)
    ax4.set_ylabel("Fear & Greed (0–100)")
    ax4.set_xlabel("Date")
    ax4.set_ylim([0, 100])

    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)

    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    plt.savefig(path, dpi=120)
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show(block=True)
    plt.close(fig)


def run(data: pd.DataFrame, plot_path=OUT_PNG, show=SHOW_PLOT, maxiter: int = DE_MAXITER,
        popsize: int = DE_POPSIZE) -> dict:
    panel = build_panel(data)
    dates, spins, years = panel.dates, panel.spins, panel.years
    print(f"[INFO] Processed {len(dates)} observations "
          f"({dates[0].date()} – {dates[-1].date()}).", flush=True)

    m_model, refits, test_years = walk_forward(panel, maxiter=maxiter, popsize=popsize)

    oos = years >= test_years[0]
    ins = ~oos
    r2_oos = r2_vs_null(spins[oos], m_model[oos])
    r2_ins = r2_vs_null(spins[ins], m_model[ins])
    print(f"\n[OPT] R² in-sample ({dates[ins][0].year}–{dates[ins][-1].year}): {r2_ins:.3f} | "
          f"R² out-of-sample ({test_years[0]}–{test_years[-1]}): {r2_oos:.3f}")

    print_couplings(refits)

    fear_greed    = m_model.mean(axis=1)
    magnetization = spins.mean(axis=1)
    regimes = np.array([assign_regime(m) for m in fear_greed])
    fwd_ret = forward_returns(panel.spy_prices)

    regime_report(regimes, fwd_ret, ins, f"Regimes — in-sample ({dates[ins][0].year}–{dates[ins][-1].year})")
    regime_report(regimes, fwd_ret, oos, f"Regimes — out-of-sample ({test_years[0]}–{test_years[-1]})")

    print("\n[INFO] Out-of-sample predictive power (|t| > 2 ≈ significant at 5%; "
          "negative sign = contrarian signal):")
    slope, t_stat = predictive_test(fear_greed, fwd_ret, oos, "Fear & Greed (Ising model)")
    predictive_test(magnetization, fwd_ret, oos, "Raw spin average (naive model)")

    print(f"\n[INFO] Latest reading ({dates[-1].date()}): Fear & Greed = "
          f"{50.0 * (1.0 + fear_greed[-1]):.1f}/100 → {regimes[-1]}  "
          f"(model trained through {refits[-1]['year'] - 1}-12-31)")

    if plot_path is not None:
        plot_results(panel, fear_greed, magnetization, regimes, oos, refits, r2_ins, r2_oos,
                     path=plot_path, show=show)
    return dict(panel=panel, m_model=m_model, refits=refits, fear_greed=fear_greed, regimes=regimes,
                r2_ins=r2_ins, r2_oos=r2_oos, slope=slope, t_stat=t_stat)


def main() -> int:
    try:
        run(download_data())
    except DataError as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
