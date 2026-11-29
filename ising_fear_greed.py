import argparse
import hashlib
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
import yfinance as yf
from numba import njit, prange

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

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

BASE_TICKERS = ["SPY", "^VIX", "^VIX3M"]

SPIN_LIBRARY = {
    "SPY_Mom":       (["SPY"],           lambda c, vn: c["SPY"] / c["SPY"].rolling(NORM_WIN).mean()),
    "Credit":        (["HYG", "LQD"],    lambda c, vn: c["HYG"] / c["LQD"]),
    "SafeHaven":     (["TLT", "SPY"],    lambda c, vn: -(c["TLT"] / c["SPY"])),
    "VIX":           (["^VIX"],          lambda c, vn: -c["^VIX"]),
    "Size":          (["IWM", "SPY"],    lambda c, vn: c["IWM"] / c["SPY"]),
    "VIX_Mom":       (["^VIX"],          lambda c, vn: -(c["^VIX"] / c["^VIX"].rolling(VIX_MOM_WIN).mean())),
    "Volume":        (["SPY"],           lambda c, vn: -vn),
    "TermStructure": (["^VIX", "^VIX3M"], lambda c, vn: -(c["^VIX"] / c["^VIX3M"])),
    "Breadth":       (["RSP", "SPY"],    lambda c, vn: c["RSP"] / c["SPY"]),
    "Gold":          (["GLD", "SPY"],    lambda c, vn: -(c["GLD"] / c["SPY"])),
}

SPIN_SETS = {
    "base":     ["SPY_Mom", "Credit", "SafeHaven", "VIX", "Size", "VIX_Mom", "Volume"],
    "extended": ["SPY_Mom", "Credit", "SafeHaven", "VIX", "Size", "VIX_Mom", "Volume",
                 "TermStructure", "Breadth", "Gold"],
}
DEFAULT_SPIN_SET = "base"

THRESH_BULL  =  0.30
THRESH_BEAR  = -0.30
THRESH_CRASH = -0.50
REGIMES      = [("BULL", "█"), ("NEUTRAL", "▒"), ("BEAR", "░"), ("CRASH", "■")]


DATA_DIR = Path("data")


def load_prices(tickers, start, end, refresh=False):
    """Downloads the panel once and stores it in data/, so reruns use the same prices.

    With END_DATE = None the snapshot is dated by the day it was taken; --refresh downloads again."""
    tag = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    path = DATA_DIR / f"panel_{'_'.join(sorted(t.strip('^') for t in tickers))}_{start}_{tag}.csv"
    if refresh or not path.exists():
        data = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
        if data is None or data.empty:
            return data
        DATA_DIR.mkdir(exist_ok=True)
        data.to_csv(path)
    print(f"[INFO] Prices from {path} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]})", flush=True)
    return pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)


def rolling_zscore(x, window: int):
    return (x - x.rolling(window).mean()) / (x.rolling(window).std() + 1e-8)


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


def r2_vs_null(s, m):
    return 1.0 - np.mean((s - m) ** 2) / np.mean(s ** 2)


def assign_regime(m: float) -> str:
    if m > THRESH_BULL:  return "BULL"
    if m > THRESH_BEAR:  return "NEUTRAL"
    if m > THRESH_CRASH: return "BEAR"
    return "CRASH"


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


def ols_hansen_hodrick(y: np.ndarray, X: np.ndarray, lags: int):
    """OLS with Hansen-Hodrick (1980) errors: equal weights up to `lags`, the exact MA(lags) structure of
    overlapping (lags + 1)-day returns. Falls back to Newey-West when the estimate is not positive definite."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    Xu = X * (y - X @ beta)[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        G = Xu[L:].T @ Xu[:-L]
        S += G + G.T
    V = XtX_inv @ S @ XtX_inv
    if np.any(np.diag(V) <= 0):
        return ols_newey_west(y, X, lags)
    return beta, beta / np.sqrt(np.diag(V))


def non_overlapping_t(y: np.ndarray, X: np.ndarray, step: int, offset: int = 0):
    """OLS on every `step`-th observation, so the forward returns do not overlap; White errors."""
    ys, Xs = y[offset::step], X[offset::step]
    XtX_inv = np.linalg.inv(Xs.T @ Xs)
    beta = XtX_inv @ Xs.T @ ys
    Xu = Xs * (ys - Xs @ beta)[:, None]
    se = np.sqrt(np.diag(XtX_inv @ (Xu.T @ Xu) @ XtX_inv))
    return beta, beta / se, len(ys)


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Ising-model Fear & Greed index with walk-forward validation.")
    parser.add_argument("--spins", default=DEFAULT_SPIN_SET,
                        help=f"spin set ({', '.join(SPIN_SETS)}) or a comma-separated list of "
                             f"spins from: {', '.join(SPIN_LIBRARY)}")
    parser.add_argument("--output", default="ising_fear_greed.png", help="chart file name")
    parser.add_argument("--no-plot", action="store_true", help="skip the chart")
    parser.add_argument("--refresh", action="store_true", help="download prices again instead of using the snapshot in data/")
    args = parser.parse_args(argv)

    if args.spins in SPIN_SETS:
        spin_set_label  = args.spins
        INDICATOR_NAMES = SPIN_SETS[args.spins]
    else:
        INDICATOR_NAMES = [s.strip() for s in args.spins.split(",") if s.strip()]
        spin_set_label  = "custom"
    unknown = [s for s in INDICATOR_NAMES if s not in SPIN_LIBRARY]
    if unknown or len(INDICATOR_NAMES) < 2:
        print(f"[ERROR] Invalid spin selection: {args.spins}. "
              f"Choose a set ({', '.join(SPIN_SETS)}) or at least two of: {', '.join(SPIN_LIBRARY)}")
        sys.exit(1)

    N_INDICATORS = len(INDICATOR_NAMES)
    N_W          = N_INDICATORS * (N_INDICATORS - 1) // 2
    PAIRS        = [(i, j) for i in range(N_INDICATORS) for j in range(i + 1, N_INDICATORS)]
    BOUNDS       = [(-1.5, 1.5)] * N_W + [(0.0, 3.0)]
    NAME_WIDTH   = max(len(n) for n in INDICATOR_NAMES)
    TICKERS      = sorted(set(BASE_TICKERS).union(*(SPIN_LIBRARY[s][0] for s in INDICATOR_NAMES)))

    fetch_start = (pd.Timestamp(START_DATE) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    print(f"[INFO] Spin set: {spin_set_label} ({N_INDICATORS} spins: {', '.join(INDICATOR_NAMES)})")
    print(f"[INFO] Downloading time series {fetch_start} – {END_DATE or 'today'} "
          f"(analysis from {START_DATE})...", flush=True)

    try:
        data = load_prices(TICKERS, fetch_start, END_DATE, refresh=args.refresh)
    except Exception as exc:
        print(f"[ERROR] Download failed: {exc}", flush=True)
        sys.exit(1)

    if data is None or data.empty:
        print("[ERROR] Empty data frame. Check the input parameters.", flush=True)
        sys.exit(1)

    if END_DATE is None:
        data = data[data.index.normalize() < pd.Timestamp.today().normalize()]

    data = data[data["Close"]["SPY"].notna()]

    closes = data["Close"].reindex(columns=TICKERS).ffill()
    missing = [t for t in TICKERS if closes[t].isna().all()]
    if missing:
        print(f"[ERROR] No data for: {missing}", flush=True)
        sys.exit(1)

    spy_close  = closes["SPY"]
    spy_high   = data["High"]["SPY"].ffill()
    spy_low    = data["Low"]["SPY"].ffill()
    spy_volume = data["Volume"]["SPY"].ffill()

    spy_vol_norm     = spy_volume / spy_volume.rolling(NORM_WIN).mean()
    spy_spread       = (spy_high - spy_low) / spy_close
    liquidity_stress = (spy_vol_norm * spy_spread).rolling(5).mean()

    raw = pd.DataFrame({name: SPIN_LIBRARY[name][1](closes, spy_vol_norm)
                        for name in INDICATOR_NAMES})


    spins_df = np.tanh(rolling_zscore(raw, NORM_WIN))
    stress_s = rolling_zscore(liquidity_stress, STRESS_WIN).clip(lower=0, upper=5)
    base_vix = np.tanh(rolling_zscore(SPIN_LIBRARY["VIX"][1](closes, spy_vol_norm), NORM_WIN))
    base_ts  = np.tanh(rolling_zscore(SPIN_LIBRARY["TermStructure"][1](closes, spy_vol_norm), NORM_WIN))

    panel = pd.concat(
        [spins_df, stress_s.rename("STRESS"), spy_close.rename("SPY_PRICE"),
         base_vix.rename("BASE_VIX"), base_ts.rename("BASE_TS")], axis=1
    ).dropna().loc[START_DATE:]

    dates      = panel.index
    spins      = np.ascontiguousarray(panel[INDICATOR_NAMES].to_numpy(dtype=np.float64))
    stress     = np.ascontiguousarray(panel["STRESS"].to_numpy(dtype=np.float64))
    spy_prices = panel["SPY_PRICE"]
    years      = np.asarray(dates.year)

    test_years = sorted(y for y in set(years) if y >= FIRST_TEST_YEAR)
    if not test_years or (years < FIRST_TEST_YEAR).sum() < 2 * NORM_WIN:
        print(f"[ERROR] Not enough data before {FIRST_TEST_YEAR} or no test years. "
              f"Adjust FIRST_TEST_YEAR / START_DATE.", flush=True)
        sys.exit(1)

    print(f"[INFO] Processed {len(panel)} observations "
          f"({dates[0].date()} – {dates[-1].date()}).", flush=True)


    def de_objective(x, spins, stress, lambda_l1):
        if x.ndim == 1:
            return network_loss(np.ascontiguousarray(x, dtype=np.float64), spins, stress, lambda_l1)
        return network_loss_batch(np.ascontiguousarray(x.T), spins, stress, lambda_l1)


    def fit_ising(spins_tr: np.ndarray, stress_tr: np.ndarray, x0=None):
        return opt.differential_evolution(
            de_objective,
            bounds=BOUNDS,
            args=(np.ascontiguousarray(spins_tr), np.ascontiguousarray(stress_tr), LAMBDA_L1),
            seed=42,
            maxiter=DE_MAXITER,
            popsize=DE_POPSIZE,
            tol=1e-5,
            polish=True,
            vectorized=True,
            updating="deferred",
            x0=x0,
        )


    def ising_magnetization(params, s, st):
        W = unpack_couplings(params, s.shape[1])
        return np.tanh(s @ W - params[N_W] * st[:, None])


    window_label = ("expanding window" if TRAIN_WINDOW_YEARS is None
                    else f"rolling {TRAIN_WINDOW_YEARS}-year window")
    print(f"\n[WALK-FORWARD] Yearly re-estimation ({window_label}), "
          f"out-of-sample test {test_years[0]}–{test_years[-1]}:\n", flush=True)
    print("  Year | Train (days) | R² train | R² test |   γ    | λ_max |  Links  |  Time")
    print("  -----+--------------+----------+---------+--------+-------+---------+-------")

    m_model = np.full_like(spins, np.nan)
    refits  = []
    prev_x  = None

    for Y in test_years:
        y_start = pd.Timestamp(f"{Y}-01-01")
        train = np.asarray(dates < y_start)
        if TRAIN_WINDOW_YEARS is not None:
            train &= np.asarray(dates >= pd.Timestamp(f"{Y - TRAIN_WINDOW_YEARS}-01-01"))
        test = years == Y

        t0  = time.perf_counter()
        res = fit_ising(spins[train], stress[train], x0=prev_x)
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
        print(f"  {Y} | {row['n_train']:^12d} | {row['r2_train']:^8.3f} | {row['r2_test']:^7.3f} | "
              f"{row['gamma']:.4f} | {row['lam']:^5.2f} | {row['links']:>3d}/{N_W:<3d} | "
              f"{time.perf_counter() - t0:4.1f}s", flush=True)

    oos = years >= test_years[0]
    ins = ~oos
    r2_oos = r2_vs_null(spins[oos], m_model[oos])
    r2_ins = r2_vs_null(spins[ins], m_model[ins])
    print(f"\n[OPT] R² in-sample ({dates[ins][0].year}–{dates[ins][-1].year}): {r2_ins:.3f} | "
          f"R² out-of-sample ({test_years[0]}–{test_years[-1]}): {r2_oos:.3f}")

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
        print(f"  {INDICATOR_NAMES[i]:>{NAME_WIDTH}} ↔ {INDICATOR_NAMES[j]:<{NAME_WIDTH}}: "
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

    fear_greed     = m_model.mean(axis=1)
    magnetization  = spins.mean(axis=1)
    fear_greed_100 = 50.0 * (1.0 + fear_greed)
    vix_signal     = panel["BASE_VIX"].to_numpy()
    ts_signal      = panel["BASE_TS"].to_numpy()


    regimes = np.array([assign_regime(m) for m in fear_greed])

    fwd_ret = (spy_prices.shift(-FWD_DAYS) / spy_prices - 1.0).to_numpy()
    has_fwd = ~np.isnan(fwd_ret)


    def regime_report(mask: np.ndarray, title: str) -> None:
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


    def predictive_test(signal: np.ndarray, mask: np.ndarray, label: str) -> None:
        ok = mask & has_fwd
        X = np.column_stack([np.ones(ok.sum()), standardize(signal[ok])])
        beta, t = ols_newey_west(fwd_ret[ok], X, FWD_DAYS)
        _, t_hh = ols_hansen_hodrick(fwd_ret[ok], X, FWD_DAYS - 1)
        t_no = [non_overlapping_t(fwd_ret[ok], X, FWD_DAYS, k)[1][1] for k in range(FWD_DAYS)]
        n_no = non_overlapping_t(fwd_ret[ok], X, FWD_DAYS)[2]
        print(f"  {label:<34}: {100 * beta[1]:+.3f} pp of {FWD_DAYS}d return per +1σ "
              f"(t NW = {t[1]:+.2f}, t HH = {t_hh[1]:+.2f}, "
              f"non-overlapping t = {np.median(t_no):+.2f} [{min(t_no):+.2f}; {max(t_no):+.2f}], n = {n_no})")


    def incremental_test(signal: np.ndarray, control: np.ndarray, mask: np.ndarray,
                         label: str, control_label: str) -> None:
        ok = mask & has_fwd
        X = np.column_stack([np.ones(ok.sum()), standardize(signal[ok]), standardize(control[ok])])
        beta, t = ols_newey_west(fwd_ret[ok], X, FWD_DAYS)
        rho = np.corrcoef(signal[ok], control[ok])[0, 1]
        print(f"  {label} | controlling for {control_label} (correlation {rho:.2f}):")
        print(f"    {label:<32}: {100 * beta[1]:+.3f} pp per +1σ (t = {t[1]:+.2f})")
        print(f"    {control_label:<32}: {100 * beta[2]:+.3f} pp per +1σ (t = {t[2]:+.2f})")


    regime_report(ins, f"Regimes — in-sample ({dates[ins][0].year}–{dates[ins][-1].year})")
    regime_report(oos, f"Regimes — out-of-sample ({test_years[0]}–{test_years[-1]})")

    print("\n[INFO] Out-of-sample predictive power, single signals "
          "(|t| > 2 ≈ significant at 5%; negative = contrarian).")
    print(f"       Overlapping {FWD_DAYS}-day returns: NW = Newey-West, HH = Hansen-Hodrick; non-overlapping = "
          f"every {FWD_DAYS}th day, median and range over the {FWD_DAYS} start offsets:")
    predictive_test(fear_greed,    oos, "Fear & Greed (Ising model)")
    predictive_test(magnetization, oos, "Raw spin average (naive model)")
    predictive_test(vix_signal,    oos, "VIX alone (VIX z-score, inverted)")
    predictive_test(ts_signal,     oos, "VIX term structure alone (VIX/VIX3M)")

    print("\n[INFO] Out-of-sample incremental value over VIX (joint regression, Newey-West t):")
    incremental_test(fear_greed, vix_signal, oos, "Fear & Greed (Ising model)", "VIX alone")

    print("\n[INFO] Does the Ising model add anything to the raw spin average? (joint regression, Newey-West t):")
    incremental_test(fear_greed, magnetization, oos, "Fear & Greed (Ising model)", "Raw spin average")

    print(f"\n[INFO] Latest reading ({dates[-1].date()}): Fear & Greed = "
          f"{fear_greed_100[-1]:.1f}/100 → {regimes[-1]}  "
          f"(model trained through {last['year'] - 1}-12-31)")

    if args.no_plot:
        sys.exit(0)

    plt.style.use("ggplot")
    fig, axes = plt.subplots(4, 1, figsize=(16, 16),
                             gridspec_kw={"height_ratios": [1, 1, 1.3, 1]})
    for ax in axes[1:3]:
        ax.sharex(axes[0])
    for ax in axes[:2]:
        ax.tick_params(labelbottom=False)

    fig.suptitle(
        f"Ising Model: Fear & Greed Index — {spin_set_label} spin set ({N_INDICATORS} spins), "
        f"walk-forward validation ({window_label})\n"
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
    plt.savefig(args.output, dpi=120)
    plt.show(block=True)


if __name__ == "__main__":
    main()
