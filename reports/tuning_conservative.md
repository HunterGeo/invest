# Conservative (稳健派) bucket: tuning report

Data: bitbank 1h JPY candles (BTC 2019-01 → 2026-12-01, ETH 2020-05 →). Costs: 0% fee + 5 bps
slippage per side (Coincheck today). Stress: 0.1% fee + 15 bps per side. Engine: `run_single` /
`run_portfolio`, risk rules off unless noted.

## TL;DR

The old trio (`trend_ma`, `bb_reversion`, `grid`) is replaced by `trend_fast`, `trend_slow` and
`dip_buy`. All three trade BTC + ETH. Parameters were frozen on development data (before
2024-07-01). The holdout was then run once.

| sleeve | tf | dev WF-OOS CAGR / MaxDD / Sharpe / Calmar | holdout CAGR / MaxDD / Sharpe / Calmar |
|---|---|---|---|
| trend_fast | 4h | 28.6% / 14.4% / 1.52 / 1.99 | **14.1% / 15.3% / 0.94 / 0.93** |
| trend_slow | 1d | 24.8% / 19.6% / 1.17 / 1.27 | 2.9% / 21.5% / 0.26 / 0.14 |
| dip_buy | 4h | 5.6% / 5.9% / 0.87 / 0.95 | -0.4% / 7.1% / -0.08 / -0.05 |
| **bucket 0.4/0.3/0.3** | | **21.6% / 11.5% / 1.47 / 1.88** | **6.7% / 14.5% / 0.66 / 0.46** |
| bucket equal weight | | 20.7% / 11.1% / 1.45 / 1.86 | 5.8% / 14.5% / 0.60 / 0.40 |
| BTC buy & hold | | 49.4% / 72.1% / 0.95 / 0.68 | -1.3% / 53.2% / 0.20 / -0.02 |
| ETH buy & hold | | 82.3% / 77.6% / 1.14 / 1.06 | -25.2% / 67.1% / -0.08 / -0.38 |

- Dev WF-OOS covers 2020-12-21 → 2024-07-01: eight stitched 180-day test folds, each re-optimised on
  the preceding 720 days.
- The holdout covers 2024-07-01 → 2026-12-01. It was a hard market: BTC ended flat in JPY after a
  53% drawdown, and ETH lost 25% a year. Over it the bucket made +6.7% a year with a 14.5% max
  drawdown. trend_fast held up and stayed inside its risk budget. trend_slow and dip_buy
  disappointed (details below).
- For comparison, the old defaults on dev 2020-01 → 2024-07 (in-sample, not walk-forward) gave:
  - trend_ma: 28.3% / 28.2% / Calmar 1.01
  - bb_reversion: 0.6% / 12.0% / 0.05
  - grid: 5.1% / 35.2% / 0.14

  Re-optimised in the same walk-forward, trend_ma collapsed to **4.8% CAGR / 49.9% MaxDD**: its
  parameter optimum jumped from fold to fold.

## Protocol

- **Development data:** everything before 2024-07-01. It was physically cut before every dev run
  (`dev_frames`).
- **Holdout:** 2024-07-01 → end. It was evaluated exactly once, after the code, defaults and
  weights were frozen and the tests were green.
- **Walk-forward:** rolling, train 720 days / test 180 days, start 2019-01-01, objective Calmar,
  `min_trades = 3`.
  - Grids have 24-45 combos and tune 3-4 parameters. The risk dial `target_vol` is fixed at 0.4: it
    sets the drawdown budget, and Calmar is nearly invariant to it.
  - Tuning `target_vol` as well was tested on trend_fast: 29.7% / 16.6% / Calmar 1.78, i.e. no
    gain.
- **Final parameters:** taken from a *consensus over all walk-forward train windows* (best median
  train Calmar and mean rank across the 8 folds). This favours a plateau over the last fold's
  winner. The neighbour ratio is reported for each strategy.
- **Logic choices** were screened by "family" robustness: the median and 25th-percentile Calmar of
  every grid combo run over the dev OOS span, not the best combo. Each change has a written
  market-structure reason.
- **Correlation and bucket** numbers are computed from daily returns. The bucket is the
  un-rebalanced sum of sleeve equities, which is how the bot's sleeves actually behave.

## What the research found (dev only)

1. **Why the old sleeves failed.** An event study on BTC 2019-2024 looked at 4h/1h dips of more
   than 2 sigma below a short EMA:
   - in the up regime (close above a rising SMA(100d)), the mean 3-day forward return was **+2.2%
     to +3.7%**, against +0.7% for any 3-day window in that regime;
   - in neutral or bear regimes it was **-2% to -4%**: dips keep going.

   So a grid that buys every dip (`grid`) bleeds outside bull markets; a regime-gated grid still
   made only ≤10% CAGR with a 28% drawdown. `bb_reversion` traded the right regime but exited at
   the middle band within hours, so it captured almost none of the move.
2. **Trend: ensemble beats single lookback.** All four entry styles were run on the same grid and
   scored by median Calmar across combos:

   | entry style (daily bars) | BTC only | BTC + ETH |
   |---|---|---|
   | EMA cross | 0.48 | 0.78 |
   | close > SMA | 0.63 | 1.05 |
   | Donchian state | 0.61 | 1.09 |
   | old `trend_ma` | 0.43 | – |

   Two coins with independent trend timing roughly double the Calmar. The Donchian ensemble had
   the lowest drawdowns.
3. **4h evaluation beats daily.** The same Donchian ensemble on 4h bars (5-40 day horizons) had a
   family median Calmar of **2.2** with BTC + ETH, and *every* combo was above 0.5. Exiting within
   hours of a breakdown, instead of at the next daily close, removes most of the daily system's
   drawdown.
4. **Dip-buy exit.** A time-based exit produced a spike, good only for 22-26 bars. Exiting when the
   price is back at its EMA (`z >= 0`) gave a flat surface across max_hold, so that is the exit
   used.
   - 1h, daily and +XRP variants were all weaker.
   - Letting one coin use the whole sleeve (`max_weight = 1`) lowered Calmar, so each coin keeps
     its own half.
5. **Rejected ideas:** XRP trend (Calmar ≈ 0.1); a slow 200d "core" holding (DD 33%); a
   regime-gated grid (see 1).

## Final strategies

### 1. `trend_fast`: 4h multi-speed Donchian trend ensemble (BTC + ETH)

**Logic** (`_trend.py`, shared with trend_slow)
- Four turtle-style states per coin, at n = base_n × (1, 2, 4, 8).
  - A state switches on when the close makes a new n-bar closing high.
  - It switches off on a new n/2-bar closing low, and holds its value in between.
- Exposure = mean(states) × target_vol / realised vol, capped, in 0.25 steps with hysteresis.
- Crash stop: chandelier at 6 × ATR(20), sent to the engine every bar.
- After a stop: 3-bar cool-down, then re-arm only once the ensemble is fully off or the close makes
  a fresh base_n-bar high.
- Each coin trades its own half of the sleeve.

**Rationale**
- Crypto trends persist, but their horizon changes from cycle to cycle. Averaging four horizons
  removes most of the lookback-choice risk, and a false signal costs only a quarter of the
  position.
- Breakout entries and channel-low exits have hysteresis built in.
- Vol targeting de-risks when volatility jumps, which usually goes with crashes.
- The 4h clock reacts to the multi-hour liquidation cascades that cause most of a daily system's
  drawdowns.

**Params:** `base_n 30` (5/10/20/40 days), `target_vol 0.4`, `vol_lookback 180` (30 days),
`atr_mult 6`, `max_weight 1.0`, `cooldown 3`. Timeframe 4h; symbols btc_jpy, eth_jpy.

| window | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate | PF |
|---|---|---|---|---|---|---|---|---|
| dev WF-OOS (re-optimised) | 28.6% | 14.4% | 1.52 | 1.99 | 32.9 | 60% | 29% | 2.40 |
| dev OOS span, final params | 33.6% | 12.8% | 1.70 | 2.62 | 35.4 | 53% | 36% | 3.02 |
| dev, stress costs | 28.8% | 13.5% | 1.49 | 2.14 | | | | |
| **holdout** | **14.1%** | **15.3%** | **0.94** | **0.93** | 35.1 | 47% | 33% | 1.78 |
| holdout, stress costs | 9.8% | 18.1% | 0.68 | 0.54 | | | | |

**Stability**
- Positive train objective in 100% of combos; neighbour ratio 0.73; WF efficiency 0.70.
- Every test fold had a drawdown of 13% or less.
- Picks across folds:
  - base_n: 15 ×2, 30 ×1, 45 ×5. The plateau runs from 15 to 45; 60 is clearly worse.
  - vol_lookback: 180 ×6.
  - atr_mult: 0 ×4, 6 ×3.
- Consensus winner: (30, 0, 180), median train Calmar 4.40.
- Chosen: (30, 6, 180), median 3.81. It has the best worst fold (1.70 vs 1.18), and the crash stop
  is wanted for gap risk.

**Yearly returns**

| | 2020 (Jun-Dec) | 2021 | 2022 | 2023 | 2024 H1 | 2024 H2 | 2025 | 2026 (to Dec 1) |
|---|---|---|---|---|---|---|---|---|
| final params, dev | +60.6% | +27.1% | +0.1% | +59.3% | +30.0% | | | |
| holdout | | | | | | +17.3% | +6.8% | +9.9% |

The holdout's worst drawdown was 14.6%, from 2025-08-14 to its trough on 2026-08-11; it recovered
on 2026-08-21.

### 2. `trend_slow`: daily multi-speed Donchian trend ensemble (BTC + ETH)

**Logic:** the same engine as trend_fast on daily bars. Speeds are 15/30/60/120 days, with exits on
8/15/30/60-day closing lows.

**Rationale:** this is the cycle-horizon "core" that stays in through multi-month bull legs, where
the 4h sleeve gets shaken out and has to buy back higher. It trades about 10 times a year.

**Params:** `base_n 15`, `target_vol 0.4`, `vol_lookback 30`, `atr_mult 6`, `max_weight 1.0`,
`cooldown 3`. Timeframe 1d; symbols btc_jpy, eth_jpy.

| window | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate | PF |
|---|---|---|---|---|---|---|---|---|
| dev WF-OOS (re-optimised) | 24.8% | 19.6% | 1.17 | 1.27 | 9.9 | 70% | 46% | 3.43 |
| dev OOS span, final params | 26.1% | 17.6% | 1.28 | 1.48 | 9.4 | 66% | 42% | 4.09 |
| dev, stress costs | 24.4% | 18.0% | 1.21 | 1.36 | | | | |
| **holdout** | **2.9%** | **21.5%** | **0.26** | **0.14** | 9.1 | 61% | 41% | 1.34 |
| holdout, stress costs | 1.6% | 22.6% | 0.18 | 0.07 | | | | |

**Stability**
- Positive train objective in 94% of combos; neighbour ratio 0.68; WF efficiency 0.77.
- Picks across folds: base_n 15 ×6, 30 ×2; vol_lookback 14 ×4, 30 ×4.
- Consensus pick: (15, 6, 30), median train Calmar 2.72 and best mean rank.

**Yearly returns**

| | 2020 (Jun-Dec) | 2021 | 2022 | 2023 | 2024 H1 | 2024 H2 | 2025 | 2026 (to Dec 1) |
|---|---|---|---|---|---|---|---|---|
| final params, dev | +57.8% | +37.1% | -9.1% | +30.6% | +29.1% | | | |
| holdout | | | | | | +12.7% | +0.7% | -5.6% |

In the holdout its drawdown from the 2025-08-14 peak reached 21.3% (on 2026-08-01) and had not
recovered by the end of the data. That is inside the 25% budget but bad.

**Risk manager:** with the default `conservative_sleeve_max_drawdown: 0.15`, the 15% breaker paused
it three times on dev. The net effect was neutral: 26.2% vs 26.1% CAGR.

### 3. `dip_buy`: uptrend-only dip ladder with reversion exit (4h, BTC + ETH; replaces bb_reversion)

**Logic**
- Dip score: z = log(close / EMA(12)) / (30-day bar sigma × √6).
- Only in the up regime: close > SMA(100d), and that SMA higher than 10 days ago.
- Ladder: buy a third of the coin's allocation at z < -1.5, another third at z < -2.25, the last at
  z < -3.
- Exit everything on the first of:
  - z ≥ 0 (back at the EMA);
  - 42 bars (7 days) since the first buy;
  - a close or intrabar touch of first-buy − 6 × ATR(24).
- After a time or stop exit the coin is disarmed until z ≥ 0 again.
- Each coin uses at most half the sleeve.

**Rationale**
- In bull regimes, sharp multi-hour drops are mostly forced selling (liquidations, stop cascades)
  and retrace within days. Outside bull regimes they continue (see the event study above).
- Selling at the EMA takes the snap-back without carrying trend risk. That makes it the only
  sleeve uncorrelated with the trend sleeves (daily correlation ≈ 0).

**Params:** `ema_n 12`, `dip_z 1.5`, `rung_z 0.75`, `max_hold 42`, `stop_atr 6`,
`regime_days 100`, `max_weight 0.5`. Timeframe 4h; symbols btc_jpy, eth_jpy.

| window | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate | PF |
|---|---|---|---|---|---|---|---|---|
| dev WF-OOS (re-optimised) | 5.6% | 5.9% | 0.87 | 0.95 | 13.0 | 4% | 63% | 2.95 |
| dev OOS span, final params | 10.2% | 6.1% | 1.36 | 1.67 | 12.5 | 5% | 70% | 4.19 |
| dev, stress costs | 8.9% | 6.2% | 1.23 | 1.43 | | | | |
| **holdout** | **-0.4%** | **7.1%** | **-0.08** | **-0.05** | 7.4 | 3% | 72% | 0.89 |
| holdout, stress costs | -1.0% | 7.4% | -0.25 | -0.14 | | | | |

**Stability**
- Positive train objective in 88% of combos; neighbour ratio 0.58 (the weakest of the three); WF
  efficiency 0.65.
- Picks across folds: dip_z 2.0 ×5, 1.5 ×2, 1.0 ×1; ema_n 12 ×5; stop_atr 6 ×6; max_hold split
  evenly.
- dip_z 2.0 has the best mean rank but sits on the grid edge and gives about 6 trades a year.
  dip_z 1.5 has the highest median train Calmar (1.85) and twice the trades, so it was chosen.

**Yearly returns**

| | 2020 (Jun-Dec) | 2021 | 2022 | 2023 | 2024 H1 | 2024 H2 | 2025 | 2026 (to Dec 1) |
|---|---|---|---|---|---|---|---|---|
| final params, dev | +1.2% | +35.5% | -2.0% | +0.2% | +6.0% | | | |
| holdout | | | | | | -0.2% | -2.7% | +2.1% |

**Honest note:** nearly all of its dev profit came from 2021, and in the holdout the edge did not
show up. It is a small, uncorrelated, low-risk sleeve: its worst-ever drawdown is 7%, but it does
not earn its capital unless crypto has a volatile bull phase.

## Correlation of daily returns

| | dev WF-OOS | dev, final params | holdout |
|---|---|---|---|
| trend_fast vs trend_slow | 0.80 | 0.79 | 0.72 |
| trend_fast vs dip_buy | -0.06 | -0.07 | 0.07 |
| trend_slow vs dip_buy | 0.10 | 0.02 | 0.35 |

The two trend sleeves are correlated (about 0.75), so they lose together in choppy markets and at
cycle tops. dip_buy is the diversifier.

## Conservative bucket (sleeves not rebalanced, risk off unless noted)

| weights | window | CAGR | MaxDD | Sharpe | Calmar |
|---|---|---|---|---|---|
| 0.4 / 0.3 / 0.3 | dev WF-OOS | 21.6% | 11.5% | 1.47 | 1.88 |
| equal | dev WF-OOS | 20.7% | 11.1% | 1.45 | 1.86 |
| 0.4 / 0.3 / 0.3 | dev OOS span, final params | 25.2% | 9.1% | 1.75 | 2.79 |
| 0.4 / 0.3 / 0.3 | same, default RiskConfig | 25.3% | 9.1% | 1.75 | 2.79 |
| 0.4 / 0.3 / 0.3 | **holdout** | **6.7%** | **14.5%** | **0.66** | **0.46** |
| equal | holdout | 5.8% | 14.5% | 0.60 | 0.40 |
| 0.4 / 0.3 / 0.3 | holdout, stress costs | 4.2% | 16.4% | 0.44 | 0.26 |
| 0.4 / 0.3 / 0.3 | holdout, default RiskConfig | 6.4% | 14.9% | 0.64 | 0.43 |

**Bucket yearly returns (0.4 / 0.3 / 0.3)**

| 2021 | 2022 | 2023 | 2024 H1 | 2024 H2 | 2025 | 2026 (to Dec 1) |
|---|---|---|---|---|---|---|
| +26.8% | -6.2% | +27.1% | +26.6% | +10.7% | +2.4% | +3.2% |

2021 through 2024 H1 are dev walk-forward OOS; 2024 H2 onward is the holdout.

**Minimum order size:** checked on dev with bucket capital of ¥150k-¥1M and Coincheck minimums
(0.001 BTC, 0.01 ETH). Results were unchanged.

**Weights:** 0.4 / 0.3 / 0.3 was chosen before the holdout. trend_fast gets the most because it
has the best and most stable OOS profile; dip_buy keeps 0.3 as the uncorrelated leg. Nothing was
re-weighted after seeing the holdout.

## Caveats

- **Short holdout, one regime.** About 2.4 years, mostly a crypto bear phase from 2025-08. Even so,
  the holdout CAGR is well below dev. Expect walk-forward-level numbers only in trending bull
  phases.
- **ETH history is short.** It starts 2020-05; SOL has no dev history and was not used.
- **Regime dependence.** All three sleeves are long-only crypto. They can all lose in a sharp crash
  from a top, as in May 2021 or August 2025. Stops and vol targeting cap each sleeve's loss, but
  not all at once.
- **Fold restarts.** In the walk-forward every fold starts flat. The final-params runs are
  continuous, but they are in-sample with respect to the parameter choice.
- **Live window.** The Donchian state is path-dependent. A test checks that the live runner's
  trailing window (max(3 × warmup, 500) bars) reproduces the full-history value.

## Suggestions for the orchestrator (outside my edit scope)

- `config.example.yaml` still references `trend_ma`, `bb_reversion` and `grid`, which no longer
  exist. Replace its conservative block with the snippet below, or the bot will raise
  `unknown strategy`.
- With 6 sleeves and ¥300k capital the conservative sleeves still meet Coincheck minimums (checked).
  ¥500k+ gives more headroom for the 0.25-step trend adjustments.
- Keep `conservative_sleeve_max_drawdown: 0.15`. It was neutral on dev. If you want trend_slow
  never to be paused, 0.20 is the natural setting.

## Ready-to-paste YAML

```yaml
strategies:
  # ---------------- conservative (稳健派) ----------------
  - id: cons_trend_fast
    name: trend_fast
    style: conservative
    weight: 0.4
    symbols: [btc_jpy, eth_jpy]
    timeframe: 4h
    params: {base_n: 30, target_vol: 0.4, vol_lookback: 180, atr_mult: 6.0, max_weight: 1.0, cooldown: 3}

  - id: cons_trend_slow
    name: trend_slow
    style: conservative
    weight: 0.3
    symbols: [btc_jpy, eth_jpy]
    timeframe: 1d
    params: {base_n: 15, target_vol: 0.4, vol_lookback: 30, atr_mult: 6.0, max_weight: 1.0, cooldown: 3}

  - id: cons_dip_buy
    name: dip_buy
    style: conservative
    weight: 0.3
    symbols: [btc_jpy, eth_jpy]
    timeframe: 4h
    params: {ema_n: 12, dip_z: 1.5, rung_z: 0.75, max_hold: 42, stop_atr: 6.0, regime_days: 100, max_weight: 0.5}
```

(The params equal the code defaults, so `params: {}` behaves identically.)

Research scripts and raw outputs are in the scratchpad folder `tuning_cons/`: `h.py` (harness),
`lab.py` (prototypes), `wf_final.py`, `consensus.py`, `dev_eval.py` and `holdout_once.py` with
`holdout_once.out` / `holdout_results.json`.
