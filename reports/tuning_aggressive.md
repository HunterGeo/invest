# Aggressive (激进派) sleeve tuning report

Date: 2026-12-02. Data: bitbank 1h OHLCV in JPY (`data/cache`). btc_jpy and xrp_jpy cover 2019-01-01 → 2026-12-01,
eth_jpy starts 2020-05-24, **sol_jpy starts 2024-11-21, so it has no development history at all** (it only exists in the holdout).

## Protocol

- **Development:** everything before 2024-07-01. **Holdout:** 2024-07-01 → 2026-12-01 (about 2.4 years), evaluated **once**,
  after every logic, parameter, universe and weight choice was frozen (`final_holdout.py`).
- **Walk-forward (WF):** rolling, train 720 days and test 180 days, 8 folds. The stitched out-of-sample (OOS) window runs from
  2020-12-21 to 2024-07-01. Grids have at most 96 combos and at most 3–4 tuned parameters; everything else is fixed.
- **Selection objectives.** Before running anything I committed to a "goal" objective: train-window CAGR × min(1, Calmar/0.7) ×
  min(1, 0.45/MaxDD). This is CAGR, penalised when the Calmar ≥ 0.7 or MaxDD ≤ 45 % constraint is broken. I ran plain Calmar
  alongside it as a cross-check, and both are reported. The final default parameters are **not** the parameters of the last
  fold. They are the centre of a plateau in the full-development landscape that agrees with the parameter values WF picked
  most often.
- **Costs.** Base case: 0 % fee and 5 bps slippage per side. XRP and SOL get 10 bps, modelled as 5 bps slippage plus a 0.05 %
  per-symbol fee. Stress case: 15 bps slippage plus a 0.1 % fee per side (0.15 % fee on XRP/SOL).
- **Settings.** Risk rules are off for the per-strategy numbers. The bucket is also shown with the default `RiskConfig`.
- **Scripts.** All scripts and pickles are in
  `/private/tmp/claude-501/-Users-langeo--claude-spares-spare-n34Dop/72b6fb06-49b5-44d2-8d67-2ed492b04575/scratchpad/tuning_aggr/`
  (`wf.py`, `wf_dc.py`, `wf_vb2.py`, `wf_mr.py`, `final_dev.py`, `final_wf.py`, `final_holdout.py`).

## Headline

| | WF OOS CAGR | WF OOS MaxDD | WF Sharpe | WF Calmar | Holdout CAGR | Holdout MaxDD | Holdout Sharpe | Holdout Calmar | Holdout stress CAGR / Calmar |
|---|---|---|---|---|---|---|---|---|---|
| donchian_breakout (BTC, 4h) | 31.3 % / 31.8 % | 46.3 % / 35.9 % | 0.92 / 1.02 | 0.68 / 0.89 | 14.8 % | 18.8 % | 0.78 | 0.79 | 9.4 % / 0.40 |
| vol_breakout (BTC, 1h) | 74.9 % / 74.3 % | 43.0 % / 32.8 % | 1.76 / 1.78 | 1.74 / 2.27 | 7.7 % | 31.2 % | 0.43 | 0.25 | −1.7 % / −0.04 |
| momentum_rotation (BTC/ETH/XRP/SOL, 1d) | 64.4 % / 63.1 % | 41.2 % / 54.8 % | 1.22 / 1.29 | 1.57 / 1.15 | 50.4 % | 36.9 % | 1.33 | 1.37 | 44.8 % / 1.15 |
| **Aggressive bucket, equal weight** | 59.5 % / 58.9 % | 31.4 % / 37.3 % | 1.46 / 1.55 | 1.89 / 1.58 | **26.3 %** | **27.7 %** | 1.11 | **0.95** | 19.9 % / 0.63 |
| BTC buy & hold | 49.7 % | 72.1 % | 0.96 | 0.69 | −1.3 % | 53.2 % | – | – | – |

In the WF columns the first value comes from the pre-committed "goal" objective and the second from the Calmar objective. The
WF bucket is an equal-capital sum of the three stitched OOS equity curves, with no rebalancing. The holdout uses the frozen
final parameters.

**Holdout verdict, stated honestly:**

- The bucket beat buy & hold by a wide margin in a flat-to-down BTC market (BTC −1.3 % CAGR with a 53 % drawdown).
- Rotation and Donchian met the Calmar target (1.37 and 0.79).
- **vol_breakout missed it badly** (Calmar 0.25) and roughly breaks even under stress costs. The development results for
  vol_breakout were clearly flattered by the 2020–2024 BTC bull market.
- Holdout returns are far below the development WF results for every sleeve. That is partly the market regime (BTC went
  nowhere) and partly overfitting decay.

## 1. donchian_breakout: BTC 4h trend breakout with pyramiding

**Logic.** Entry is a 4h close above the highest high of the previous 30 bars (5 days), and only while the close is above
EMA(180) (30 days). The exit is a close below the 20-bar low, or a chandelier stop at the highest high since entry minus
7 × ATR(20), which only ratchets up and is also active intrabar. **New: pyramiding.** The breakout buys half the slot. The
second half is added once the close is 0.5 × 7 × ATR above the first fill. The whole position shares the single chandelier
stop.

**Why it changed.**

- **Pyramiding:** most breakouts fail; the few that follow through (persistent, fat-tailed crypto trends) make the money.
  Adding only on confirmation halves the cost of failed breakouts, and real trends still end up fully invested. On
  development data, pyramid=2 lowered MaxDD in 9 of 9 cells of a (entry_n × atr_mult) check grid and raised Calmar in 8 of 9.
  pyramid=3 cut CAGR.
- **Wider stop (3.5 → 7 ATR) and faster entry (50 → 30 bars):** the 3.5-ATR 4h stop (about 5 %) sat inside normal BTC noise,
  so the strategy was in the market only 21 % of the time and held for 3.5 days on average.
- **BTC only:** adding ETH at 50/50 slots lowered CAGR and Calmar on development data (ETH alone had 49–59 % MaxDD). Leaving
  ETH out also keeps this sleeve apart from the rotation sleeve.

**Parameters.** Defaults are `entry_n=30, exit_n=20, atr_mult=7.0, pyramid=2`. The rest are fixed: `trend_n=180, adx_min=0,
atr_n=20, target_vol=0`. Universe btc_jpy, timeframe 4h.

**WF grid.** entry_n {20, 30, 45, 60, 90} × atr_mult {5–10} × exit_n {20, 40, 80}, with pyramid fixed at 2 (90 combos).

**Stability.**

- Calmar objective picked entry_n 20 ×2, 30 ×4, 45 ×2, and atr_mult anywhere from 5 to 10 (7 ×3).
- Mean neighbour ratio was 0.85 (goal) and 0.77 (Calmar), which looks like a plateau. WF efficiency was 0.39–0.49.
- The full-development landscape is a broad plateau: entry 20–30 × atr 6–10 gives Calmar 1.5–2.2.
- atr_mult = 8 is a dip, which reads as path noise rather than structure.

| Donchian | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate |
|---|---|---|---|---|---|---|---|
| Dev 2020-01 → 2024-07, final params (in-sample) | 62.1 % | 27.8 % | 1.61 | 2.24 | 16.9 | 43 % | 32 % |
| Dev, stress costs | 54.8 % | 28.1 % | 1.46 | 1.95 | 16.9 | 43 % | 29 % |
| WF OOS, goal objective | 31.3 % | 46.3 % | 0.92 | 0.68 | 14.5 | n/a* | 28 % |
| WF OOS, Calmar objective | 31.8 % | 35.9 % | 1.02 | 0.89 | 16.2 | n/a* | 28 % |
| **Holdout** | **14.8 %** | **18.8 %** | 0.78 | **0.79** | 16.1 | 37 % | 31 % |
| Holdout, stress costs | 9.4 % | 23.4 % | 0.54 | 0.40 | 16.1 | 37 % | 31 % |
| Holdout, old defaults (reference) | 14.3 % | 15.9 % | 0.78 | 0.90 | 18.6 | 20 % | 44 % |

\*The library's stitched WF exposure is inflated because positions still open at a fold end are never closed in
`oos_fills`, so exposure is quoted from the fixed-parameter runs instead.

**Yearly returns.**

- Development, final params: 2020 +179 %, 2021 +33 %, 2022 −9 %, 2023 +95 %, 2024 H1 +34 %.
- WF OOS (goal): 2021 +50 %, 2022 −35 %, 2023 +93 %, 2024 H1 +26 %.
- Holdout: 2024 H2 +28.9 %, 2025 −4.6 %, 2026 (to Dec 1) +13.6 %.

## 2. vol_breakout: BTC volatility breakout with momentum carry

**Logic.** The trading day is the JST session. Entry is an hourly close above session open + k × previous session range, only
when the previous session's close is above its 5-session SMA, with at most one entry per session. **New: momentum carry.** At
each session end the position is kept if the session closed at or above open + hold_k × previous range; otherwise it is sold at
the next session's open. A carried position faces the same test every day, so it rides a run of strong days and leaves after
the first clearly weak one. The stop starts at entry − stop_k × previous range and, on every carry, ratchets up to
session close − stop_k × session range. **New: `max_weight`**, a per-symbol cap, so a multi-coin version can use idle room.
Sizing is full size (`target_risk=0`).

**Why it changed.** The classic always-flat-at-session-end design earns only about 0.5 % gross per trade and makes 60–70 round
trips a year, so it fails the cost stress:

- Development stress CAGR was 0.4 %. The best stress CAGR across the whole original grid was 5.6 %.
- Holdout, old version: 2.1 % CAGR at base costs and −20 % under stress.

A development-data study showed why carry helps. On breakout days that closed above the trigger, BTC's next-day mean return was
+0.65 % and the 3-day mean was +1.15 %, against +0.18 % and +0.56 % unconditionally. That is time-series momentum at 1–10 day
horizons. Carrying those days raises the edge per trade (about 1.3 % net) and cuts turnover by two thirds.

Two other choices came from development comparisons:

- **BTC only.** ETH-only and XRP-only versions had 31–53 % MaxDD. A 3-coin version (cap 0.5) reached 49 % WF OOS CAGR with
  47.5 % MaxDD, worse than BTC alone.
- **Higher k (0.5 → 0.8).** It keeps only the strongest range expansions.

**Parameters.** Defaults are `k=0.8, hold_k=-0.5, stop_k=2.0, target_risk=0.0`. The rest are fixed:
`trend_sessions=5, session_offset_hours=9, max_weight=0` (meaning 1/n, so 1.0 for BTC alone). Universe btc_jpy, timeframe 1h.

**WF grid.** k {0.4, 0.55, 0.7, 0.85} × hold_k {−1, −0.75, −0.5, −0.25, 0} × stop_k {1, 1.5, 2} (60 combos).

**Stability.**

- hold_k = −0.5 was chosen in 6–7 of 8 folds, and −0.75/−1.0 score almost the same, so this is a plateau.
- k = 0.85 was chosen in 6 of 8 folds and stop_k = 2.0 in 6–7 of 8. Both were on the grid edge, so I extended the check to
  k up to 1.2 and stop_k up to 3.
  - CAGR is flat from k 0.7 to 1.0 (0.84–0.98) and from stop_k 2 to 3.
  - Calmar peaks sharply at k 0.8–0.85 (4.3–4.6 against 2.4–3.4 for its neighbours). That is a **spike warning**, and the
    in-sample development numbers below are certainly optimistic.
- Neighbour ratio 0.75–0.80; WF efficiency 0.70–0.72.

| Vol breakout | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate |
|---|---|---|---|---|---|---|---|
| Dev, final params (in-sample) | 95.7 % | 21.3 % | 2.09 | 4.49 | 18.0 | 32 % | 51 % |
| Dev, stress costs | 82.1 % | 23.2 % | 1.87 | 3.53 | 18.0 | 32 % | 48 % |
| WF OOS, goal objective | 74.9 % | 43.0 % | 1.76 | 1.74 | 19.8 | n/a* | 46 % |
| WF OOS, Calmar objective | 74.3 % | 32.8 % | 1.78 | 2.27 | 21.3 | n/a* | 45 % |
| **Holdout** | **7.7 %** | **31.2 %** | 0.43 | **0.25** | 22.7 | 27 % | 36 % |
| Holdout, stress costs | −1.7 % | 40.9 % | 0.05 | −0.04 | 22.7 | 27 % | 33 % |
| Holdout, old classic version (reference) | 2.1 % | 19.0 % | 0.23 | 0.11 | 66.5 | 8 % | 39 % |
| Holdout, old classic version, stress | −20.3 % | 45.1 % | −1.61 | −0.45 | 66.5 | 8 % | 33 % |

**Yearly returns.**

- Development, final params: 2020 +150 %, 2021 +124 %, 2022 +22 %, 2023 +110 %, 2024 H1 +42 %.
- WF OOS: 2021 +94 %, 2022 +11 %, 2023 +109 %, 2024 H1 +42 %.
- Holdout: 2024 H2 +43.2 %, 2025 −13.6 %, 2026 −3.4 %.

**Assessment.** This sleeve did not hold up out of sample. It beats the old version in the holdout, but it failed the Calmar
target and is break-even under stress. The carry made it a short-horizon BTC trend follower; its correlation with Donchian is
0.7–0.8.

## 3. momentum_rotation: dual momentum with a BTC market-regime filter

**Logic.**

- **Score:** the mean of the 3-, 7- and 14-day returns.
- **Holding rule:** hold the top 2 coins at 50 % each, while their score is > 0, close > SMA(50), and (**new**) BTC closes
  above its 100-day SMA. When BTC is below it, the sleeve sells everything and goes to cash.
- **Rebalance:** every 3 days. A challenger must beat an incumbent, or cash, by 0.05.
- **Stop:** a chandelier catastrophe stop at 6 × ATR(14). `atr_n` became a fixed constant to keep 8 parameters.

**Why it changed.**

- **Regime filter.** Coin returns are dominated by one market factor, and correlations jump towards 1 in sell-offs. In a BTC
  bear regime the strongest alt still falls, usually harder (beta > 1). On the development landscape, regime_n = 100 cut MaxDD
  in 8 of 8 (lookback × vol_adjust) rows (0.28–0.39 against 0.36–0.48) at roughly the same CAGR.
- **Faster rebalance (7 → 3 days) and shorter lookback (28 → 14).** Crypto momentum leadership turns over within days;
  rebalance=3 won 8 of 8 WF folds.
- **Wide stop (4 → 6 ATR).** The 4-ATR daily stop cut winners in normal pullbacks. At ≥ 6 ATR it rarely binds, so exits come
  from the momentum, trend and regime filters.
- **top_k = 2.** top_k = 1 (all-in on one coin) was much worse on development data (Calmar ≤ 0.7).

**Parameters.** Defaults are `lookback=14, trend_n=50, regime_n=100, rebalance_bars=3`. The rest are fixed:
`top_k=2, switch_margin=0.05, atr_mult=6, vol_adjust=False`. Universe btc_jpy, eth_jpy, xrp_jpy, sol_jpy; timeframe 1d.

SOL was included before the holdout run, because the logic does not depend on the universe and SOL is one of the four liquid
0 %-fee pairs. Its first bar on bitbank is 2024-11-21, so its inclusion is untested on development data. For information
only: the holdout without SOL gave 51.5 % CAGR, 34.5 % MaxDD and Calmar 1.49, almost the same.

**WF grid.** lookback {10, 14, 21, 28} × trend_n {30, 50, 100} × regime_n {0, 50, 100, 150} × rebalance_bars {3, 7}
(96 combos). WF ran on BTC/ETH/XRP only, since SOL has no development data.

**Stability.**

- rebalance = 3 was chosen 8 of 8 times and trend_n = 50 5–6 of 8 times. lookback split between 10 and 28.
- **regime_n = 0 was chosen in 4–6 of 8 folds.** The training windows from 2021–2023 (dominated by the 2020–21 bull market)
  did not reward the filter.
- With the Calmar objective, the stitched OOS MaxDD reached 54.8 %, from the 2022 folds that ran regime 0/50.
- The final regime_n = 100 rests on the structural argument and the full-development landscape: lookback 10–14 ×
  trend 30–50 × regime 100 is a plateau with Calmar 2.8–2.9, and regime 50/150 are also good.
- Neighbour ratio 0.69–0.72.

| Rotation | CAGR | MaxDD | Sharpe | Calmar | trades/yr | exposure | win rate |
|---|---|---|---|---|---|---|---|
| Dev, final params (in-sample, BTC/ETH/XRP) | 88.9 % | 31.9 % | 1.62 | 2.79 | 19.1 | 38 % | 55 % |
| Dev, stress costs | 81.9 % | 32.0 % | 1.54 | 2.57 | 19.1 | 38 % | 54 % |
| WF OOS, goal objective | 64.4 % | 41.2 % | 1.22 | 1.57 | 18.7 | n/a* | 52 % |
| WF OOS, Calmar objective | 63.1 % | 54.8 % | 1.29 | 1.15 | 21.3 | n/a* | 49 % |
| **Holdout (with SOL)** | **50.4 %** | **36.9 %** | 1.33 | **1.37** | 19.0 | 28 % | 41 % |
| Holdout, stress costs | 44.8 % | 39.1 % | 1.23 | 1.15 | 19.0 | 28 % | 41 % |
| Holdout, old defaults, BTC/ETH/XRP (reference) | 21.9 % | 36.5 % | 0.75 | 0.60 | 13.6 | 44 % | 36 % |

**Yearly returns.**

- Development, final params: 2020 +192 %, 2021 +301 %, 2022 −10 %, 2023 +30 %, 2024 H1 +28 %.
- WF OOS (goal): 2021 +315 %, 2022 −31 %, 2023 +44 %, 2024 H1 +23 %.
- Holdout: 2024 H2 +138.7 %, mostly from the XRP rally of November–December 2024; 2025 +11.1 %; 2026 +1.3 %.

The holdout result rests heavily on a single alt rally.

## 4. Correlation of daily returns between sleeves

| | Donchian | VolBreak | Rotation |
|---|---|---|---|
| **Dev (2020–2024-06, final params)** | | | |
| Donchian | 1 | 0.80 | 0.47 |
| VolBreak | 0.80 | 1 | 0.44 |
| Rotation | 0.47 | 0.44 | 1 |
| **WF OOS (goal)** | | | |
| Donchian | 1 | 0.71 | 0.59 |
| VolBreak | 0.71 | 1 | 0.41 |
| Rotation | 0.59 | 0.41 | 1 |
| **Holdout** | | | |
| Donchian | 1 | 0.70 | 0.44 |
| VolBreak | 0.70 | 1 | 0.36 |
| Rotation | 0.44 | 0.36 | 1 |

The two BTC sleeves are highly correlated (0.7–0.8). The old intraday-only vol_breakout had 0.34 correlation with Donchian, but
it does not survive costs. Rotation is the main diversifier.

## 5. Aggressive bucket (equal weight, no rebalancing between sleeves)

| Bucket | CAGR | MaxDD | Sharpe | Calmar |
|---|---|---|---|---|
| Dev, final params (in-sample) | 84.2 % | 22.5 % | 1.99 | 3.74 |
| Dev, stress costs | 74.5 % | 23.0 % | 1.83 | 3.24 |
| WF OOS, goal / Calmar objective | 59.5 % / 58.9 % | 31.4 % / 37.3 % | 1.46 / 1.55 | 1.89 / 1.58 |
| **Holdout** | **26.3 %** | **27.7 %** | 1.11 | **0.95** |
| Holdout, stress costs | 19.9 % | 31.4 % | 0.89 | 0.63 |
| Holdout with the default `RiskConfig` | 26.1 % | 28.0 % | 1.11 | 0.93 |

**Yearly returns.**

- Development: 2020 +173 %, 2021 +156 %, 2022 −1 %, 2023 +67 %, 2024 H1 +35 %.
- WF OOS (goal): 2021 +154 %, 2022 −21 %, 2023 +75 %, 2024 H1 +32 %.
- Holdout: 2024 H2 +70.3 %, 2025 +0.2 %, 2026 +3.1 %.

With the default `RiskConfig`, the holdout recorded one daily-loss-limit day. It also **paused `aggr_rotation` once**, on
2026-04-16, when its drawdown of 35.1 % crossed `aggressive_sleeve_max_drawdown` = 0.35.

**Weights.** Equal weights were fixed before the holdout. If you want to act on the holdout, the obvious candidate is
**down-weighting vol_breakout**. That decision would be informed by the holdout, so it would no longer be an out-of-sample
choice.

## 6. Suggestions outside my scope (not applied)

1. `config.example.yaml`: Donchian should run on `[btc_jpy]` only; it currently lists btc + eth. The rotation entry already
   lists 4 coins. The new defaults need `params: {}`.
2. Risk settings. `aggressive_sleeve_max_drawdown: 0.35` sits inside the sleeves' normal drawdown range (WF OOS 33–46 %,
   holdout 19–37 %). Either raise it to about 0.45 to match the ≤ 45 % design target, or accept occasional 72-hour pauses.
   The portfolio kill switch at 30 % should be checked against a 50 % aggressive bucket whose own MaxDD is around 30 %.
3. `CostConfig` has no per-symbol slippage. I modelled the extra XRP/SOL slippage as `per_symbol_taker_fee: 0.0005`.
   A real `per_symbol_slippage_bps` field would be cleaner.
4. `optimize.walk_forward`: stitched `oos_fills` never close positions at fold ends, so the OOS `exposure` metric is
   inflated (it showed 95 %). Synthetic closes at fold boundaries, or exposure computed from weights, would fix it.
5. The registry test caps strategies at ≤ 8 params. Donchian and rotation are now at exactly 8. To fit, `atr_n` in rotation
   became a constant (14).

## 7. Suggested YAML

```yaml
strategies:
  # ---------------- aggressive (激进派) ----------------
  - id: aggr_donchian_btc
    name: donchian_breakout
    style: aggressive
    weight: 1.0
    symbols: [btc_jpy]
    timeframe: 4h
    params: {entry_n: 30, exit_n: 20, trend_n: 180, adx_min: 0.0, atr_n: 20, atr_mult: 7.0, target_vol: 0.0, pyramid: 2}

  - id: aggr_volbreak_btc
    name: vol_breakout
    style: aggressive
    weight: 1.0          # holdout was weak (Calmar 0.25); consider 0.5 if you accept a holdout-informed change
    symbols: [btc_jpy]
    timeframe: 1h
    params: {k: 0.8, session_offset_hours: 9, trend_sessions: 5, stop_k: 2.0, target_risk: 0.0, hold_k: -0.5, max_weight: 0.0}

  - id: aggr_rotation
    name: momentum_rotation
    style: aggressive
    weight: 1.0
    symbols: [btc_jpy, eth_jpy, xrp_jpy, sol_jpy]   # btc_jpy first: it is the market-regime proxy
    timeframe: 1d
    params: {lookback: 14, vol_adjust: false, trend_n: 50, top_k: 2, rebalance_bars: 3, switch_margin: 0.05, atr_mult: 6.0, regime_n: 100}
```
