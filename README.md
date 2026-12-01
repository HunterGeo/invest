# coinbot — Coincheck 多策略自动交易机器人

在日本 Coincheck 交易所(现货、JPY 交易对)上同时运行多套策略的自动交易 bot:
**一半资金跑稳健派策略,一半跑激进派策略**,每个策略有自己独立的虚拟子账户(sleeve),
统一由风控模块管理,所有订单在发送前跨策略净额合并,尽量少交易、少付成本。

> ⚠️ **风险提示**:这是交易软件,不是投资建议。回测和过去的表现不代表未来收益,
> 加密货币可能在短时间内大幅下跌,你可能损失投入的资金。请先用 paper(模拟)模式跑一段时间,
> 再用你能承受损失的小额资金开始实盘。

---

## 1. 快速开始

```bash
# 0) 需要 uv (https://docs.astral.sh/uv/) ;本项目使用 Python 3.13
uv sync

# 1) 配置
cp config.example.yaml config.yaml          # 改成你自己的资金:capital_jpy / capital_assets(见下方)

# 2) 下载历史 K 线(bitbank 公开 API,1 小时线,首次约需 30 分钟,之后增量更新)
uv run coinbot data update --pairs btc_jpy eth_jpy xrp_jpy sol_jpy --start 2019-01-01

# 3) 回测整个组合,生成 HTML 报告
uv run coinbot backtest --config config.yaml --start 2020-01-01 --html reports/backtest.html

# 4) 模拟盘(真实行情、模拟成交,不需要 API Key)
uv run coinbot paper --config config.yaml

# 5) 查看状态（命令行）
uv run coinbot status --config config.yaml --mode paper

# 6) 网页看板（另开一个终端；浏览器打开 http://127.0.0.1:8787）
uv run coinbot dashboard --config config.yaml
```

其他命令:

| 命令 | 作用 |
|---|---|
| `coinbot strategies` | 列出所有策略及默认参数 |
| `coinbot optimize <策略> --grid '{...}' [--walk-forward]` | 单策略参数网格搜索 / 滚动前推(walk-forward)检验 |
| `coinbot dashboard [--mode live] [--port 8787]` | 本地网页看板（只读，见下） |
| `coinbot live --config config.yaml --live` | **实盘**(见第 5 节) |
| `coinbot reset-halt --mode live` | 熔断(kill switch)触发后,人工确认无误再解除 |
| `coinbot reset-state --mode paper` | 清空模拟盘状态重新开始 |

### 网页看板

`uv run coinbot dashboard --config config.yaml` 在本机启动一个只读网页（默认 http://127.0.0.1:8787 ，只监听本机），
每 20 秒刷新。它只读取 `state/<mode>/` 下的状态和日志、本地 K 线缓存和 Coincheck 公开行情，
不下单、不需要 API Key，bot 运行中或停止时都可以打开。

- **顶部**：bot 是否在运行、总净值、稳健派 / 激进派、组合回撤（对比 30% 熔断线）、当前持有。
- **行情**：BTC / ETH / XRP / SOL 的价格、24 小时和 7 天涨跌，以及相对 100 日均线的位置
  （轮动策略用 BTC 是否高于 100 日均线来判断牛熊）。
- **组合净值曲线**：总计、稳健派、激进派（bot 每 5 分钟记录一次）。
- **各策略表**：净值、盈亏、回撤和上限、持仓、止损价、最近一次信号（每根 K 线收盘时的目标仓位和原因）、暂停 / 熔断状态。
- **单个策略详情**（点表格里的一行）：该策略周期的 K 线，叠加它用来判断的指标线（如通道上下轨、均线），
  ▲▼ 是**回放**——用回测引擎把策略在这段行情上重跑一遍得到的买卖点；方块「买 / 卖」是模拟盘的实际成交；
  红线是当前止损价。下方有该策略的净值曲线（回放 vs 模拟盘）、最新指标值和回放交易明细。

K 线图使用 TradingView 的 lightweight-charts（从 unpkg.com 加载，需要联网）。

### 从已持有的 BTC 开始(不追加现金)

如果你的账户里是 BTC 而不是日元,让 bot 直接接管这些币:

```yaml
capital_jpy: 0          # 不使用日元现金
capital_assets:
  btc: 0.0315           # 改成你账户里的准确数量(Coincheck App →「資産」)
```

- 首次启动时,这些 BTC 按资金比例分给每个策略的子账户,成本价记为启动时的价格,
  然后每个策略**立刻卖出它此刻不想持有的部分**(热启动)。截至 2026-12-01 所有策略都判断为空仓,
  所以启动后会把这 0.0315 BTC 全部换成日元,等趋势转好再买回。卖出会合并成一张订单。
- 模拟盘里这只是模拟;**实盘里这是真实卖出**,而在日本卖出加密货币的利润属于杂所得(雑所得),需要报税。
- 想保留一部分 BTC 长期持有、不让 bot 碰:只把允许 bot 交易的那部分数量写进 `capital_assets`,
  其余留在账户里,bot 不会动。
- 回测时 `capital_assets` 按最新缓存价格折算成日元(也可以用 `--capital` 指定)。

---

## 2. 架构

```
                    ┌──────────── 每 20 秒一次 step() ────────────┐
 Coincheck 行情 ──▶ │ 1 止损检查(bid ≤ 止损价 → 平仓)              │
 (ticker/K线)      │ 2 风控:子账户回撤暂停 / 组合熔断 / 当日亏损上限 │
                    │ 3 K线收盘 → 各策略 on_bar() → 目标仓位          │
                    │ 4 目标仓位 − 当前持仓 = 待执行订单               │
                    │ 5 跨策略净额合并 → 一张真实订单 → 成交按比例分配 │
                    │ 6 写入 state.json / 成交日志 / 净值曲线          │
                    └────────────────────────────────────────────────┘
```

- **Sleeve(虚拟子账户)**:每个策略分到一份资金(例如 30 万日元 × 50% × 4/7 给 `cons_trend_fast`),
  独立记账现金、持仓、盈亏和回撤。所有 sleeve 共用你的一个 Coincheck 账户。
- **净额合并**:A 策略要买 0.01 BTC、B 策略要卖 0.01 BTC → 内部对冲,不向交易所下单,零成本。
- **回测 = 实盘**:回测引擎和实盘 runner 使用同一套 `Strategy` / `Sleeve` / `RiskManager` 代码,
  信号在 K 线收盘后计算、下一根开盘成交,止损按 1 小时线盘中价格触发,保证两者行为一致。
- **热启动**:首次启动时会把最近一年的行情回放给每个策略,直接进入"回测此刻应持有"的仓位,
  而不是空仓等待新信号(加 `--cold-start` 可关闭)。
- **只做多**:Coincheck 现货 API 不支持杠杆/做空,所以所有策略都是 long-only,
  "激进"体现在仓位更重、周期更短、追逐强势币种,而不是加杠杆。

```
src/coinbot/
  core/          类型定义、时间周期工具
  strategies/    策略接口 base.py、指标 indicators.py
    conservative/  稳健派策略
    aggressive/    激进派策略
  portfolio/     Sleeve 虚拟子账户记账
  risk/          风控(回撤暂停、熔断、当日亏损上限、单币敞口上限)
  backtest/      组合回测引擎、指标、HTML 报告、参数优化 / walk-forward
  exchange/      Coincheck REST 客户端、模拟交易所
  data/          K 线下载(bitbank 历史 + Coincheck 最新)、本地缓存
  live/          实盘 runner、订单净额执行、状态持久化、通知
  cli.py         命令行入口
```

---

## 3. 策略

默认配置(`config.example.yaml`)启用 5 个策略,稳健派、激进派各占 50% 资金(按约 30 万日元设计;`dip_buy` 默认关闭,原因见「资金建议」):

| 风格 | id | 策略 | 周期 | 交易对 | 逻辑 |
|---|---|---|---|---|---|
| 稳健 4/7 | `cons_trend_fast` | `trend_fast` | 4h | BTC, ETH | 4 种速度(5–40 天)Donchian 趋势信号取平均,按波动率控制仓位,宽幅追踪止损 |
| 稳健 3/7 | `cons_trend_slow` | `trend_slow` | 1d | BTC, ETH | 同上,更慢(15–120 天),只吃大趋势 |
| (关闭) | `cons_dip_buy` | `dip_buy` | 4h | BTC, ETH | 只在上升趋势中(价格 > 上升的 100 日均线)分批接深度回调,回到均线卖出;与趋势策略相关性≈0 |
| 激进 1/3 | `aggr_donchian_btc` | `donchian_breakout` | 4h | BTC | 30 根 K 线新高突破,先建半仓、走出半个止损距离后加满(金字塔),7×ATR 吊灯止损 |
| 激进 1/3 | `aggr_volbreak_btc` | `vol_breakout` | 1h | BTC | Larry Williams 波动突破(日本时间日内):突破 开盘价+0.8×前日振幅 买入,强势收盘则持有过夜 |
| 激进 1/3 | `aggr_rotation` | `momentum_rotation` | 1d | BTC, ETH, XRP, SOL | 每 3 天轮动到动量最强的 2 个币;BTC 低于 100 日均线时全部空仓 |
| (可选,默认关闭) | `aggr_fast_rotation` | `momentum_rotation` | 4h | BTC, ETH, XRP | 快速轮动:每 4 小时检查,只持有最近 3 天最强的 1 个币;BTC 低于 30 天均线时空仓。每月约 2–3 次往返交易 |

### 回测结果(约 30 万日元的 BTC,按 Coincheck 最小下单量,含全部风控规则,滑点每边 5bp)

参数只用 **2024-07 之前**的数据通过 walk-forward(滚动训练 720 天 / 测试 180 天)选出,
然后在 **2024-07 → 2026-12** 上检验。**请以 holdout 那一行为准**,开发期数字因为参与了选择,必然偏乐观。

| 区间 | 组合 年化 / 最大回撤 / Sharpe | 稳健派 年化 / 回撤 | 激进派 年化 / 回撤 | BTC 持有不动 年化 / 回撤 |
|---|---|---|---|---|
| 开发期 2020-12 → 2024-06 | 57.0% / 15.4% / 1.92 | 31.4% / 11.5% | 74.9% / 20.3% | 56.1% / 72.1% |
| **Holdout 2024-07 → 2026-12** | **19.1% / 22.1% / 1.04** | 10.9% / 16.4% | 26.6% / 27.6% | −1.6% / 53.2% |

各策略在 holdout 期的表现:

| 策略 | 年化 | 最大回撤 | Sharpe |
|---|---|---|---|
| trend_fast | 14.1% | 16.6% | 0.95 |
| trend_slow | 6.5% | 16.9% | 0.49 |
| donchian_breakout | 14.8% | 18.8% | 0.78 |
| vol_breakout | 7.7% | 31.2% | 0.43 |
| momentum_rotation | 51.1% | 36.6% | 1.35 |
| (关闭的 dip_buy) | −0.4% | 7.1% | −0.08 |

解读:

- 组合的价值主要在于**回撤远小于持币**(22% vs BTC 53%),在 BTC 横盘下跌的两年里仍有正收益。
- 最赚钱的是激进派的多币轮动(holdout 年化 51%),但它的 holdout 收益很大程度来自 2024 年底的 XRP 行情,不要指望每年复制。
- `vol_breakout` 在 holdout 期明显弱于开发期;两个趋势策略之间、以及 vol_breakout 与 donchian 之间相关性较高(0.7–0.8)。
- **holdout 已经不是完全"没见过"的数据了**:最初的 6 策略组合在它上面检验过一次(年化 17–18% / 回撤 21–22%),
  改成 5 策略时又看了一次。去掉 `dip_buy` 的决定是用 2024-07 之前的数据做的(见下),但我事先已知道它在 holdout 偏弱,
  所以这里的 holdout 数字应当打折看待。接下来模拟盘的表现才是真正的样本外检验。
- 详细的 walk-forward 结果、参数稳定性、成本压力测试、相关性矩阵见 `reports/tuning_conservative.md` 和 `reports/tuning_aggressive.md`。
- 重新生成报告:`uv run coinbot backtest --config config.yaml --start 2024-07-01 --html reports/backtest_holdout.html`

> 截至 2026-12-01,BTC(约 960 万日元)远低于其 100 日均线(约 1,212 万日元),所有策略的信号都是**空仓**——
> 这正是趋势类策略在下跌中保护资金的方式。启动后 bot 可能会空仓很久,直到趋势重新向上,这是正常行为。

### 更高频的策略(2026-12 研究)

为了让 bot 交易更频繁,测试了三个新想法,详见 `reports/tuning_short_term.md`:

| 策略 | 2024-07 → 2026-12(未参与调参) | 结论 |
|---|---|---|
| 快速轮动(4h,持有最强 1 个币) | 年化 +57.7% / 回撤 30.6% | **通过**,作为可选策略加入配置(默认关闭) |
| `momentum_burst` 短线动量 | 年化 −3.0% | 不采用 |
| `panic_rebound` 急跌反弹 | 年化 −22.1% / 回撤 49% | 不采用 |

加入快速轮动后,¥30 万组合在 2024-07 之后的回测从 18.6% / 22.3% 变为 24.0% / 22.3%,成交约多 20%。
启用方法:把它的 `enabled: false` 删掉 → 停止模拟盘 → `coinbot reset-state --mode paper` → 重新启动(新增策略需要重新分配资金)。

### 资金建议

Coincheck 每笔 BTC 订单至少 0.001 BTC(现价约 9,600 日元)。资金被分成很多份时,小额调仓会被跳过。
用 2020-12 → 2024-06 的数据、按**今天的**最小下单金额模拟 30 万日元的结果:

| | 不受最小量限制 | 30 万日元 |
|---|---|---|
| 组合(6 策略)年化 / 回撤 | 55.1% / 15.4% | 54.5% / 15.1% |
| `dip_buy` Sharpe / 回撤 | 1.06 / 6.1% | **0.61 / 12.7%** |
| `trend_slow` 年化 | 27.7% | 23.5% |
| 组合(5 策略,去掉 dip_buy) | — | 57.2% / 15.4% |

`dip_buy` 分批接回调,每批只有一万日元左右,30 万日元时它几乎无法按设计建仓,所以默认关闭,
它的资金按 4:3 分给两个趋势策略。资金到 60 万日元以上时,可以在配置里把它的 `enabled: false` 删掉重新启用。
启动时 `aggr_rotation` 会提示每个仓位约 2.5 万日元、接近最小下单量——它每次都是整仓换币,回测中不受影响,可以忽略。

### 自己写策略

继承 `coinbot.strategies.base.Strategy`,用 `@register` 注册,放进 `strategies/conservative/` 或 `strategies/aggressive/`:

```python
from coinbot.core.types import Style
from coinbot.strategies import indicators
from coinbot.strategies.base import Signal, Strategy, register

@register
class MyStrategy(Strategy):
    name = "my_strategy"
    style = Style.AGGRESSIVE
    default_timeframe = "4h"
    default_params = {"n": 20}

    @property
    def warmup_bars(self): return self.params["n"] + 1

    def prepare(self, frames):          # 只能用过去数据计算指标(会被自动检查)
        for df in frames.values():
            df["ma"] = indicators.sma(df["close"], self.params["n"])
        return frames

    def on_bar(self, ctx):              # 每根 K 线收盘后调用
        s = self.symbols[0]
        if ctx.price(s) > ctx.value(s, "ma"):
            return Signal({s: 1.0}, stops={s: ctx.price(s) * 0.9})   # 满仓 + 10% 止损
        return Signal.flat()
```

然后在 `config.yaml` 的 `strategies:` 里加一项即可,回测和实盘自动生效。

---

## 4. 风控

| 规则 | 默认值 | 触发后 |
|---|---|---|
| 稳健派单个 sleeve 回撤上限 | 15% | 该 sleeve 清仓,暂停 72 小时,之后以当前净值为新高点重新开始 |
| 激进派单个 sleeve 回撤上限 | 45% | 同上 |
| 组合总回撤熔断(kill switch) | 30% | **全部清仓并停止**,必须人工 `coinbot reset-halt` 才恢复 |
| 当日亏损上限(UTC 日) | 8% | 当天不再开新仓(止损/平仓照常) |
| 单笔订单上限 | 50 万日元 | 超出部分下一轮再执行 |
| 限价偏离保护 | 2% | 价格离最新成交价超过 2% 的订单拒绝发送 |
| 余额对账 | 每 30 分钟 | 账户实际余额 < 各 sleeve 记账合计 → 报警 |

所有数值都在 `config.yaml` 的 `risk:` 中可调。

---

## 5. 实盘(真钱)

1. **先跑模拟盘**至少 2–4 周,确认 `coinbot status` 里的行为符合预期。
2. 在 Coincheck「設定 → API機能」创建 API Key,**只勾选**:新規注文、未決済の注文一覧、
   注文のキャンセル、取引履歴、残高。**绝对不要勾选「送金」(提币)**。尽量设置 IP 白名单。
3. `cp .env.example .env`,填入 `COINCHECK_API_KEY` / `COINCHECK_API_SECRET`(`.env` 已在 .gitignore 中)。
4. `config.yaml` 中设置 `mode: live`,`capital_jpy`(日元)/ `capital_assets`(已有的币)设为你愿意交给 bot 管理的部分
   (账户里其余的资金和币不会被动)。启动时会检查账户余额是否足够,并列出每个子账户分到多少。
5. 启动:`uv run coinbot live --config config.yaml --live`,确认摘要后输入 `YES`。

实盘需要**同时**满足:配置 `mode: live` + 命令行 `--live` + 环境变量中的 API Key + 手动输入 YES,
任何一个缺失都不会下真实订单。paper 和 live 的状态文件分开存放(`state/paper/`、`state/live/`)。

### 24 小时运行

bot 需要一直运行才能执行止损。推荐放在 VPS(例如东京区域)上:

```ini
# /etc/systemd/system/coinbot.service
[Unit]
Description=coinbot
After=network-online.target

[Service]
WorkingDirectory=/home/you/invest
ExecStart=/home/you/.local/bin/uv run coinbot live --config config.yaml --live --yes
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
```

在 Mac 上临时运行可以用 `tmux` 或 `caffeinate -i uv run coinbot paper --config config.yaml`。
程序崩溃或重启后会从 `state/<mode>/state.json` 精确恢复。

### 通知

`config.yaml` 中设置 `notify_webhook_url`(Discord 或 Slack 的 Incoming Webhook),
成交、止损、风控事件、连续报错都会推送。

---

## 6. 数据与成本假设

- **历史数据**:bitbank 公开 API 的 JPY 1 小时 K 线(BTC/XRP 自 2019-01,ETH 自 2020-05,SOL 更晚)。
  Coincheck 自身的 K 线接口只能取最近 300 根,所以实盘时用 bitbank 历史 + Coincheck 最新 K 线拼接,
  并把 Coincheck 的 K 线持续保存到本地,逐步积累交易所原生数据。两家交易所价格差通常在 0.1% 左右,只影响指标预热。
- **手续费**:Coincheck 交易所目前 BTC/ETH/XRP/SOL 等的 maker/taker 手续费为 0%
  (ETC 等少数币种 taker 0.1%)。实盘时 bot 会通过 API 读取你账户的实际费率。
- **滑点**:回测按每边 5bp(XRP/SOL 10bp)计算,并做了 15bp + 0.1% 手续费的压力测试。
- **最小下单量**:BTC 0.001、ETH 0.01、SOL 0.01、XRP 1,且每笔至少 500 日元。
  回测按同样的最小量跳过过小的订单(与实盘一致)。约 30 万日元用默认的 5 个策略即可,见「资金建议」。

---

## 7. 测试

```bash
uv run pytest -q
```

覆盖:签名/nonce、下单参数映射、模拟交易所撮合、K 线拼接、策略无未来函数(causality)检查、
回测引擎成交时点/止损/风控、净额执行、指标计算等。
