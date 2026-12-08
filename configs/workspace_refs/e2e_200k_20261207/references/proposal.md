# 所有者的提案：怎样交易与信号、模型一起研究

所有者的指示，原文一字未改。

2026-12-06：

> Design the next round of Packs (2–3 arms) to run under the updated harness (`fd2fad36`). Do NOT repeat or contradict session procedure in Pack text—keep procedure solely in the system prompt.
> Make **how a strategy trades** a first-class research focus, not just cross-sectional stock ranking. Almost every strategy so far has been a fixed-cadence, always-invested, equal-weight Top-N ranker trading at the 09:30 open. Actively explore and design arms around:
> - Execution mechanics already supported by `DailyBroker` (`open` / `close` / `intraday` VWAP / `intraday` with `limit_price` zero-slippage limit orders, and 30-minute bar timing);
> - Dynamic exposure & cash management (regime/volatility scaling, drawdown control) and turnover-/cost-aware portfolio construction (conviction sizing, entry/exit hysteresis buffers, holding-period & exit/stop-loss rules), evaluated with clean same-signal controls against naive 09:30 equal-weight Top-N;
> - Fresh open-source papers/repos focused on **trading policy, portfolio construction, dynamic allocation, or execution-aware investing** (rather than yet another pure cross-sectional score predictor), plus an open-ended arm if useful to verify that the fixed harness now drives deep research and proper budget utilization.

2026-12-08，对上面这条的决定：

> Do NOT split trading mechanics into separate standalone experiments: How a strategy trades (order session/limit pricing, rebalancing/sizing, cash/regime exposure, exit rules) should be explored as an integral part of each experiment itself, not carved out into separate dedicated experiments on a fixed reference signal.

> Keep the `open` arm (and feel free to pair it with other full strategy-research arms / fresh paper Packs) where every experiment explores both signal/modeling and trading/execution together under the updated harness, using a plain-form control leg inside its own `validate` batches to evaluate trading improvements.

---

## 术语对照：提案的词在本臂里指什么

上文是所有者的原话。12 月 8 日的决定排除了 12 月 6 日那条指示的一种读法（在一个固定的参考信号上单独研究交易），所以本臂按两条合起来读：交易方式是研究的一等对象，并且与信号、模型一起研究。本臂选的文献都在「模型直接输出持仓、按扣费后的收益训练」这一条线上：它们讲的不是又一个打分器，而是从分数到持仓的那一步怎样学、怎样计入成本。右列说明所指，以及什么算满足、什么不算，不规定做法；`refs/README.md` 的问题与对照按这张表读。

| 提案里的词 | 本臂里的所指 | 什么算满足、什么不算 |
|---|---|---|
| how a strategy trades … a first-class research focus | 模型的输出就是持仓或交易，交易方式本身是被训练的对象 | 算：构建（换手、手数、成本）进了训练目标或与信号一起拟合。不算：只换打分器，交易照旧是等额的 Top-N |
| explored as an integral part of each experiment itself; explores both signal/modeling and trading/execution together | 信号、模型与构建在同一个候选里一起研究、一起训练 | 算：信号与构建一起改、一起训。不算：把信号固定成一份参考打分，只研究交易；也不算先训好打分器、事后接一条交易规则（那是 README 问题 3 的两步法对照） |
| turnover-/cost-aware portfolio construction (conviction sizing, entry/exit hysteresis buffers, holding-period & exit/stop-loss rules) | 本臂的核心：不交易带、部分调整、按手数与 5 元下限的分配、按信心定的仓位，由模型学出或与信号一起设计 | 算：这些规则的参数按本账户扣费后的收益与信号一起定。不算：在研究年上手挑的缓冲宽度或持有天数 |
| Execution mechanics already supported by `DailyBroker` | 合同 `output/README.md` 的 Orders 一节：`open`、`close`、`intraday`（全天均价）与带 `limit_price` 的日内限价单。提案说的 zero-slippage 现在只对开盘没触及、按限价成交的单成立；开盘就满足限价的单按开盘价加滑点成交。提案说的三十分钟线择时：线只作特征，开盘前只看得到前一交易日的，不给订单定价，也不产生盘中决策 | 算：用到的时段与限价各自相对朴素形式读过，训练用的收益按所选时段的成交价算。不算：把一触即成的被动限价当成真实可得，不写成交率 |
| Dynamic exposure & cash management | 输出里可以有现金一格；现金没有利息 | 算：暴露的变化相对朴素形式（不择时、不调现金）读过。不算：只看账户回撤变小，不看少赚了多少 |
| clean same-signal controls against naive 09:30 equal-weight Top-N; a plain-form control leg | README 定义的朴素形式：候选自己的分数，同只数、同日历节奏，每只等额，09:30 开盘进出，此外什么都不做；读 `versus_control` | 算：每个交易结论都有同一个模型、同一份分数的朴素形式作对照。不算：拿另一个模型的分数做的 Top-N 作对照，那样选股的差也混在里面 |
| Fresh open-source papers/repos focused on trading policy, portfolio construction, dynamic allocation, or execution-aware investing | Lim 等（按夏普训练、输出仓位）、No-Transaction Band 网络、Gârleanu–Pedersen、Markowitz++ 与它的参考代码、Qlib 的 TopkDropout；DeePM 只引用 | 都在 `refs/papers/` 与 `refs/references/claims.md`；能移植的是做法与代码的形状，它们的数字都不来自 A 股小账户 |
| Do NOT repeat or contradict session procedure in Pack text | 本包只写方向、事实、对照与记录 | 会话怎样推进只在系统提示里 |
