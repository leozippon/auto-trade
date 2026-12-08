# 参考文献：主张、代码里有什么、与本账户的差别

这是包作者对五份参考的摘要，供会话快速定位；数字都标了出处，以 `refs/papers/<slug>/paper.pdf` 为准（`paper.txt` 是双栏排版的抽取，正文与公式会交错）。包作者无法核实的地方标为「未核实」。策略能导入什么以合同 `output/README.md` 的 Runtime restrictions 为准，下面只说每份参考需要、而镜像里缺的或有的包。

五份参考共同的差别，各节不再重复：它们的账户可以做空或带杠杆、仓位连续、成本按比例（或二次），没有手数、最低佣金与 T+1；本臂是 20 万元的只做多现金账户，按 100 股一手成交，佣金有 5 元下限，当天买的当天卖不掉，每个决策日开盘前用前一交易日的数据决定一次，闲置现金没有利息。

## Lim、Zohren、Roberts：Deep Momentum Networks

引用：Bryan Lim、Stefan Zohren、Stephen Roberts，Enhancing Time Series Momentum Strategies Using Deep Neural Networks，The Journal of Financial Data Science，2019 年秋（期刊信息按 arXiv 页面，卷与页未核实）；带的是 arXiv 1904.04912v3（2020-09-27）。arXiv 的非独占分发许可，没有给读者的许可，私用研究副本。

问题：时间序列动量策略要分别指定趋势估计与仓位规则；作者让网络一步输出仓位，直接按策略的夏普比率训练（第 III、IV 节）。

式子（照论文抄，记号同论文；第 III 节与第 VI 节）：

- 策略收益（式 1）：r_{t,t+1} = (1/N_t) Σ_i X_t^(i) · (σ_tgt / σ_t^(i)) · r^(i)_{t,t+1}，X_t^(i) ∈ [−1, 1] 是仓位，σ_tgt = 15%（年化），σ_t^(i) 是 60 天跨度的指数加权日收益标准差。
- 直接输出（式 14）：X_t^(i) = f(u_t^(i); θ)，输出层是 tanh。
- 收益损失（式 15）：L_returns = −μ_R = −(1/M) Σ_Ω R(i, t)，R(i, t) = X_t^(i) · (σ_tgt / σ_t^(i)) · r^(i)_{t,t+1}，Ω 是全部资产与日期的样本，M 是样本数。
- 夏普损失（式 16）：L_sharpe = −μ_R · √252 / √( (Σ_Ω R(i, t)²) / M − μ_R² )。
- 换手（式 34）：ζ_t^(i) = σ_tgt · | X_t^(i) / σ_t^(i) − X_{t−1}^(i) / σ_{t−1}^(i) |。
- 扣费收益（式 35）：r̃_{t,t+1} = (σ_tgt / N_t) Σ_i ( (X_t^(i) / σ_t^(i)) · r^(i)_{t,t+1} − c · | X_t^(i) / σ_t^(i) − X_{t−1}^(i) / σ_{t−1}^(i) | )，c 是成本常数；把 r̃ 放进夏普损失训练，就是作者说的换手正则（第 VI.A 节）。

设定（第 V 节）：88 个比例调整的连续期货合约（Pinnacle Data CLC），价格 1990 到 2015；每 5 年用到那时的全部数据从头重新校准（含超参搜索），权重在之后 5 年固定，测试 1995 到 2015；训练用 90%、最近的 10% 作验证，Adam，最多 100 个 epoch，验证损失 25 个 epoch 不降即停；TensorFlow 的 Keras。输入是 1 天、1、3、6、12 个月的波动归一化收益与几组 MACD 指标。

数字：

| 出处 | 内容 | 读数 |
|---|---|---|
| 图表 2（原始信号输出，不计成本） | 夏普比率：多头持有 / 收益符号 / MACD / 按夏普训练的 LSTM | 0.738 / 1.192 / 0.976 / 2.804 |
| 图表 3（组合缩放到 15% 波动） | 同上 | 0.759 / 1.392 / 1.111 / 2.907 |
| 图表 6a 与正文 | 机器学习模型的换手约是多头持有的 10 倍 | — |
| 图表 7 与正文 | 多数机器学习模型在成本 4 bp 以内仍赚钱；按夏普训练的 LSTM 在 2 到 3 bp 以内仍领先基准 | — |
| 图表 8（c = 10 bp，组合缩放） | 夏普比率：多头持有 / 收益符号 / MACD / LSTM / LSTM 加换手正则 | 0.628 / 0.861 / 0.719 / −5.313 / 0.912 |

代码：作者没有公开代码。DeePM 的仓库里有一份 PyTorch 的重写（见末节），本包没带。这里需要的只是上面几个式子，镜像里的 torch 就够。

与本臂的差别：论文是时间序列的，每个资产一个 [−1, 1] 的多空仓位、按波动缩放，资产之间不争同一笔钱；本臂是横截面的，几千只股票分一份只做多的资金，权重之和不超过 1，余下是现金。论文的成本对每单位换手是同一个常数，处处可导（除零点）；本账户的成本有按比例的部分，也有 5 元下限这个固定部分，加上按手取整，都不可导，要么近似进损失、要么留在损失之外，后者训练的账户与回放的账户就不是同一个。论文的收益是收盘到收盘，本臂的单在开盘或日内成交，收益要从成交价算起。

## Imaki 等：No-Transaction Band Network

引用：Shota Imaki、Kentaro Imajo、Katsuya Ito、Kentaro Minami、Kei Nakagawa，No-Transaction Band Network: A Neural Network Architecture for Efficient Deep Hedging，Journal of Financial Data Science 5(2):84–99，2023，doi 10.3905/jfds.2023.1.125；带的是 arXiv 2103.01775v1（2021-03-02）与它的 LaTeX 源码（`tex/`）。arXiv 非独占许可。

问题：深度对冲里，下一步该怎样调取决于现在的仓位（作者叫它 action dependence），普通前馈网络很难训到最优（第 1 节）。

方法（第 4 节式 12、图 1b）：网络从特征输出两个宽度，加减到无摩擦的目标（这里是 Black–Scholes delta）上得到带的下沿与上沿，下一期仓位是把上一期仓位夹进带里：δ_{t+1} = clamp(δ_t, b_l, b_u)。命题 4.1：在比例成本下，对二阶可导的效用与足够光滑的收益，最优对冲就是不交易带策略；作者说论证可以按 Whalley–Wilmott（1999）与 Zakamouline（2006）推广到固定成本（论文里没有证明，也没有实验）。训练技巧（第 4.1 节）：夹住的区域梯度为零，可以给一点斜率；下沿高于上沿时取两者的中点。

设定（第 5 节）：几何布朗运动，S0 = 1，σ = 20%，期限 30/365，每天一步；成本 c 取 0 与 exp(k)，k = −10.00 到 −5.00 每 0.25 一档，共 22 档；4 层、每层 32 个单元的 ReLU 网络；每次模拟 5 万条路径；损失是 λ = 1 的指数效用（熵风险）；Adam；每个组合 1,000 次模拟（即 1,000 次更新）；PyTorch。数据是模拟的，`sources.json` 的 `data_end` 为 null。

数字（附录 B 表 B1、B2，五个种子的均值与误差；图 2 到 4）：

| 成本 c | 带网络的价格 | 前馈网络 | 渐近解 |
|---|---|---|---|
| 0.000912 | 0.022571 ± 0.000022 | 0.022694 ± 0.000039 | 0.022742 ± 0.000017 |
| 0.002479 | 0.022675 ± 0.000032 | 0.023066 ± 0.000068 | 0.023415 ± 0.000024 |

成本从 0.001503 起带网络的价格停在 0.022675：它学会了不对冲（图 3）。带网络在不到 100 次模拟内到达最优，前馈网络 1,000 次也没收敛（图 4）。回望期权（表 B3、B4，图 5、6）的顺序相同。

作者代码（提交 c061a1a673a8，2021-05-25，MIT）：

| 位置 | 内容 |
|---|---|
| `utils.py` | `european_option_delta`、`clamp`（带张量上下沿，上沿低于下沿时取中点）、`MultiLayerPerceptron`（默认 4 层 32 单元）、`generate_geometric_brownian_motion`、`entropic_loss`、`to_premium`；都带 doctest |
| `main.ipynb` | `european_option_payoff`、`lookback_option_payoff`、`compute_profit_and_loss`（按比例成本扣仓位变化）、`NoTransactionBandNet`、`FeedForwardNet`（把上一期仓位当输入、tanh 后加到 delta 上）、`fit`、`evaluate_premium`（20 次模拟的均值）；`N_PATHS = 50000`，`N_EPOCHS = 200`，例子用成本 1e-3、种子 42 |

笔记本里存着作者那次运行的输出（在作者的 GPU 上 200 次更新各用约 11 到 14 秒）：欧式期权的价格，带网络 0.022544、前馈网络 0.022771（低 0.997%）；回望期权 0.018293 对 0.018819（低 2.797%）。注意笔记本默认 200 次更新，论文是 1,000 次。笔记本的 JSON 里约 1.5 MB 是四张嵌入的图（base64），读代码时跳过 `outputs`。

依赖：`utils.py` 与模型只要 torch。笔记本另外导入 matplotlib 与 seaborn（镜像里没有）和 tqdm（镜像里有，但不在策略能导入的范围），所以整本跑不起来，去掉画图的格之后定义与训练的格可以在会话里跑；进策略要把带的那一层移进 `output/`。

包作者的核对：把 `utils.py` 与上面几格照抄成一个脚本，在本机 8 个 CPU 线程上跑（作者是 GPU，随机数序列不同）：doctest 的三个 delta 为 0.4497、0.5126、0.5752；成本 1e-3、200 次更新、种子 42，欧式期权带网络 0.022597、前馈网络 0.022822（低 0.989%），回望期权 0.018377 对 0.018726（低 1.865%）。四个价格与笔记本存下的输出各差 5 × 10⁻⁵ 到 9 × 10⁻⁵，带网络两次都更低；回望期权的差距比作者那次小。换一条随机数序列就动 10⁻⁴ 量级，与表 B4 在成本 0.001 附近的种子误差（最大约 ±1.5 × 10⁻⁴）相当。每个期权约四分钟。

与本臂的差别：论文只有一个标的、仓位连续、只有比例成本，带围着一个已知的无摩擦目标（delta）；本臂的无摩擦目标正是信号要估的东西，带要围着模型自己的目标权重，几千只股票的权重还要共用一份资金。能移过来的是这一层的形状：每只股票由特征给出目标与上下沿，上一期的权重夹进去，因此输出不必把上一期的持仓当输入，训练不受 action dependence 之苦。

## Gârleanu、Pedersen：带可预测收益与交易成本的动态交易

引用：Nicolae Gârleanu、Lasse Heje Pedersen，Dynamic Trading with Predictable Returns and Transaction Costs，Journal of Finance 68(6):2309–2340，2013，doi 10.1111/jofi.12080。带的是 NBER Working Paper 15205（2009 年 8 月），可能与期刊版不同；版权页写明保留全部权利、允许注明出处后引用不超过两段，没有给读者的许可，私用研究副本。

主张与式子（第 II、III 节）：目标（式 4）是折现的 x_t′ r_{t+1} − (γ/2) x_t′ Σ x_t − (1/2) Δx_t′ Λ Δx_t，成本是二次的（价格冲击）。命题 2：最优持仓 x_t = x_{t−1} + Λ⁻¹A_xx (aim_t − x_{t−1})（式 7），在 Λ = λΣ 的假设 A 下交易速率是标量 a/λ < 1（式 9：a = [−(γ(1−ρ) + λρ) + √((γ(1−ρ) + λρ)² + 4γλ(1−ρ)²)] / (2(1−ρ))），即 x_t = (1 − a/λ) x_{t−1} + (a/λ) aim_t（式 10），速率随成本 λ 下降、随风险厌恶 γ 上升。命题 3：瞄准组合是当前 Markowitz 组合与未来瞄准组合期望的加权平均（「瞄在目标前面」）。命题 4(ii)：Φ 为对角时 aim_t = (γΣ)⁻¹ B (f_t^1 / (1 + φ_1 a/γ), …, f_t^K / (1 + φ_K a/γ))′（式 14 的特例），衰减快（φ 大）的信号被压得更多。

实证（第 VI 节）：15 个流动性好的商品期货，1996-01-01 到 2009-01-23；用过去 5 天、1 年、5 年的滚动夏普比率作因子，对日价格变化做混合面板回归（式 31：系数 10.32、122.34、−205.59，样本内回归，作者自己说更真实的做法是滚动的样本外回归）；因子的均值回复（式 32）0.2519、0.0034、0.0010，半衰期 2.4、206、700 天；γ = 10⁻⁹，ρ = 1 − exp(−0.02/260)，λ 按冲击估计取各合约的中位数 5.0 × 10⁻⁷（均值 8.4 × 10⁻⁷），高成本情形取 10 × 10⁻⁷；成交量数据是 2010 年 12 月的，所以 `data_end` 记为 2010-12-31。

表 II（年化夏普比率，扣费前 / 扣费后）：

| 策略 | 基准成本 | 高成本 |
|---|---|---|
| Markowitz（不计成本的最优） | 0.83 / −9.84 | 0.83 / −10.11 |
| 动态最优 | 0.62 / 0.58 | 0.58 / 0.53 |
| 静态优化（向 Markowitz 组合走固定比例），扣费后最好的一档 | 0.58 / 0.46（3%），0.52 / 0.46（2%） | 0.52 / 0.39（2%） |

作者的解释：动态策略的优势在于给衰减快的 5 天信号更小的权重，而静态策略只能控制总的交易速度（第 VI.C 节）。

代码：没有。

包作者的核对（numpy，本机）：按上面的参数，式 9 给出 a/λ ≈ 0.0437，即每天向瞄准组合走约 4.4%，差距的半衰期约 15.5 天。在一个单资产的模拟上（三个因子按式 32 的速率做 AR(1)、平稳方差取 1，期望收益按式 31 的系数，Σ 取第 VI.B 节里汽油的日价格变化标准差 1,340 美元的平方，Λ = λΣ，两百万天，所有策略用同一组路径），式 4 的平均目标值：动态策略 1.5049 × 10⁷，静态的 1% 到 10% 各档在 1.389 × 10⁷ 到 1.5006 × 10⁷ 之间（最好的是 4%），不计成本的 Markowitz 为 −1.730 × 10⁷。动态策略只比最好的静态档高约 0.3%，所以这项核对要用长模拟与同一组路径。

与本臂的差别：闭式解依赖二次成本。本账户在几千元一只的规模上，起作用的是按比例的成本与 5 元下限这个固定成本，二次冲击几乎为零；比例与固定成本下理论给的是带（下面引用的 Liu 2004），不是固定的部分速率。按固定比例部分调整的小额交易在这里会撞上 5 元下限（一笔 1,000 元的调整单边约 55 bp）。能移过来的是两个想法：按衰减给信号加权，以及不必一次调到目标。

## Boyd 等：Markowitz Portfolio Construction at Seventy

引用：Stephen Boyd、Kasper Johansson、Ronald Kahn、Philipp Schiele、Thomas Schmelzer，Markowitz Portfolio Construction at Seventy，Journal of Portfolio Management 50(8):117–160，2024，doi 10.3905/jpm.2024.50.8.117；带的是 arXiv 2401.05080v1 与 LaTeX 源码。arXiv 非独占许可。

方法（第 2 到 4 节）：交易成本是买卖价差的一半乘 |z| 加冲击项 |z|^{3/2}（第 2.4 节），换手 T = ‖z‖₁/2 ≤ T_tar（式 9），另有权重、现金、杠杆与单笔交易的上下限和最坏情形的风险上限；风险、杠杆与换手的上限可以改成按优先级加权的罚项（软约束，第 4.2 节）。第 4.3 节：整股数、持仓只数、最小非零权重这类约束让问题非凸，混合整数求解可能把秒级的问题拖到分钟级；组合规模很小时，把股数四舍五入不再无害。

设定（第 5.1 节）：S&P 100 里全程有数据的 74 只股票，复权收盘价 2000-01-04 到 2023-09-22（有幸存者偏差，作者自己说只看方法之间的相对差别）；收益预测是合成的：未来一周的真实收益加噪声，信息系数 0.15，即预测里含未来收益，作者说表现「不应视为可实现的」；协方差是半衰期 125 天的指数加权；按收盘价调仓，买按卖价、卖按买价，现金与融资按联邦基金利率计息；500 天热身、1,250 天初始化参数之后，4,436 天（约 17 年）作评估。

表 1（年化收益 / 波动 / 夏普 / 换手 / 杠杆 / 最大回撤）：

| 策略 | 读数 |
|---|---|
| 等权 | 14.1% / 20.1% / 0.66 / 1.2 / 1.0 / 50.5% |
| 基本 Markowitz | 3.7% / 14.5% / 0.19 / 1145.2 / 9.3 / 78.9% |
| 只加换手上限（T_tar = 25） | 19.0% / 11.8% / 1.54 / 26.1 / 6.5 / 25.0% |
| Markowitz++（全部约束与罚项） | 38.6% / 8.7% / 4.32 / 28.0 / 1.8 / 7.0% |
| 每年调参的 Markowitz++ | 41.8% / 8.8% / 4.65 / 38.6 / 1.6 / 6.4% |

参考代码（提交 db09a5c9e36c，2026-06-20，Apache-2.0；`data/`、`experiments/tuning_results/` 与 `.github/` 已剥离）：

| 位置 | 内容 |
|---|---|
| `experiments/markowitz.py:63-115` | `markowitz()`，论文的代码清单：上面的目标与约束，用 cvxpy 求解 |
| `experiments/backtest.py` | 回测器，读剥掉的 `data/` |
| `experiments/taming.py` | 表 1 从基本 Markowitz 到加各项约束的序列 |
| `experiments/tuning_utils.py`、`tuning_*.py` | 软约束版本（`markowitz_soft`）与逐年调参 |
| `experiments/utils.py` | `synthetic_returns`（第 5.1 节的合成预测）与 `generate_random_inputs`（固定种子 1 的随机均值、载荷与因子协方差，供计时用） |
| `experiments/scaling_*.py` | 在随机输入上给求解器计时 |

依赖：每个求解文件都要 cvxpy（`utils.py` 在文件头就导入它），另有 loguru、matplotlib，多数实验要 MOSEK 许可，uv 的脚本块要 Python 3.12 以上；这些镜像里都没有，镜像是 3.11。所以 `experiments/` 里没有一个文件能在会话里运行，回测还要剥掉的数据。`generate_random_inputs` 只有几行 numpy，可以照抄。

移植：去掉冲击项与做空、杠杆（本账户没有），带比例交易成本、换手上限、权重与现金上下限和线性暴露约束的问题是一个线性规划；再加上按手取整与 5 元下限（每只一个是否交易的 0/1 变量），是一个混合整数规划；二次或锥形式的风险上限要自己写解法，或者换成线性的替代（例如对若干情景的平均绝对偏差）。

与本臂的差别：100 万美元、74 只大盘股、按收盘价与真实价差成交、可以做空并有利息；本臂每天的截面有几千只，规模小到手数与最低佣金都起作用。表 1 的收益来自含未来信息的合成预测，只能读方法之间的相对差别。

## Yang 等：Qlib（TopkDropout）

引用：Xiao Yang、Weiqing Liu、Dong Zhou、Jiang Bian、Tie-Yan Liu，Qlib: An AI-oriented Quantitative Investment Platform，arXiv 2009.11189v1（2020-09-22），没有期刊版。论文介绍平台，没有讲 TopkDropout，它的评估是数据读取速度，所以 `data_end` 为 null。arXiv 非独占许可。带它是为了它的策略代码：A 股机器学习论文的组合层几乎都是这一条规则。

代码（提交 543552324638，2026-10-08，MIT；只留 `LICENSE`、`qlib/strategy/` 与 `qlib/contrib/strategy/` 共 12 个文件，其余 654 个剥掉）：

- `TopkDropoutStrategy`（`qlib/contrib/strategy/signal_strategy.py:74-295`）：参数 `topk`、`n_drop`、`method_sell` 与 `method_buy`（默认 `bottom` 与 `top`）、`hold_thresh`（最短持有天数，默认 1）、`only_tradable`、`forbid_all_trade_at_limit`（默认 True，作者自己在 `:79` 的 TODO 里说 False 才合乎现实）。选股（`:196-230`）：把持有的名字与最好的未持有名字放在一起排序，在合起来的末尾 `n_drop` 名里的持有名字卖掉，再买足 `topk` 只；这一段只用 pandas。买入的钱是卖完之后的现金乘 `risk_degree`（默认 0.95，`:31`）再平分给要买的名字（`:265`），按交易单位取整（`:285`）；持有的名字从不再平衡，权重随价格漂移。`n_drop` 等于 `topk` 时，每步持有的正好是当天分数最高的 `topk` 只，即朴素形式的成员（包作者把这一段照抄、在 300 只随机分数上跑了两个 `topk` 各 500 天，没有一天例外）；`n_drop` 小于 `topk` 才是排名缓冲。
- `SoftTopkStrategy`（`cost_control.py`）：每只的目标权重是 `risk_degree / topk`，每步单只的权重变化不超过 `trade_impact_limit`，是一个限制换手的再平衡。
- `PortfolioOptimizer`（`optimizer/optimizer.py`）：用 `scipy.optimize.minimize` 解最小方差、均值方差、风险平价与反波动率权重；`EnhancedIndexingOptimizer`（`optimizer/enhanced_indexing.py`）在总换手上限与对基准、因子的偏离约束下最大化主动收益，要 cvxpy。

Qlib 的 A 股基准配置（`examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml:18-30`：`topk` 50、`n_drop` 5、账户 1 亿元、按收盘价成交、买入成本 5 bp、卖出 15 bp、最低 5 元）没有带，要引用就按上面的提交引用。

依赖：每个模块都导入 Qlib 自己的回测、数据与日志模块（没带，镜像里也没有 Qlib），所以都不能运行，是读的参考；移植就是在策略自己的持仓与订单上重写这条规则。

与本臂的差别：那些论文里它跑在 1 亿元、按收盘价成交的账户上，最低 5 元几乎不起作用；在 20 万元、开盘成交的账户上，`n_drop` 与最低佣金、手数一起决定每次换几只、每只多少钱。

## 引用而未带副本

| 文献 | 为什么没带 |
|---|---|
| Kieran Wood、Stephen J. Roberts、Stefan Zohren，DeePM: Regime-Robust Deep Learning for Systematic Macro Portfolio Management，arXiv 2601.05975v1（2026-01-09）；代码 `kieranjwood/deepm`，提交 94aa148295d9，MIT。按一个平滑的最差窗口效用、把成本放进目标端到端训练 50 个期货的仓位 | 它的评估期是 2010 到 2025 年（表 1 的标题），超出了包里论文数据不得晚于的界限，所以不能带；按扣费后收益训练的目标由 Lim 等代表 |
| Hong Liu，Optimal Consumption and Investment with Transaction Costs and Multiple Risky Assets，Journal of Finance 59(1):289–338，2004：固定与比例成本下（资产不相关时）每个资产的金额保持在一个带里（按摘要，未读全文） | 没有找到经授权的免费副本 |
| Robert Novy-Marx、Mihail Velikov，A Taxonomy of Anomalies and Their Trading Costs，Review of Financial Studies 29(1):104–147，2016：买入与持有用不同的排名门槛（buy/hold spread）是最有效的简单降本办法（按摘要） | 美国月度数据上的排名缓冲证据，本臂的问题是与信号一起学的构建，不是排名缓冲本身 |
| Theis Ingerslev Jensen、Bryan Kelly、Semyon Malamud、Lasse Heje Pedersen，Machine Learning and the Implementable Efficient Frontier：用学到的瞄准组合加 Gârleanu–Pedersen 的交易速度 | 仓库没有许可；它的二次冲击成本在本账户的规模上退化为一次调到位 |
| Y. Wang、T. Hasuike，Decision-Induced Ranking Explains Prediction Inflation and Excessive Turnover in SPO-Based Portfolio Optimization，arXiv 2605.01176：按决策损失训练会抬高预测与换手，截断、缩放与部分调整能稳住它（按摘要，未读全文） | 没有代码 |
