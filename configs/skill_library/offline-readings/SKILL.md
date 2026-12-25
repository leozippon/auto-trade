# 离线读数：先核对，再只用它能说明的部分

自己写的脚本、离线组合与筛选没有回测合同兜底：一处解析或索引错误会安静地给出一个看起来合理的数，之后的取舍全建在它上面。离线读数用来否决想法、给候选排序；量级与测试哪个候选只看宿主的正式验证。

## 先核对

- 写解析之前先跑一次原始命令、看几行真实输出，不凭印象假定格式。
- 据离线网格、排名或统计量提交批次之前，用一条独立实现的路径重算所选点及其相邻两点。子代理交回的数也一样：核过再写进 `hypothesis` 或 `reason`，还没交回的数不先写。
- 离线引擎先对上一个已验证节点再用：用候选自己的打分与下单函数，在该节点的前几个复核日重算名单与订单，逐笔对照它 `result_ref` 记录里的 `executions`。对不上先修引擎，不读它的收益。
- 事后离线重算某一天的分数，要用不晚于这一天的最近一次重训留下的快照。同一场回放里各次 `fit` 共用一个 `context.state_dir`，后一次重训覆盖同一份状态文件；读已被盖掉的共享文件，分数、相关和篮子收益会悄悄改变，而与模型无关的列不变，行数上看不出来。所以每次重训结束就把这次真正写进共享路径的权重按决策日另存；沿上一次模型续训的，要按同样的顺序重跑，重算的分数与验证值和当时记下的一致，这次重放才可信。
- 在研究期末视图上模拟开盘前决策（如 `08:00` 或集合竞价后 `09:26`）时按下面截断。`09:26` 决策可合法读取当日 `09:26:00` 的 `auction.parquet`、`08:55` 的 `kpl_list` 与 `09:07` 的前一日 `margin` / `margin_detail`；`anns_d` 已按 `ann_date` 的 `23:15` 统一对齐到次日开盘前。不要手拼时间字符串去和 `available_at` 比：格式差一个字符，字典序比较就会放进未来的行而不报错。

```python
import pandas as pd


def visible(frame, inference_at):
    """Rows a pre-open decision (08:00 or 09:26) at inference_at sees."""
    at = pd.Timestamp(inference_at).tz_convert("Asia/Shanghai")
    if "available_at" in frame.columns:
        return frame[pd.to_datetime(frame["available_at"], utc=True) <= at]
    return frame[frame["trade_date"] < at.strftime("%Y%m%d")]
```

## 用 `/mnt/tools/screen.py` 与 `/mnt/tools/sim_portfolio.py` 先做成本感知内环筛选

- 先用 `/mnt/tools/screen.py --signal ... --horizons 5,10,20 --boards main,gem` 检查动态逐日 PIT 股票池与非 ST 过滤后的多期 IC、`ic_ind_size_neutral`（动态逐日 PIT 申万一级行业 + 市值中性化）与各持有期的换手估计（`rebalance_turnover_est`），不要把研究期末静态 `universe.parquet` 的名称和行业倒推回早年。
- 信号通过初筛后，在调用 `validate` 前先跑 `/mnt/tools/sim_portfolio.py --signal ... --capital 200000 --top-k 12 --buffer-k 20 --rebalance-days 10 --boards main,gem`（可选 `--vol-target` 与 `--max-exposure`）：它在十秒内按 20 万账户真实规则（100 股整手、5 元最低佣金、双边滑点、2023-08-28 前后印花税、T+1 与涨跌停限制）仿真整个研究期。20 万资金若分散持仓 40–50 只并高频调仓，单笔几千元会反复触发 5 元最低佣金（`min_commission_floor_excess_bps_yr`），每年多损耗数百 bps；集中在 10–15 只持仓、配合排名缓冲带（`--buffer-k 20`）与 5–15 日调仓周期能显著压低费用拖累，同时在 `sim_portfolio.py` 里同时核查可投板块基准净超额 IR、多空零偏的 Long-Only DGTW（规模×价值×换手 3×3×3 特征格）选股 IR 与剔除极端季度后的 `trimmed_net_excess_ir` / `trimmed_dgtw_ir`。

## 能说明什么

- 秩与符号能迁移到宿主；水平只有在离线组合跑的就是登记的构造（持仓数量、保留带、行业上限、按组合定的单股预算与整手、ST 过滤、换名上限）、又用宿主的量尺时才可比，而且仍只是一次有噪声的抽样。整组合重排的前 N 名只能作标明了的诊断。
- 宿主的量尺（系统提示的「读数」，定义在运行事实 `acceptance_rules`）与常见的离线读数不是一回事：
  - `/mnt/tools/screen.py` 的 `top_excess` 减的是当日被打分名字的等权均值，不是随机选股对照组合；组合带强规模倾斜时两者可以符号相反。
  - 宽池的 rank IC 是整池的排序，几十个持仓以内的集中组合只持有最前面一小截：先看 `top_excess` 的 t 与 hit，IC 显著不等于前几名有边际。
  - 换手、仓位不同的腿（例如每期重新打乱的 `c_shuf`，保留带留不住随机名次）在主动读数上可比，因为对照组合按各腿自己的成交骨架抽；在账户收益与 `book.excess_vs_benchmark` 上不可比。
- 离线门只能否决：命中就省下一次 `validate`（每步有限额）；没命中不是边际的证据。
- 静态 `universe.parquet` 与动态 `universe_history.parquet`：`/mnt/snapshot/universe.parquet` 只有视图锚点那一版，新构建的快照与回放槽同时提供按月演进的 `universe_history.parquet`（回放中的 `asof_dir/universe` 也按月刷新），`screen.py` 与 `sim_portfolio.py` 会按交易日动态过滤 PIT 上市、非 ST 与行业归属，自写离线脚本也应使用逐日 PIT 口径而非静态末期标签。
