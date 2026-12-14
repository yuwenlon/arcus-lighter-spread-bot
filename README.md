# Arcus × Lighter RH 差价套利机器人

> 本仓库为私有备份库。密钥、token、交易数据库、日志、盈亏快照**不入库**（见 `.gitignore`），
> key 只存在运行机器的 600 权限文件里，config 里只有 key 文件路径和环境变量名。
>
> 当前双机器人实盘（同一套代码、不同 config）：
> - **机器人1 · 主账户**：`config.json`，双向，阶梯 3/5/7 bps，每档 $100/腿
> - **机器人2 · 子账户**：`config.bot2.json`，只做 SHORT，阶梯 4/6/8 bps，每档 $80/腿
> - `tg_push.py`：Telegram 开平仓/异常推送（独立 watcher，不改 bot 本体）
>
> 部署概要：Altare 上 `/root/spread-bot/`，两边 5x 全仓；重启只在空仓时做
> （bot 不恢复持仓，启动发现孤腿会市价平仓并 HALT 待人工复核）。

---

# Arcus–Lighter RH 差价套利机器人 v1（dry-run 版，历史说明）

均值回归差价套利：做空贵的腿、做多便宜的腿，等基差向 4 小时均值收敛。
**v1 只做 dry-run 验证，不下实盘单。** 实盘执行器在代码里被显式堵死
（见 `bot.py --live` 与 `execution.LiveExecutor`）。

## 策略（和采样器/回测同一口径）

- 基差 =（Lighter RH 价 − Arcus 价）/ 中价 × 10,000，单位 bps。
- 信号用 **$500 名义额的 VWAP 可成交价差**（`sell_e` / `buy_e`），不是最优价；
  深度不够返回 `None`，绝不退回最优价。
- 4 小时滚动均值，覆盖 ≥ 30 分钟才 ready；均值只用**当前 tick 之前**的数据。
- 1 分钟均值择时：1 分钟均值偏离 **且** 可成交价差偏离同时 ≥ 阈值才进场。
  1 分钟均值要求 ≥ 3 个样本且跨度 ≥ 20 秒（稀疏数据下也可用）。
- 方向：基差高于均值 → SHORT（空 Lighter / 多 Arcus）；低于均值 → LONG。
  出场：反向可成交价差回到均值，或持有超 24 小时。
- 阈值 = 目标利润 + 逆向选择 + 真实往返成本，进场前先扣成本：
  maker 阈值 3.0 bps（目标 2.0 + 逆向选择 1.0，往返成本 0）；
  taker 阈值 6.5 bps（目标 2.0 + 往返 4.50）。
  费率（2026-12-10 已核实）：Lighter 0，Arcus maker 0 / taker 2.25 bps，
  taker 一来回 4.50 bps。
- 美股开盘前后 5 分钟（09:30 America/New_York ±5 分钟）不开新仓。

## 执行（SoDEX-Bulk pair 009 的教训已写进代码）

- Maker 腿永远是 **Arcus**（post-only ALO，挂在 touch 上：买单挂 best bid，
  卖单挂 best ask，绝不穿价）；对冲腿永远是 **Lighter taker**（免费）。
- 发 hedge 前重读 maker 腿**实际持仓**：为 0 就 abort（不对冲）；
  小于成交量只按实际持仓对冲。
- 正常出场先平 Arcus 腿（maker 限价，等待期间仍有对冲），Arcus 平掉后再
  taker 平 Lighter；maker 出场超时 fallback 到 taker。
- 孤腿（有持仓无配对）无条件市价抢救：先平 Lighter 腿再平 Arcus 腿，
  标记 RESCUED 并停新开仓，人工复核。
- 下单结果不明（超时）绝不重发；对账从持仓/挂单重建，状态不明就
  fail-closed 停新开仓。
- 结算用**实际成交价和实际费率**（Arcus 出场若 fallback 到 taker，
  按 2.25 bps 计费），不是阈值估算。

## 风控（全部在 `config.json`）

- 最多 2 个开仓对子，每标的 1 个；每腿名义 $20（100 USDT 实测资金按比例缩）。
- 总亏损上限 $10，单对止损 $2，连续亏损 3 次后暂停 1 小时，平仓后冷却 120 秒。
- 最小名义 $5。

## 文件

| 文件 | 作用 |
|---|---|
| `basis.py` | 基差数学：VWAP、采样、4 小时窗口、1 分钟均值、回测（与采样器同一算法） |
| `books.py` | 公共行情：Arcus `api.arcus.xyz`、Lighter RH `api.rh.lighter.xyz`（免 key） |
| `strategy.py` | 信号引擎：阈值、1 分钟择时、出场 |
| `risk.py` | 风控 + 美股开盘守卫 |
| `execution.py` | DryRunExecutor（模拟成交）、LiveExecutor（仅配置级门禁）、PairManager（生命周期） |
| `lighter_client.py` | Lighter RH 实盘客户端（`typed_lighter`，懒加载；**未实测**） |
| `arcus_client.py` | Arcus 实盘客户端（Ed25519 签名；**未实测**，主网有白名单门禁，见下） |
| `keys.py` | key 加载：只读 0600 文件或环境变量，绝不打印值 |
| `state.py` | 交易日志（自有 SQLite `trades.db`，pairs + events） |
| `bot.py` | 主循环：拉盘口 → 采样 → 信号 → 执行 → 对账 → 孤腿抢救 |
| `replay.py` | 用已录样本重放同一引擎 + PairManager；`--backtest-only` 跑 `basis.backtest` 交叉验证 |
| `test_bot.py` | 单元测试（25 个，stdlib unittest，无网络无 key） |
| `config.json` | 默认 dry-run 配置 |

## 怎么跑 dry-run

```bash
cd ~/workspace/funding-arb/spread-bot
python3 test_bot.py                 # 单元测试
python3 bot.py --once               # 单轮：真实盘口 → 采样 → 信号（JSON 输出）
python3 bot.py --cycles 100 --interval 3   # 循环跑（后台可加 nohup）
python3 replay.py --hours 48 --assets NVDA,SNDK,AMD,SPY,AAPL,CRCL,QQQ
python3 replay.py --backtest-only --hours 48 --assets NVDA,SNDK,AMD
```

`bot.py` 启动时从已录样本库（默认 `../arcus-entropy-spread/basis_lighter_rh.db`）
预热 4 小时窗口；本地库已于 2026-12-11 15:53 冻结（采样已搬 Altare），
所以冷启动预热为 0，窗口要靠实盘采样 30 分钟后才 ready——这是预期行为，
不是 bug。`--warmup-db` 可指定别的库。

Arcus 公共行情在本机（Muse VM）走 acct02 代理，Lighter RH 直连；
在 Altare 上两边都可直连（`--no-proxy`）。

## 配置（`config.json`）

- `dry_run: true`——主网配置仍强制 dry-run。`--live` 现在已接线
  （`LiveExecutor` + `--rehearsal` 门禁），但会被以下门禁堵死：
  `dry_run`、preflight、`live_rehearsed: false`（须先过测试网演练）。
  不要改这些值直到演练通过。
- `capital_usd: 100`，`per_leg_notional_usd: 20`，`leverage: 1`。
- `assets`：Doggg 表的 7 只（NVDA、SNDK、AMD、SPY、AAPL、CRCL、QQQ）。
- `sampling_notional_usd: 500`（信号用的 VWAP 名义额，和采样器一致，
  故意大于下单名义 $20，偏保守）。
- `lighter.api_key_index: 157`、`arcus.address` 已填；
  `lighter.key_path` / `arcus.key_path` 指向 Altare 上的 0600 文件，
  本机没有这些文件，live 模式在本机必然 fail-closed。
- **费率**：`/orderBooks` 返回的 0 只是市场基础费率，实际收费按账户
  等级（Standard 0 / Plus 挂单吃单各 1.5 bps）。`strategy.py` 按
  `fees_bps` 配置算阈值，Standard 下 maker 3.0 / taker 6.5 bps，
  Plus 下 maker 6.0 / taker 9.5 bps。切 tier 前先核实等级，
  绝不要凭市场费率 0 认定免费。
- **关键发现 2026-12-11 23:48**：Altare 上存的 Lighter key 派生的公钥
  与 RH 账户 55742 注册的 4 把 key（slot 0/5/42/157）都不匹配，
  token 鉴权调用已实测失败（`AuthError 20013`）。在用户提供正确的
  157 号私钥（公钥 `b84853...dc58`）或新建一把 key 之前，
  Lighter 主网实盘路径是堵死的。不要猜、不要绕过。

## 下一步还缺什么（按顺序）

1. **回测数据**：本地库只有 12-09 至 12-11 约 41 小时，且 12-10 有 8.5 小时
   空洞、覆盖率 35%。要 3–5 个干净交易日（Altare 采样稳定后）再下
   决策级结论。SPY/QQQ 完全没有已录数据（采样器只采 9 只股票），
   这两只目前无法回测。
2. **Lighter key 不匹配（头号阻塞）**：Altare 存的 key 不是账户 55742
   的任何一把。用户须提供正确的 157 号私钥（公钥 `b84853...dc58`）
   或新建一把 key，写到 Altare `/root/spread-bot/lighter.key`（0600），
   再跑 `verify_lighter_key.py` + `account.limits` 核实。
3. **测试网演练**：`config.testnet.json` + `rehearse_testnet.py --confirm`
   已就绪（BTC/ETH/SOL，Altare 上跑）。还缺三件用户操作：
   Arcus 测试网充值、Arcus 测试网 key 重新注册、Lighter RH 测试网 key
   创建（见 `testnet-rehearsal-report.md`）。演练通过后才能把主网
   配置的 `live_rehearsed` 改成 true。
4. **Arcus 白名单复查**：Arcus 主网永续有访问门禁（2026-11-26 实测：
   未上白名单的钱包读账户接口返回 403 `address not on access whitelist`；
   测试网不设限）。preflight 必须先拿到非 403 再下单；App 里“已激活”
   不等于已上白名单。
5. **实盘参数待定**：最大亏损与止损条件、是否豁免“先回测证明赚钱”的
   门槛（用户 2026-12-10 提过直接用 100U 实盘测，但未定成执行计划）。
6. **live 接线（已完成 2026-12-11 23:59）**：`LiveExecutor` 已接
   `lighter_client` / `arcus_client`，`bot.py --live` + `--rehearsal`
   门禁已就绪，32/32 单元测试通过（含 mock 演练测试），代码已同步
   到 Altare `/root/spread-bot/`，Arcus key 已拷到 Altare（0600）。
   主网 `--live` 仍被 `dry_run` + `live_rehearsed` 双重堵死。

## 已知未验证项

- `lighter_client.py` / `arcus_client.py` 的下单、撤单、持仓读取**均未实测**。
- Lighter 签名是 **secp256k1**（`typed_lighter` SDK），不是任务简述里写的
  Ed25519；key 是 40 字节（80 hex）旧版 Schnorr 格式，SDK 也接受 32 字节。
- 实际成交费率（Lighter 0 / Arcus maker 0）尚未从真实成交验证。
- 回测与 dry-run 结论见 `dryrun_report.md`。

## 风险提示（实盘前必须再讲一次）

- Lighter 条款 §2.D：用机器人/脚本操纵积分指标、以及主要目的为刷分而非
  参与市场的活动，不给分；Lighter 有自由裁量权，积分可在项目结束后
  复查追回；中国在受限地区名单。
- 对冲加成方向自 2026-12-11 起按小时定（每小时末资金费结算时，哪个方向
  能收窄 Core–RH 资金费差，哪个方向合格）；开对冲前看当小时方向，
  别按旧的 W17 方向开。
