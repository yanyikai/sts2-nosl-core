# STS2 NoSL 决策研究与纯只读工具集

研究《杀戮尖塔 2》（基准版本 `v0.114.0`）单人标准模式中，玩家仅凭**当时可见的信息**能做出哪些选择与定量复盘。**NoSL** 指同一职业、同一种子只走一次，不靠读档重选。本仓库提供九张匿名评测表、纯标准库逐字节复算程序、同局面配对裁判，以及三款纯只读（`affects_gameplay: false`）游戏内 Mod 的源代码。

![STS2 NoSL 开源研究与三款纯只读 Mod 生态总览](docs/images/sts2-mod-ecosystem.png)

---

## 一、从可逐字节核对的结果开始（无需游戏与网络）

在仓库根目录使用 Python 3.11+，以下复算与校验**只需 Python 标准库**（首次复算会新建输出文件，重复运行请更换输出路径）：

```sh
python -I -B analysis/recompute.py --out out/summary.json
python -B examples/check_multiclass_explorer.py
```

[九张表的分母与逐字节对照方法](analysis/README.md) · [参考结果 `reference/summary.json`](reference/summary.json) · [输入与脚本 SHA-256 契约 `research.json`](research.json) · [离线交互图 `docs/multiclass-explorer.html`](docs/multiclass-explorer.html)

![六职业 A10 NoSL 通关率对照](docs/images/multiclass-win-rates.png)

### 已登记面板的核心读数与适用边界

- **六职业双策略完整基线（`6,000` 对同位置记录，每职 `1,000` 对）**：按原游戏 DLL 宿主结算，`SpireNet v2.1` 通关 **`4,925/6,000`（`82.08%`）**，`AlphaDefect` 通关 **`3,445/6,000`（`57.42%`）**。
- **三策略与铁甲四策略子集**：在 `Instinct` 已出结果的 `4,607` 个位置上（技术中断 `129` 次计入分母；人工停止 `15` 局与未启动 `1,378` 局单列排除），`Instinct` 通关 `2,509/4,607`（`54.46%`），同位置 `SpireNet` 为 `3,757/4,607`（`81.55%`）、`AlphaDefect` 为 `2,594/4,607`（`56.31%`）。铁甲 `1,000` 对四策略表中，`SpireNet v2.1` 胜 `843`、`Instinct` 胜 `679`（中断 `8`）、`AlphaDefect` 胜 `638`、`Spire Zero` 胜 `176`（中断 `10`）。
- **Linux 重放对齐与管道计时**：`6,000` 对后续重放中全程终局匹配 **`5,746/6,000`**，其余 `254` 局全部为旧宿主观察器的潘多拉魔盒（`PANDORAS_BOX`）重复枚举差异；固定动作正式面板全程匹配子集（`13` 局、`10,053` 个通过校验的转移）中，独立模拟器管道吞吐约为原版宿主的 **`1.364` 倍**（`3.167 ms` vs `4.319 ms`/步）。
- **严格解释边界**：铁甲 `AlphaDefect` 旧宿主存在暴露多张固有牌未知顺序的风险，本机 `SpireNet v2.1` 观察器存在潘多拉魔盒重复枚举问题；下载仓库后用浏览器打开离线交互图并切换至 `Instinct` 时，仅比较该策略已有结果的位置；**各表存在重叠观测，不可相加估算总局数**；以上数字仅描述这批已导出的历史记录，**无法证明真实带画面客户端已完成自主 NoSL 通关**。

亦可运行纯标准库合成算例，核对确定性支配反例与同一商店下的配对统计口径：

```sh
python -I -B examples/check_dominance.py
python -I -B examples/compare_choices.py examples/shop_rollouts.csv --baseline leave
```

检查 `SpireTrace` 录谱夹具的二进制观测帧另需安装 `NumPy`，随后运行：

```sh
python -I -B spiretrace/tests/test_loader_and_schema.py
```

---

## 二、三款游戏内纯只读 Mod（面向 STS2 `v0.114.0`）

![SpireLens v3.4.1 实机原生 Godot 4 面板预览](docs/images/spirelens-v34-ingame-hud.png)

| Mod | 版本与分发入口 | 定位与已核验特性 |
| --- | --- | --- |
| **[SpireLens](spirelens/README.md)** | `v4.6.0`<br>[Steam 创意工坊 `3851213788`](https://steamcommunity.com/sharedfiles/filedetails/?id=3851213788)<br>[完整图文介绍页](spirelens/README.md) | **可解释教学顾问、独立遭遇雷达与 `Slot 3 v2` 白盒权重解释器**。内置全六职业 `RadarNet v2.3`（`6,000` 局零泄漏 CRN 真值、`--disable-tf32` H100 两阶段训练，支持三态药水对照、第 7 头无条件余血分率与低血量 `HP <= 35` 结构化零越界）、双模 `ArrivalHPHead v2.3`（同时支持纯教练静态态与 `SpireNet h_final` 白盒融合态）与战中校准 `live_combat v2`；支持纯教练独立运行，或只读挂载同机 `SpireAdvisor` 执行本职单人全池**严格单卡优先**自动消融，并在 SHA-256 精确匹配时以单次前向零额外主干开销激活原创轻量 `Slot 3 v2` 白盒增强（`54` 份原创配件共 `8.15 MiB < 15 MiB`：三维透明加减账单 + Top-3 正交子原因下钻、选牌自洽三视角、Group-$L_1$ 流派成型度评估、全 `273/273` 单人遗物三轨共振与心愿拼图、第 1–3 幕全幕段 `TopK-32 SAE` 状态指示灯与 1–50 层复盘时间轴、地图问号盲区双模护栏及铁甲稳赢省血微操提示）。支持超级极简 `268px`（含紧凑状态点）/ 常态紧凑 `444px` / 有界滚动四页签详情 `516px` 三态切换与全视口无上界自由拖拽，默认隐藏全部面板外页面悬浮叠加提示（`EnableInWorldOverlays: false`）；默认热键 `F1` 显隐 / `\` 极简 / `F3` 详情 / `[` 心愿·牌组 / `]` 截图。 |
| **[SpireTrace](spiretrace/)** | `v1.0.1`<br>[Steam 创意工坊 `3851195698`](https://steamcommunity.com/sharedfiles/filedetails/?id=3851195698) | **纯本地零联网战斗与整局决策录谱仪**。单 C# DLL（`< 3 MB`，零 Python 依赖），经 [audit_mod_dll.py](spiretrace/tests/audit_mod_dll.py) ECMA-335 静态审计确认 **`0` 网络库引用、`0` 外部子进程调用**。严格按玩家可见 NoSL 视野（抽牌堆规范序输出）记录逐步战斗候选、思考耗时、完整商店未买货架及读档数，每局保存为本地 `.jsonl.gz`，配套读取工具 [load_spiretrace.py](spiretrace/tools/load_spiretrace.py)。 |
| **[SpireCombat](spirecombat/)** | `v1.0.0`<br>源码构建（见 [deploy/README.md](deploy/README.md)） | **自定义 AI 战斗策略增强前端**。逐字节兼容 `SpireAdvisor v1.7.4` TCP 协议，支持以独立后端接管 `47800` 端口或作为独立 Godot Mod 运行；权重与仓库解耦，支持在官方 `v2.2` 基座与 `combat_fork_adapter_v1` 侧挂补丁 / 原生微调权重间热切换（非战斗帧严格走冻结分支 `macro_max_diff == 0.0`），并预留 `explain` 协议扩展位。 |

---

## 三、按任务查找仓库模块

| 任务 | 入口 | 使用范围与边界 |
| --- | --- | --- |
| 复算九张匿名评测表与计时 | [复算说明](analysis/README.md) · [recompute.py](analysis/recompute.py) · [交互图校验](examples/check_multiclass_explorer.py) | 仅需 Python 3.11+ 标准库，输出与 [reference/summary.json](reference/summary.json) 逐字节比较 |
| 检查优势动作和选项差值 | [数学反例](examples/check_dominance.py) · [选项比较](examples/compare_choices.py) | 使用合成输入检验计算与假设，示例结论不替代实机统计 |
| 连接策略和原版宿主 / LLM | [基线](examples/) · [LLM 接口](examples/llm_eval/) · [一致性检查](examples/sts2_lockstep/) | 需对应宿主、面板与模型；LLM 适配器可调用外部服务，运行前请核查发送内容 |
| 比较同局面的不同选择 | [配对裁判](spire_referee/) | 历史输出仅供追溯；缺少配对契约的案例不能支持因果判断 |
| 读取教学提示与风险估计 | [SpireLens 图文介绍](spirelens/README.md) · [服务端](spirelens/server/) · [研究脚本](spirelens/research/) | 教学顾问与六职业模型；公开评测汇总不含逐例预测，无法逆向还原单局轨迹 |
| 接入自定义战斗策略与补丁 | [SpireCombat](spirecombat/) | 依赖用户自行准备的外部策略权重，包含可选的操作辅助配置 |
| 本地录谱、静态审计与读取 | [SpireTrace](spiretrace/) · [DLL 审计](spiretrace/tests/audit_mod_dll.py) · [读取脚本](spiretrace/tools/load_spiretrace.py) | 原始录谱留在玩家本机；仓库测试仅使用去除种子的夹具和合成样本 |

---

## 四、构建、数据边界与许可声明

编译依赖准备与 `.NET 9` 构建步骤见 **[依赖校验与构建 (`deploy/README.md`)](deploy/README.md)**。游戏本体、原文词表、引用程序集、模型检查点（`.pt`）、真实种子、存档和个人回放均需使用者按自身授权另行准备或保留在原运行端。提交或提问前请检查暂存区与附件，只共享脱敏代码与匿名记录，**切勿在 Issue 中附带受限资产或本机导出的 `.save.json` / `.case.json` 存档快照**。

[上游声明](examples/third-party-notices.txt)覆盖 `SpireNet` 与 `AlphaDefect` 适配代码。三个 Mod 的 `HostSrc`、服务端 `spire` 模块及相关接口沿用 `SpireNet` 和 `SpireAdvisor` 源码。模拟器差异、`Spire Zero` 补丁与 `Instinct` 接口的上游许可见 [licenses/](licenses/)。上游许可仅适用于各自覆盖的部分，团队尚未为其余代码指定统一开源许可。
