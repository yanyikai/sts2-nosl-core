# SpireLens — 《杀戮尖塔 2》可解释教学顾问与独立遭遇雷达 (`v4.5.0`)

`SpireLens` 是面向《杀戮尖塔 2》（Steam `v0.114.0`）单人标准 A10 的**纯只读教学顾问、全自动反事实消融与 `Slot 3` 白盒权重级解释工具**（`affects_gameplay: false`）。内置全六职业独立训练的 `RadarNet v2.2` 与 `ArrivalHPHead` 权重、战中校准表 `live_combat v2` 及原创轻量 `Slot 3` 白盒增强配件包（`models/whitebox/`，全六职业 42 份配件共 `8.22 MiB`，`contains_third_party_spirenet_weights: false`）；支持单独以**纯教练模式**运行，也可与本机 `SpireAdvisor` 同屏组成**三槽位模式**，在不代打、不改存档、不改 RNG 的前提下回答“为什么选这张、内部权重在权衡哪三笔账、什么条件下会改选、进下一场精英或 Boss 预计掉多少血”。

- **Steam 创意工坊**：<https://steamcommunity.com/sharedfiles/filedetails/?id=3851213788>（条目 ID `3851213788`）
- **构建与依赖校验**：[../deploy/README.md](../deploy/README.md)
- **已验证评测摘要**：[六职业雷达与到门评测](tests/eval_v21_all_chars_summary.json) · [同场未截断到门复核](tests/retrain_341_summary.json) · [独立战中留出集验证](tests/live_eval.json) · [白盒数据底座摘要](tests/whitebox_prep_summary.json) · [白盒阶段 2 核验摘要](tests/whitebox_stage2_summary.json) · [白盒阶段 3 核验摘要](tests/whitebox_stage3_summary.json) · [Slot 3 清单契约](models/whitebox/manifest_sha256.json) · [双槽/三槽 TCP 回归报告](tests/e2e_tcp_report.json)

![SpireLens v3.4.1 实机原生 Godot 4 面板预览](../docs/images/spirelens-v34-ingame-hud.png)

---

## 一、核心界面与交互（面板内纯净展示 + 全视口自由拖拽 + 三态面板 + 无冲突热键）

### 1. 超级极简模式（基准宽 `268px`）与常态紧凑模式（基准宽 `444px`）
- **超级极简模式（`268px`，顶栏 `[极简]` 按钮或 `\` 键一键切换）**：整卡任意空白处均可按住拖拽（无 `Y >= 148` 顶边阻挡，可贴齐屏幕任意四角至 `Y = 0`），双击卡片直接展开详情；1–2 行极浓缩展示当前画面的核心定量结论——战斗活跃回合显示首选动作（或 `Layer 0` 支配提醒 / `Slot 3` 省血微操）与单行 `死% · 损血 · p90 · 耗药`，选牌显示首选拿牌 + 概率 + `Δ风险` + `WL#` 及悬停备选实时差值或首条实测翻选条件，选路显示问号盲区护栏或推荐分支 `门前血 · 暴毙% · Boss%`，商店/火堆/事件显示首选与首条实测翻选条件（心愿单命中时内联 `★` 提示）。
- **默认隐藏全部面板外悬浮叠加提示**：`EnableInWorldOverlays` 与 `ShowHighlights` 默认均为 `false`（升级旧配置亦默认关闭 `CanvasLayer 88` 页面悬浮框与徽章），打铁/删牌网格、三选一卡面、商店、地图与战斗场景中不再绘制任何面板外悬浮遮挡；鼠标悬停卡牌时仅在 `SpireLens` 面板内部只读联动刷新对比数据（需旧版场景高亮者可在配置中显式开启 `EnableInWorldOverlays: true` 后用 `F5` 切换）。
- **常态紧凑小页面（基准宽 `444px`，零省略号截断）**：
  - **战斗实时 4 联 KPI 卡**：仅在活跃战斗回合显示（打开暂停、地图预览、奖励或查看非决策展开页签时自动收起避免重复叠加），同屏展示阶段/回合、样本数、敌方血量、**致死率 / 预计战损 / 生还损血 p90 / 生还药带净减少**及双层血线缓冲条（`现血 → 战后预计 → 生还损血 p90 对应余血`）。
  - **选牌定量条与置顶消融**：不重复抄写游戏牌面已有描述，直接呈现候选标记、卡名、主策略概率、logit 分差、`Δ风险分`、`WL#` 与概率进度条，下方置顶最多 3 条**经单帧二次复核的实测改选条件**。鼠标悬停或点击任意备选牌 B 仅锁定面板内对比视图（何时改选 B、最拉近因子及战损差），**绝不代玩家提交选牌**。
  - **最危精英 & 本幕 Boss 双列威胁卡**：无截断展示死亡率、生还均掉血、耗药与 `p90` / 空药带副注，点击直达详情页「遭遇体检」。
  - **`Slot 3` 紧凑顶栏指示灯与护栏轻提示**：主策略 SHA-256 命中时，顶栏至多展示 `<= 2` 枚经留出集双 `F1 >= 0.80` 准入的 `TopK-32 SAE` 内部状态徽章（如 `终幕冲刺态`、静默 `逆风承压态`）；地图问号存在出怪盲区翻选时内联提示 `▲ 问号盲区护栏`，铁甲 `P(Win) >= 0.85` 稳赢区间存在经 `Layer 0` 支配审查的省血排序时内联提示 `◈ 稳赢省血微操`。

### 2. 有界滚动四页签详情页（`516px`，`CARD_REWARD` 贴左保持 `444px` 不挡三选一卡面）

![SpireLens v3.4.1 五画面自动消融与四页签功能全景](../docs/images/spirelens-v34-ablation-and-tabs.png)

1. **`决策·消融`**：置顶 `Slot 3` 白盒三维透明加减账单（流派机制配合 / 短期战损风险 / 长期 Boss 准备 / 未解释残差；在 `tier2k` 留出验证集 `wb_val`［每职 `60` 局，共 `360` 局 `90,933` 个策略动作对；`P01` 全集预留 `1,800` 局］上，实际部署的连续 CAV 纯概念头六职 $R^2_{\text{cav\_cont}} = 0.6790–0.7347$、含正交残差 MLP 的总和 $R^2_{\text{total\_cav}} = 0.9845–0.9889$，零隐层可观测总和 $R^2_{\text{total\_obs}} = 0.9383–0.9554$，见 [whitebox_stage2_summary.json](tests/whitebox_stage2_summary.json) `t06_pcbm.wb_val_r2_by_role`）+ 8 点 Gauss-Legendre 物理通路占比 + 4 档只读教练对比视角（`原版均衡 / 求稳保命 / 流派专精 / 盲区护栏`，严格限定局外 `Kind != COMBAT`）+ 主策略 Top-5 概率条 + 统一消融引擎（`server/ablation_engine.py`）结构化卡片，覆盖选牌、商店（含顺序连买路径与 Top-3 购物篮）、事件、选路、火堆（睡觉与敲牌对账）、牌库选择及宝藏/奖励画面。对**本职单人卡池 100% 穷举（铁甲/愚者 85 张、其余四职 86 张，不含无色与联机独占）+ 当前牌组全部可移除卡牌**执行**严格单张 `1x` 探针优先扫描**（只要连续边界 `boundaries` 或一阶段离散探针已有任意单卡/单因子翻转，即停止二阶段双卡升级与 Beam-2 组合，杜绝多卡探针污染单条件解释；仅在单条件零翻转时才对高影响拉近候选退而求其次执行 `2x` 双卡回退或单剂量 `1x + 1x` 双因子组合，统一归入 `flipped_combo` 并显式标注「单张卡均未改选，双卡回退」），配合 `O(log N)` 二分边界搜索、等牌数中性对照 `delta_net` 与 `B=1` 单帧不动点复核具体翻转边界；底栏附一键「复盘 / Recap」导出 1–50 层连续 SAE 状态指示灯时间轴与分歧账单（`%LOCALAPPDATA%\SpireLens\run_recaps\`）。
2. **`遭遇体检`**：按本幕精英、本幕 Boss、本幕高危小怪分组展示风险条、`p10/p50/p90` 生还损血分位与 `现 / 80% / 满血` 过关徽章；携药时并列渲染 **RadarNet v2.2 三态药水卡（`空药带起始` / `自然交药` / `激进用药`）**，底部附第三幕终局 4 档血量通过率与药水留存收益。
3. **`路线推演`**：置顶**问号出怪盲区双模护栏卡**（跨任意主策略版本可用的 2 帧精确协议展开 `protocol_2frame_exact` + `< 0.05 ms` 零均值中心化 `MapPmnoLoRA` 快评；当地图首选为局外饮药时自动静默让位），逐分支展示「走到下一火堆前预计 HP 与途中暴毙率」「抵达 Boss 门前预计 HP（含空药带对照及不睡/睡 1 次徽章）」「单 Boss 与 A10 第三幕双 Boss 连战联合过关率」及同类走法历史过幕统计。
4. **`心愿·牌组`**：五维卡组实力条 + 零权重两阶段超几何首手抽牌 4 联 KPI（首手格挡率、首手群攻率、`≥2` 高费卡手率、牌库轮转回合）+ 4D 短板诊断 + **`Slot 3` `< 0.05 ms` 权重内禀协同拼图 Top-3 卡**（按当前已持卡牌与流派遗物实时计算条件协同增益并标注词表负偏置压制的 `[破冷门]` 核心牌）+ 交互式心愿单（最多关注 3 项，牌奖或商店命中自动高亮，`找 / 敲 / 删` Top-3 `Δ风险分` 条，严格剔除不可删的 `Eternal` 卡牌）。

### 3. 无冲突默认快捷键与显示边界

默认键位（`HotkeySchemaVersion = 3`）完全避开 `SpireAdvisor`（`F6–F11`）、游戏反馈（`F2`）、悔棋（`F4`）与 Steam 截图（`F12`）；旧版 `F6–F10` 配置在升级加载时自动迁移：

| 快捷键 | 功能 | 说明 |
| --- | --- | --- |
| **`F1`** | 显示 / 隐藏 HUD 面板 | 可按住标题栏（极简模式下整卡任意空白处）在全视口 `Y >= 0` 无上界自由拖拽，按钮循环缩放 `0.90x–1.30x`（配置支持 `0.80x–1.60x`） |
| **`\`** (`Backslash`) | 切换超级极简 / 常态紧凑面板 | 亦可点击顶栏「极简 / 标准」按钮，在 `268px` 极简卡与 `444px` 紧凑条间切换 |
| **`F3`** | 展开 / 收起四页签详情 | 亦可点击顶栏「详情▾ / 收起▴」或双击标题栏（极简模式下双击整卡） |
| **`[`** (`BracketLeft`) | 直达「心愿·牌组」页 | 快速查看本局关注卡牌、抽牌数学与删敲优先级 |
| **`]`** (`BracketRight`) | 原生视口截图 | 调用 Godot `Viewport` 保存含 HUD 叠加的 PNG 至 `%LOCALAPPDATA%\SpireLens\screenshots\` |
| **`F5`** | （可选）切换场景内悬浮高亮 | 默认关闭（`EnableInWorldOverlays: false`），所有战损与推荐默认仅在 `SpireLens` 面板内显示；仅在配置显式开启 `EnableInWorldOverlays: true` 时激活 `CanvasLayer 88` |

> **本地案例导出隐私提醒**：点击详情页底部「导出考题」会在 `%LOCALAPPDATA%\SpireLens\exported_cases\` 生成 `.save.json`（对局存档）与 `.case.json`（含本机路径与 HUD 快照）。**两份文件仅供本机留存复盘，请勿直接上传至公开社区或 Issue。**

---

## 二、三槽位解耦架构与零污染安全保证

![全六职业 RadarNet v2.2 独立评测指标与双槽位纯只读架构](../docs/images/spirelens-v34-validation-and-arch.png)

```text
游戏客户端 (SpireLens.dll · Godot 4 纯代码三态 HUD [默认关闭 CanvasLayer 88 面板外悬浮层] · TCP 127.0.0.1:47820)
  └── 只读环境体检与隔离引导 (LensServerManager -> server/check_runtime.py + start_server.ps1 / start_server.sh)
       └── SpireLens 本地推理服务 (server/spirelens_server.py · 按局内职业惰性加载)
            ├── Layer 0 [零权重 · 精确机制]
            │    • 两阶段超几何首手抽牌数学、严格 Eternal 不可删牌剔除（静态 7 牌 + 动态 CardKeyword.Eternal 位 1<<6）
            │    • 战斗确定性支配检查（核对可见成长牌、敌人能力、格挡与合法动作，并为 Slot 3 微操提示提供一票否决护栏）
            ├── Slot 2 [内置独立权重 · 全六职业反事实后果]
            │    • RadarNet v2.2 (沿用 RadarNet_v21_<CHAR>.pt 兼容命名) + ArrivalHPHead_v21_<CHAR>.pt + live_combat v2
            │    • 从零训练（六职预训练 → 逐职微调，含三态药水对照），不读取主策略隐层；发版与部署脚本核验全部 12 份权重 SHA-256，服务端按职业惰性加载并校验内部 `version == radarnet_v2.2`
            ├── Slot 1 [可选 · 只读挂载主策略 + 全池自动消融]
            │    • 默认自动只读发现同机 SpireAdvisor 六职业 v2.2 权重；未安装时自动回退纯教练模式
            │    • 热切换主策略对 Slot 2 独立雷达输出最大差值为 0.0
            └── Slot 3 [可选 · 原创轻量白盒增强槽 · server/whitebox_slot.py + models/whitebox/]
                 • 零第三方底模再分发（42 份原创配件共 8.22 MiB < 15 MiB），双重 SHA-256 指纹门控
                 • 单次前向钩取末层汇合态 h_final[:, 0] 与 a_final (float32，finally 100% 拆卸)，总延迟 < 0.3 ms
                 • 主权重未安装或跨版本升级时自动静默休眠（2 帧精确地图协议展开仍跨版本独立可用）
```

- **纯只读与潘多拉防护**：`SpireLens.json` 声明 `has_pck: false, has_dll: true, affects_gameplay: false, min_game_version: "0.114.0"`。Harmony 补丁仅只读捕获公开状态并内置 3 处潘多拉 `.ToArray()` 快照防护，不修改任何存档、卡牌效果或随机数序列。
- **不锁存档与退游零残留**：Windows 端托管子进程在 `NGame.GameStartupComplete` 后通过 `CreateProcessW` + `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` 仅显式继承 3 个标准流句柄（避免继承 Godot 存档文件句柄），并由 Windows Job Object（`KILL_ON_JOB_CLOSE`）与 `--parent-pid` 双重看门狗确保游戏关闭即刻退出。
- **零全局 Python 污染**：启动先走只读探测（`server/check_runtime.py`），绝不向系统全局 Python 执行 `pip install` 或改动系统 `PATH`/注册表；需自动引导时严格隔离在 `%LOCALAPPDATA%\SpireLens\runtime\`，个人配置与日志持久保存在 `%LOCALAPPDATA%\SpireLens\`。

---

## 三、已验证评测指标、分母与阅读口径

### 1. 全六职业 `RadarNet v2.2` 与 `ArrivalHPHead` 评测汇总

下表数值来自 [eval_v21_all_chars_summary.json](tests/eval_v21_all_chars_summary.json)（36 遭遇共 `45,009` 个测试评测格；拆牌不变性每职核验 `32` 个可拆牌状态；低血量 `HP ≤ 35` 共 `2,385` 个有效格）与 [retrain_341_summary.json](tests/retrain_341_summary.json)（同场未截断原始到门真值复核，共 `24,108` 条到达记录）：

| 职业 | 36 遭遇评测格 `n` | 死亡校准 ECE | 死亡率 MAE | 生还掉血 `r` / MAE | 到门 HP MAE（截断 / 原始真值） | 拆牌 `max \|Δrisk\|` | 低血越界格数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **铁甲战士 `IRONCLAD`** | 16,891 | `0.0073` | `5.74 pp` | `0.902` / `5.46 HP` | `7.59` / `8.08 HP` | `1.5e-5` | `0` |
| **静默猎手 `SILENT`** | 6,964 | `0.0084` | `6.99 pp` | `0.872` / `5.87 HP` | `7.48` / `9.11 HP` | `7.6e-5` | `0` |
| **故障机器人 `DEFECT`** | 5,950 | `0.0074` | `5.57 pp` | `0.890` / `5.63 HP` | `7.07` / `8.37 HP` | `1.5e-5` | `0` |
| **储君 `REGENT`** | 5,112 | `0.0173` | `6.03 pp` | `0.895` / `5.60 HP` | `8.50` / `9.29 HP` | `1.5e-5` | `0` |
| **亡灵契约师 `NECROBINDER`** | 5,032 | `0.0084` | `7.69 pp` | `0.839` / `5.64 HP` | `7.59` / `8.15 HP` | `1.5e-5` | `0` |
| **愚者 `FOOL`** | 5,060 | `0.0097` | `6.68 pp` | `0.858` / `6.70 HP` | `8.56` / `9.45 HP` | `1.5e-5` | `0` |

- **独立战中扩展（[live_eval.json](tests/live_eval.json)）**：上游留出集排除潘多拉后共 `140` 局、`3,089` 场战斗，`live_eval.json` 汇总记录 `19` 次死亡。开场阶段覆盖 `3,056/3,061`，净掉血 MAE **`6.44 HP`**；局中阶段覆盖 `3,062/3,079`，净掉血 MAE **`4.22 HP`**。两阶段每战至多各取一次，样本不可相加；死亡样本较少，高危区间的死亡率估计波动较大。
- **纯教练与双槽/三槽 TCP 性能（[e2e_tcp_report.json](tests/e2e_tcp_report.json)）**：4 线程 CPU 下 20 次暖缓存 `MAP` 请求单帧中位耗时 **`6.44 ms`**（P95 **`6.72 ms`**，不含服务冷启动与异步消融探针）。

### 2. 怎样读这些数字（诚实边界）
- **改选条件不外推区间**：例如“血量 `22` 时改选、`23` 时保留原选项”仅陈述经单帧复核的相邻实测点，不能外推为所有更低血量单调成立；未观测到翻转或证据不足时如实返回 `no_flip_observed` / `unavailable`。
- **短线风险分 ≠ 整局胜率**：本幕单场风险分定义为 `100 × 死亡率 + 生还率 × 生还损血`，负的 `Δ风险分` 仅代表本幕短线预期战损下降；选牌第三幕徽章为同血量下的终局通过率差值（百分点），两者均不能解释为整局通关率提升。
- **用药三态不作“强喝药”推荐**：`空药带起始`、`自然交药`、`激进用药` 保留模型各自的预测方向，不做跨臂强制排序；在 `1,041` 个三臂状态-遭遇格中，激进减自然的死亡率差值预测相关性较弱（差值 MAE `4.055 pp`），仅供观察余血与耗药变化，不据此建议提前砸药。
- **到门上限与事件先验**：发行版到门预测仍以当前最大 HP 为上限（`24,108` 条到达记录中有 `2,332` 条实际到达血量因局内加血上限而超出采样时上限，原始真值汇总 MAE 为 `8.749 HP`，截断真值为 `7.838 HP`）。旧延迟事件表未通过预选比较核验，发行载荷中 `models/causal_event_priors.json` 固定为空 `{}`，不参与任何界面提示。

---

## 四、从源码构建与本地回归验证

按 [../deploy/README.md](../deploy/README.md) 校验并就位编译引用（`refs`）、授权词表（`vocab`）、12 份 `Slot 2` 发行权重（`models`）及 24 份 `Slot 3` 轻量白盒权重（`whitebox_models`）后，在仓库根目录执行：

```powershell
# 1. 校验版本锁步、编译 Release 程序集并执行 12 份 Slot 2 + 42 份 Slot 3 发布清单 SHA-256 核验（加 -Update 可无损更新本机已安装版本）
powershell -NoProfile -ExecutionPolicy Bypass -File spirelens/scripts/sync_version.ps1 -CheckOnly
powershell -NoProfile -ExecutionPolicy Bypass -File spirelens/scripts/build_mod.ps1 -NoConfig
powershell -NoProfile -ExecutionPolicy Bypass -File spirelens/scripts/package_test_bundle.ps1 -NoBuild

# 2. 运行 Python 单元测试与双槽位 TCP 端到端回归（可选设置 SPIRELENS_TEST_POLICY 指向本机策略权重目录）
python -B -m unittest discover -s spirelens/tests -p "test_*.py" -v
python -B spirelens/tests/test_e2e_tcp.py

# 3. 运行 C# 客户端协议回环、热键解析与滚动网格高亮裁剪单测
dotnet run --project spirelens/tests/client_protocol/ClientProtocol.csproj -c Release
```

---

## 五、同仓库配套纯只读 Mod 与复盘工具

本仓库同时提供两款与 `SpireLens` 互补的《杀戮尖塔 2》（`v0.114.0`）组件及同局面配对裁判源码：

- **[SpireTrace (`v1.0.1`)](../spiretrace/) — 纯本地零联网战斗与整局决策录谱仪**（Steam 创意工坊 ID `3851195698`）：纯 C# 单 DLL（`< 3 MB`，零 Python 依赖），经 [audit_mod_dll.py](../spiretrace/tests/audit_mod_dll.py) ECMA-335 元数据静态审计确认 **`0` 网络库引用、`0` 外部子进程调用**。严格按玩家可见 NoSL 视野（抽牌堆按规范序输出）静默记录每步战斗候选、思考耗时、完整商店未买货架及读档次数，每局保存为本地 `.jsonl.gz`，配套纯标准库读取与导出脚本 [load_spiretrace.py](../spiretrace/tools/load_spiretrace.py)。
- **[SpireCombat (`v1.0.0`)](../spirecombat/) — 自定义 AI 战斗策略增强前端**：逐字节兼容 `SpireAdvisor v1.7.4` TCP 二进制协议，支持以独立后端接管 `47800` 端口或作为独立 Godot Mod 并存运行；权重与仓库完全解耦，支持在官方 `v2.2` 基座与 `combat_fork_adapter_v1` 侧挂战斗补丁 / 原生微调权重之间游戏内热切换（非战斗帧严格走冻结分支 `macro_max_diff == 0.0`）。
- **[配对裁判 (`spire_referee/`)](../spire_referee/) 与 [匿名评测复算 (`analysis/`)](../analysis/README.md)**：固定公开观测与后续策略检验同局面不同分支的配对差异，并提供无需游戏与第三方包即可逐字节复算九张公开评测表的标准库脚本。
