# STS2 NoSL 决策研究

研究《杀戮尖塔 2》单人标准模式中，玩家凭当时可见的信息能做出哪些选择。NoSL 指同一职业、同一种子只走一次，不靠读档重选。这里提供匿名评测表、复算程序、裁判和三个 Mod 的源代码。基准版本为游戏 v0.114.0。

## 从一项可核对的结果开始

六职业面板中，每个职业都有 1,000 对记录。按原游戏 DLL 宿主的结算，SpireNet v2.1 通关 4,925/6,000 局，AlphaDefect 通关 3,445/6,000 局。铁甲 AlphaDefect 的旧宿主有暴露未揭示牌序的风险，SpireNet 观察器存在潘多拉魔盒重复枚举问题。以上数字只描述这批历史记录，无法证明真实客户端已自主 NoSL 通关。

在仓库根使用 Python 3.11+，以下检查只需标准库。首次复算会新建输出文件，重复执行请更换文件名。

~~~sh
python -I -B analysis/recompute.py --out out/summary.json
python -B examples/check_multiclass_explorer.py
~~~

[九张表的分母和逐字节对照方法](analysis/README.md) · [参考结果](reference/summary.json) · [输入与程序摘要](research.json) · [离线交互图](docs/multiclass-explorer.html)

检查录谱夹具的二进制帧还需 NumPy。安装后运行 `python -I -B spiretrace/tests/test_loader_and_schema.py`。

下载仓库后可用浏览器打开交互图。切换到 Instinct 时，仅比较该策略已有结果的位置。技术中断计入分母，人工停止和未启动单列。各表存在重复观测，不可相加估算总局数。

## 按任务查找代码

| 任务 | 入口 | 使用范围 |
| --- | --- | --- |
| 检查优势动作和选项差值 | [数学反例](examples/check_dominance.py) · [选项比较](examples/compare_choices.py) | 使用合成输入检验计算与假设 |
| 连接策略和原版宿主 | [基线](examples/) · [LLM 接口](examples/llm_eval/) · [一致性检查](examples/sts2_lockstep/) | 需要对应宿主、面板与模型。LLM 适配器可调用外部服务，使用前检查发送内容 |
| 比较同局面的不同选择 | [配对裁判](spire_referee/) | 历史输出仅供追溯。缺少配对契约的案例不能支持因果判断 |
| 读取教学提示与风险估计 | [SpireLens](spirelens/) · [研究脚本](spirelens/research/) | 教学顾问和六职业模型。评测汇总无法还原逐例预测 |
| 接入战斗策略 | [SpireCombat](spirecombat/) | 依赖外部策略权重，包含可选的操作辅助 |
| 本地录谱与格式检查 | [SpireTrace](spiretrace/) · [读取脚本](spiretrace/tools/load_spiretrace.py) | 原始录谱留在使用者本机。测试只使用去除种子的夹具和合成样本 |

## 构建和数据边界

见[依赖校验与构建](deploy/README.md)。游戏、原文词表、引用程序集、模型检查点、真实种子、存档和个人回放均需另行准备或保留在原运行端。提交前检查暂存区，只上传可共享的代码和匿名记录。受限资产不要附在 Issue 中。

[上游声明](examples/third-party-notices.txt)覆盖 SpireNet 与 AlphaDefect 适配代码。三个 Mod 的 HostSrc、服务端 spire 模块及相关接口沿用 SpireNet 和 SpireAdvisor 源码。模拟器差异、Spire Zero 补丁与 Instinct 接口的上游许可见 [licenses](licenses/)。上游许可仅适用于各自覆盖的部分，团队尚未为其余代码指定统一开源许可。
