# 从匿名记录复算基线与计时

在仓库根使用 Python 3.11 或更高版本，无需游戏、网络或第三方包。

```sh
python -I -B analysis/recompute.py --out out/summary.json
python -I -B -c "from pathlib import Path as P; import sys; sys.exit(P('out/summary.json').read_bytes() != P('reference/summary.json').read_bytes())"
```

第二条命令退出码为 0 表示输出逐字节相同。脚本只读 [docs](../docs/) 中的九张 CSV，拒绝覆盖输出。重复运行时请换新路径。输入、脚本和参考输出的 SHA-256 见 [research.json](../research.json)。[参考输出](../reference/summary.json) 中的比率使用 0 至 1 的小数，耗时和比值保留至多九位小数。

| 输出字段 | 表与统计口径 |
| --- | --- |
| `baseline` | 六职业双策略、三策略表按职业和面板序号各 6,000 对。铁甲双策略、四策略表各 1,000 对。四张表的重叠记录逐项核对，不相加。 |
| `parity` | Linux 首轮与后续重放各 6,000 对。按职业和面板序号核对旧版前缀长度，按 `matched_terminal` 统计两版均匹配、新增、丢失和均未匹配。现场模式 `live` 单列。 |
| `engine`、`controlled` | 两项独立的铁甲计时实验各 24 对。每步毫秒为总耗时扣除总首帧等待后除以总决策数，再乘 1,000。两端自主决策，整局耗时受提前阵亡影响。 |
| `fixed` | 固定动作分 6 局预热、24 局归档和 18 局正式面板。预热只计状态和步数。归档缺原版计时。正式面板另列全程匹配子集。按通过校验的转移总数计算往返均值，吞吐比为原版总纳秒除以模拟器总纳秒。 |

`recorded` 含胜、负和技术中断（`error`、`host_error`、`timeout`）。通关率以此为分母。人工停止和未启动分别计入 `user_stopped`、`not_started`，均排除在分母之外。各状态只显示非零计数。`on_instinct_recorded` 将另两套策略限制到 Instinct 已出结果的相同位置。六职业汇总按局数加权。

这些表只支持对已导出记录做描述统计，无法还原重试过程或核验原始种子。铁甲 AlphaDefect 旧宿主可能暴露未揭示牌序，本机 SpireNet v2.1 观察器存在潘多拉魔盒重复枚举问题。Linux 重放与本机基线是不同实验。统计一致不能证明真实客户端自主通关或无隐藏信息泄露。
