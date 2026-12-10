# 依赖校验与构建

统计复算不依赖游戏。三个 Mod 面向 Windows 和游戏 v0.114.0，使用 .NET 9 SDK。Python 服务依赖见 [SpireLens](../spirelens/server/requirements.txt) 和 [SpireCombat](../spirecombat/server/requirements.txt)。文件中给出最低版本，没有锁定完整的训练环境。

## 补齐本地依赖

用自己获准使用的文件准备下表中的三个目录，每个目录直接放文件，不套子目录。可先去掉命令中的 `--install` 检查来源。脚本按 [assets.json](assets.json) 验证 SHA-256，跳过已经匹配的目标，遇到缺文件或版本不符就退出，不下载也不覆盖。

| 参数 | 所需文件 | 对应用途 |
| --- | --- | --- |
| refs | sts2.publicized.dll、GodotSharp.dll、0Harmony.dll | 三个 Mod 共用的编译引用 |
| vocab | catalog.json、fair-localization-eng.json | 与 SpireAdvisor 1.7.2 词表摘要一致的授权副本，SpireTrace 只用前者 |
| models | 6 份 RadarNet 和 6 份 ArrivalHPHead | SpireLens Slot 2 v2.3 发行权重，文件名沿用 v21。不要混用候选版 |
| whitebox_models | 24 份 Slot 3 原创轻量白盒权重（`.pt`） | SpireLens v4.6.0 Slot 3 v2 白盒探针/SAE/微操/问号 LoRA 权重（配合仓库内 30 份 `.npz`/`.json` 共 54 份配件、8.15 MiB，零第三方底模再分发；清单见 `spirelens/models/whitebox/manifest_sha256.json`） |

~~~powershell
python -I -B deploy/assets.py refs --from-dir "$env:STS2_REFS" --install
python -I -B deploy/assets.py vocab --from-dir "$env:STS2_VOCAB" --install
python -I -B deploy/assets.py models --from-dir "$env:STS2_MODELS" --install
python -I -B deploy/assets.py whitebox_models --from-dir "$env:STS2_WHITEBOX_MODELS" --install
~~~

各变量均指向对应的本地目录。只检查已安装文件时执行 `python -I -B deploy/assets.py refs` 等命令。共享词表的 ID 和评分已随项目提供。

## 编译

补齐 refs 后，从仓库根按需运行。以下命令仅编译，不装入游戏。

~~~powershell
dotnet build spirelens/mod/SpireLens.csproj -c Release
dotnet build spirecombat/mod/SpireCombat.csproj -c Release
dotnet build spiretrace/mod/SpireTrace.csproj -c Release
~~~

编译通过只确认程序集接口可用。实际推理还取决于词表、服务环境和相应权重。SpireCombat 或 SpireLens 的可选策略另需相容的 SpireNet 权重。启用服务启动脚本前请检查其依赖安装与网络行为。

## 研究运行端

原始轨迹、训练面板与检查点由运行端管理。每次运行单独建立输入、结果、日志和临时目录。使用 `STS2_RUNTIME` 指向已准备的实验根，按各脚本的显式参数传入工作目录、宿主、词表和面板。v21 采集器、数据集、模型和训练入口位于 [v21/kit](../spirelens/research/v21/kit/)。到门重放还需六份冻结的划分文件、相应的 Linux 宿主、策略和已授权游戏环境。仅凭匿名评测表无法重建这些输入。
