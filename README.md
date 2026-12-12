# GapTrack3D

**一辆车连续几帧没有检测框，重现时还能找回原来的 ID 吗？**

GapTrack3D 在 CPU 上跟踪 KITTI Tracking 的车辆。输入是现成的 PointRCNN 三维检测框。在线跟踪器逐帧估计车辆状态，离线评估器每次只删除一辆车的连续观测，比较五种关联策略对同一事件的处理。

[实验报告](reports/RESULTS.md) · [跟踪算法与公式](reports/TRACKER.md) · [评估方法](reports/SCORING.md) · [验收记录](reports/VALIDATION.md) · [下载交互式结果页](https://github.com/Jensen03333/GapTrack3D/raw/refs/heads/main/reports/GapTrack3D_results.html)

## 主要发现

在 8 条内部留出序列上，连续漏检 5 帧时，延长保留期的 E2 和加入运动门限、双向歧义拒绝的 E5 均恢复 **164/169**，主比较持平。10 帧档中，E5 有 7 次独自恢复、4 次独自失败。去掉贡献最大的序列 0001 后，E5 反而少恢复 2 次。

| 连续漏检 | 事件数 | E2 正确恢复 | E5 正确恢复 | E5 相对 E2 |
| --- | ---: | ---: | ---: | ---: |
| 1 帧 | 174 | 167（95.98%） | 167（95.98%） | 0 |
| 3 帧 | 171 | 169（98.83%） | 170（99.42%） | +1 |
| 5 帧 | 169 | 164（97.04%） | 164（97.04%） | 0 |
| 10 帧 | 168 | 151（89.88%） | 154（91.67%） | +3 |

在没有人工删框的原始留出序列上，E5 少 3 次身份切换、多 7 次轨迹碎片、多 117 次误报。主评估门限为旋转 3D IoU ≥ 0.50。人工删框用于测试漏检鲁棒性，结论不能直接推广到真实遮挡。

评测覆盖 11 条序列、3,919 个帧位，3 条用于开发，8 条用于留出。两种评估门限下合计 9,700 次方法回放。E5 在 i7-12700H 上的单帧跟踪更新 P95 约 0.75 ms，仅计跟踪步骤。详见[逐序列对照](reports/paired.csv)与[计时记录](reports/latency_summary.csv)。

## 快速开始

使用 Python 3.12，建议在独立虚拟环境中安装[本次实验使用的依赖](requirements.txt)。在仓库根目录运行以下命令即可离线复核已有统计，测试不需要原始数据的模块，并生成交互式结果页。

~~~bash
git clone https://github.com/Jensen03333/GapTrack3D.git
cd GapTrack3D
python -m pip install -r requirements.txt
python -m pytest -q
python tools/summarize.py
python tools/dashboard.py
~~~

没有样例数据时，44 项测试通过，另两项依赖真实输入的测试跳过。生成的 `GapTrack3D_results.html` 位于仓库的上一级。也可直接下载仓库中的[独立结果页](reports/GapTrack3D_results.html)并在浏览器打开，无需本地服务器。

### 运行样例和完整实验

阅读下方数据使用条款后，可将有权使用的文本按[清单](configs/sources.json)中的相对路径放入数据根目录。推荐在当前终端配置 `GAPTRACK_DATA`，使数据保存在项目外。PowerShell 使用 `$env:GAPTRACK_DATA = Join-Path (Get-Location) '../GapTrack3D-data'`，Bash 使用 `export GAPTRACK_DATA="$PWD/../GapTrack3D-data"`。

~~~bash
python tools/data_check.py --fetch --sample
python tools/track.py --seq 0012 --method E5
python -m pytest -q
~~~

`--fetch --sample` 只补齐帧表和 0012 的检测、参考标注。`--fetch` 补齐 23 份固定版本文本，合计约 6.95 MB。去掉 `--fetch` 可只核对本地文件。单序列跟踪仅需帧表和检测框。完整复现会刷新实验输出和计时文件。

~~~bash
python tools/data_check.py --fetch
python tools/tune.py
python tools/freeze.py
python tools/experiment.py
python tools/summarize.py
python tools/demo.py
python tools/dashboard.py
~~~

- [开发集选参规则](reports/SELECTION.md)和[实验设计](reports/DESIGN.md)在留出评测前确定。[冻结清单](configs/frozen.json)覆盖 22 份代码、配置和实验文件。原始样例另有 SHA-256 校验。请保持换行符不变。
- `tools/demo.py` 根据本机数据生成 E2/E5 同步回放。打开上一级的 `GapTrack3D_replay.html`，可逐帧、暂停、切换原始与受控输入，或在离线评估模式下查看参考标注。
- 视频渲染依赖 Windows Media Foundation、Pillow、微软雅黑与 Consolas。在上述数据目录设置下运行 `python tools/render_video.py --input ../demo_data.json --output ../GapTrack3D_demo.mp4`。
- 未设置 `GAPTRACK_DATA` 时，原实验默认从仓库相对路径 `../../work/GapTrack3D-data` 读取。逐帧日志和演示中间文件位于数据根目录的上一级。

## 代码导览

| 模块 | 作用 |
| --- | --- |
| [数据读取](src/gaptrack/data.py)与[框定义](src/gaptrack/types.py) | 保留空帧，分离检测与参考标注 |
| [滤波](src/gaptrack/kalman.py)与[几何](src/gaptrack/geometry.py) | 匀速预测、角度处理、旋转框求交、可行分配 |
| [跟踪器](src/gaptrack/tracker.py) | E1 短保留、E2 延长保留、E3 活跃优先、E4 运动门限、E5 双向歧义拒绝 |
| [事件与计分](evaluation/protocol.py)和[分支回放](evaluation/replay.py) | 在相同历史上制造缺口，重现起三帧内核对原 ID，错接其他车辆优先判错 |
| [批量实验](tools/experiment.py)与[汇总](tools/summarize.py) | 记录事件、逐帧耗时、共同建轨子集与配对差异 |

## 来源和使用范围

- [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 由 Andreas Geiger、Philip Lenz、Raquel Urtasun 等提供，参见 CVPR 2012。[官方数据说明](https://www.cvlibs.net/datasets/kitti/)及 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 规定署名、非商业与相同方式共享要求。
- [AB3DMOT 作者提供的检测结果](https://github.com/xinshuoweng/AB3DMOT/blob/61f3bd72574093e367916c757b4747ca445f978c/docs/KITTI.md)来自 Xinshuo Weng、Jianren Wang、David Held、Kris Kitani（IROS 2020）。检测器 PointRCNN 来自 Shaoshuai Shi、Xiaogang Wang、Hongsheng Li（CVPR 2019）。[上游软件许可](https://github.com/xinshuoweng/AB3DMOT/blob/61f3bd72574093e367916c757b4747ca445f978c/LICENSE)另有规定。
- 仓库提供独立实现、实验索引与统计结果。事件索引记录序列、行号及删框方案。原始检测、参考标注、逐帧轨迹回放和视频不随仓库分发。请遵守来源方的使用条件。
- 项目使用 Codex 多智能体协作开发，线性分配采用 SciPy 求解。未训练检测器，未复现原版 AB3DMOT 的完整流水线。结果采用内部指标，不能直接与官方榜单比较。
