# GapTrack3D 验收记录

2026-12-12 · Windows 11 · i7-12700H · 本机 Anaconda Python 3.12.7

## 输入、实验和测试

开发集与留出集分开。代码运行在本机 CPU。以下日志源于最终检查。工具命令统一以 `python -E -s -B` 开头，进程环境中将 MKL、OpenBLAS、OpenMP 线程数设为 1。数据检查的列依次为序列、帧位数、检测行、标注行、最后检测帧、最后标注帧。

~~~text
>>> tools/data_check.py
0012 79 248 354 77 77
0006 271 918 1446 269 269
0014 107 654 798 105 105
0001 448 4418 4271 446 446
0008 391 1809 2088 389 389
0010 295 1131 1323 293 293
0013 341 1147 2410 339 339
0015 377 1738 3495 375 375
0016 210 1458 4145 208 208
0018 340 2311 1794 338 338
0019 1060 4699 11192 1058 1058
OK 23 files / 6952430 bytes / 11 sequences / 3919 frame slots
exit_code=0
>>> tools/track.py
0012 E5 frames 79 empty 1 observed track boxes 193
exit_code=0
>>> tools/summarize.py
SHA-256 OK: 22 frozen files, lock 15b7f1c3204e060746610c9f2bfaab8ee4b08486b130b5ad8076c31dbf635a60
Pairing OK: 1940 events, 9700 method trials
Original OK: 110 sequence scores, 19595 frame timings
summary.csv 1040 8d73317c377f982474c5d6a7669afbb00826cb130c1fa9e9bed1a3f247bc2fc9
paired.csv 416 f97e8f23e55b24bc7a7b5161d3a8633c0946fc3a156ab388dacf39a1ac4c4650
original_summary.csv 130 8f2826c4fd6fc9ee7c44ddae5fcf102ead6ee20f879da8d2c4b77711c0ab1707
latency_summary.csv 65 4970e8f68a6f00bd10b6d99ec21c990c6be3ffe2294997a3da2c499ec9c32c97
{'split': 'holdout', 'seq': 'ALL', 'threshold': 0.5, 'gap': 5, 'subset': 'all', 'comparison': 'E5-E2', 'n': 169, 'e5_recovered': 164, 'base_recovered': 164, 'delta_recovered_pp': 0.0, 'e5_wrong': 0, 'base_wrong': 0, 'delta_wrong_pp': 0.0, 'wins': 0, 'losses': 0, 'ties': 169, 'wrong_avoided': 0, 'wrong_added': 0, 'wrong_ties': 169}
{'split': 'holdout', 'seq': 'ALL', 'threshold': 0.5, 'gap': 5, 'subset': 'all', 'comparison': 'E5-E4', 'n': 169, 'e5_recovered': 164, 'base_recovered': 164, 'delta_recovered_pp': 0.0, 'e5_wrong': 0, 'base_wrong': 0, 'delta_wrong_pp': 0.0, 'wins': 0, 'losses': 0, 'ties': 169, 'wrong_avoided': 0, 'wrong_added': 0, 'wrong_ties': 169}
exit_code=0
>>> -m pytest -q
..............................................                           [100%]
46 passed in 0.91s
exit_code=0
2026-12-12T10:18:52.5072990+08:00
~~~

测试覆盖旋转矩形的角点、交集和高度，含禁边分配与穷举对照，角度跨界，预测与更新，空帧与序列重置，过期边界，冲突候选，交叉轨迹，真实 0012 去除标注后的回放，事件选择和计分，配对分母及零样本情况。测试还将 0012 的克隆分支结果与独立从第一帧完整回放逐项比较。

## 在独立目录复跑

保留正式结果，另在独立目录中依次执行 `tools/data_check.py`、`tools/tune.py`、`tools/freeze.py`、`tools/experiment.py`、`tools/summarize.py`。各命令均以 0 退出。SHA-256 比较包含事件清单、配置、逐事件结果、原始指标和汇总。计时及峰值内存会浮动，排除在逐字节复核之外。

~~~text
IDENTICAL configs/selected.json 06B4C43F674C21C55B68CC5A5F9CCB629CB15C7EC81A1020964D0E3E423F5EFA
IDENTICAL configs/frozen.json 15B7F1C3204E060746610C9F2BFAAB8EE4B08486B130B5AD8076C31DBF635A60
IDENTICAL reports/tuning.csv A3D053527367957B6BF38C21ADB869B508E84262F28944A2A50E13B6BD725AD6
IDENTICAL reports/data_check.csv 31BB007FD02AB338543F4D11A5C68041F1B4E24850F73ABCB76E2720D8BA0D26
IDENTICAL reports/interventions.json 282AD3954543B5530925F76A925EC4452C84FEC05F5914FFEF195A2F40195805
IDENTICAL reports/exclusions.csv 5500EC6A8148DD4FDAED7D7F0EA9DB0AE34429D490142AEF3B9EFE5068A6AE60
IDENTICAL reports/raw_by_sequence.csv 59680F02BF2FB423723E1F4436A88199198B041CC7B39027C70D96D100BEA16C
IDENTICAL reports/event_results.csv 7CA6D5D5B1048BD839C445FC81B27BF3211F8F5103DF3F0DF7360CA6F6E534C1
IDENTICAL reports/summary.csv 8D73317C377F982474C5D6A7669AFBB00826CB130C1FA9E9BED1A3F247BC2FC9
IDENTICAL reports/paired.csv F97E8F23E55B24BC7A7B5161D3A8633C0946FC3A156AB388DACF39A1AC4C4650
IDENTICAL reports/original_summary.csv 8F2826C4FD6FC9EE7C44DDAE5FCF102EAD6EE20F879DA8D2C4B77711C0AB1707
REPLAY PASS count=11
~~~

## 交互与媒体

| 对象 | 实际检查 | 结果 |
| --- | --- | --- |
| 回放模板 | 真实数据，Edge 无界面模式，6 个案例，323 条帧记录分别打开及关闭离线评估 | 646 种帧状态、2,602 项断言通过。检查切换输入、暂停、逐帧、滑条、缩放、边界和三个关键帧 |
| 结果页 | 数据集、IoU、分母、对照各 2 种选择，再切换 4 档缺口 | 64 组组合通过。核对曲线、表格行数、非有限输出和默认主比较 |
| 演示视频 | Windows Media Foundation H.264，1600 × 900，20 fps | 744 帧全部解码，37.2 秒。抽查 8.75、21.55、31.45 秒。72 个原始帧位以慢放和关键帧停留呈现 |
| 无标注入口 | 只提供 0012 检测与帧表，执行测试和单序列命令 | 79 帧位，末尾 1 个空帧。命令输出 193 个带观测的确认轨迹框 |

## 复核范围

本轮验证项目工程及实验的可复现性。主假设的验收另见[实验报告](RESULTS.md)。单次 P50/P95 不作为不同实现间的显著速度结论。未使用付费 API、云端训练或专用硬件。没有测试视觉检测器、完整点云输入或真实道路部署。
