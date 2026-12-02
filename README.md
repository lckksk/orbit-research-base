# Orbit Research Base

从 orbitforecast 提取的第一版轨道研究基座，提供可独立测试的数值、评分和坐标组件，
以及有明确输入限制的残差模型参考实现。源码保留 `orbitforecast` Python 命名空间，
便于对照现有实现。分发名为 `orbit-research-base`，请使用独立虚拟环境，避免与原项目安装混用。

## 可用内容

| 能力 | 入口 |
|---|---|
| UTC/TAI 等时标、TEME/GCRS/ITRS 及 IERS 策略 | `infrastructure/time_frames.py` |
| 近地 TLE/OMM、SGP4/dSGP4 边界 | `dynamics/sgp4_adapter.py` |
| 力模型和传播适配代码 | `dynamics/gravity_drag_srp.py` 及其依赖 |
| 回调式批量最小二乘定轨 | `evaluation/orbit_bls.py` |
| RTN 变换、集合和高斯评分 | `evaluation/rtn.py`、`ensemble_scores.py`、`gaussian_metrics.py` |
| 残差 DET/NSDE 的参考模型 | `models/b7_residual_archive.py` 及其依赖 |
| 数据与源码身份 | `infrastructure/provenance.py` |

上表能力的适用条件和迁移状态见 [复用边界](docs/reuse-boundaries.md)。
当前首版包含被选模块的本地源码依赖闭包。完整实验运行器、历史档案和论文工程保留在来源项目。

## 最小开始

使用 Python 3.11 新建独立环境，然后在仓库根目录执行。

```powershell
python -m pip install -e ".[test]"
python -m pytest tests/test_ensemble_scores.py tests/test_gaussian_metrics.py tests/test_orbit_bls.py -q
python examples/score_forecast.py
```

RTN 与神经模型需要 `.[neural]`，SGP4 对照需要 `.[sgp4]`。
全部继承测试在具备这些依赖的环境中执行 `python -m pytest -q`。
数值后端所需的 Tudat、Orekit、Java、重力场和星历数据须按使用场景单独配置。
`environments/upstream-windows.yml` 保存源项目环境配方，仅作为环境移植依据。
首版验证结果和实际依赖版本见 `provenance/validation.json`。

## 开始新研究

先填写 [研究设置](configs/study.example.yaml)，明确对象、输入支持、历史弧、预报范围、
时间划分、参照、主要指标和成本范围。随后选用实际需要的模块，记录版本与配置。
将数据、模型和长日志置于项目产物目录，用来源清单连接。
通用协作技能位于独立的 `research-agent-skills` 仓库，可按任务选取。

## 来源和发布

`provenance/source-manifest.json` 记录实际复制内容、逐文件 SHA256 和来源 Git HEAD。
从工作树提取的内容以文件哈希识别，HEAD 单独记录。
本项目源码采用 [MIT License](LICENSE)。第三方依赖和外部数据适用各自的许可条款。
