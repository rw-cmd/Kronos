# Kronos Docker 镜像（CPU / GPU）

本仓库提供两个独立镜像：`kronos-cpu:local` 用于无 GPU 的 Linux 容器，`kronos-gpu:local` 通过 NVIDIA CUDA 运行同一套 Kronos 推理、股票预测和测试。镜像基于上游源码提交 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`，并包含本 fork 的 Docker、GPU 与股票预测扩展。

## 镜像内容

| 项目 | 版本/说明 |
| --- | --- |
| 基础镜像 | CPU：`python:3.11-slim-bookworm`（Python 3.11.18）；GPU：`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`（Python 3.11.11，官方预构建） |
| PyTorch | CPU：`2.6.0+cpu`；GPU：`2.6.0+cu124`（CUDA 12.4，cuDNN 9） |
| NumPy | `1.26.4` |
| pandas | `2.2.2` |
| Matplotlib | `3.9.3` |
| 其他直接依赖 | 按仓库 `requirements.txt` 固定版本安装 |
| 测试框架 | `pytest==8.3.5` |
| 美股交易日历 | `exchange-calendars==4.13.4`（及其固定版本传递依赖） |
| 运行用户 | 非 root 用户 `kronos`（uid 10001），工作目录 `/app` |
| 镜像大小 | CPU：约 1.7 GB；GPU：约 9.92 GB（共享官方基础镜像的层） |

两个镜像都显式设置 `--only-binary=:all:`，不会从源码编译 NumPy、Matplotlib 或 PyTorch。`docker/constraints.txt` 将 NumPy 固定在 1.26.4，以匹配仓库固定的 pandas 2.2.2 和 Matplotlib 3.9.3。GPU 版只包含推理所需的 CUDA 运行库，不包含完整的 CUDA 编译器工具链。

## 构建

需要正在运行的 Docker 引擎（本机使用 Docker Desktop 的 Linux 容器模式）：

```powershell
cd D:\code\Kronos

# CPU 镜像
docker build --progress=plain -t kronos-cpu:local .

# GPU 镜像（独立标签，不替换 CPU 镜像）
# 建议先在 Docker Desktop 的 Images -> Pull 中下载官方基础镜像：
#   pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
# 已下载后使用 --pull=false，避免重复拉取，只安装剩余小型 Python 依赖
docker build --pull=false --progress=plain -f Dockerfile.gpu -t kronos-gpu:local .
```

首次构建需要下载 Python 基础镜像、PyTorch 及其他依赖，耗时取决于网络。GPU 版基于约 9.54 GB 的官方 PyTorch CUDA 12.4 runtime 镜像，构建时从 PyPI 只安装剩余 Python 依赖，最终约 9.92 GB；约 409 MB 的 Kronos-base 权重在第一次使用 `--model base` 时下载到 Hugging Face 缓存卷，不进入镜像。CPU 与 GPU 镜像分别构建、互不覆盖。若本地没有该基础镜像，也可直接在 `docker build` 中拉取；本机访问 Docker Hub 较慢，因此先在 Docker Desktop 中单独下载更可控。

GPU 版运行还需要：

- 宿主机 NVIDIA 驱动和 WSL2 GPU 支持正常（本机已确认 RTX 3060 在 WSL2 中可见）。
- Docker 引擎启用 `nvidia` runtime；Docker Desktop 使用 Linux 容器。
- `docker run` 时传入 `--gpus all`（见下）。

## 运行功能测试

镜像的默认命令是运行 `tests/` 下的全部测试（上游 CPU 回归测试 + 本次新增的离线数据/日历测试 + 可选 CUDA 冒烟测试）：

```powershell
docker volume create kronos-hf-cache
docker run --rm -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local
```

GPU 镜像要用 `--gpus all` 启动，Docker 才会把 GPU 注入容器：

```powershell
docker run --rm --gpus all -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-gpu:local
```

首次运行会从 Hugging Face Hub 下载测试所需的 `Kronos-Tokenizer-base` 和 `Kronos-small`。把 Hugging Face 缓存目录挂载到命名卷后，重复测试会复用已下载的权重；不挂载卷也能运行，只是每次新容器都会重新下载。CPU 镜像中的 CUDA 测试会显示为 skipped；GPU 镜像在 `--gpus all` 下会实际运行 CUDA 测试。

若需要查看详细输出：

```powershell
docker run --rm -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local `
  python -m pytest -v -s --durations=10 tests/test_kronos_regression.py
```

进入容器交互操作：

```powershell
docker run --rm -it -v kronos-hf-cache:/home/kronos/.cache/huggingface kronos-cpu:local bash
```

## 预测美股：META 未来 5 个交易日

预测入口是 `scripts/forecast_stock.py`。以下 CPU 命令会在容器内下载 META 日线、加载 Kronos-small，并采样 100 条未来路径：

```powershell
New-Item -ItemType Directory -Force -Path .\outputs | Out-Null

docker run --rm `
  -v kronos-hf-cache:/home/kronos/.cache/huggingface `
  -v "${PWD}\outputs:/app/outputs" `
  kronos-cpu:local `
  python scripts/forecast_stock.py --symbol META --horizon 5 --lookback 400 --paths 100 --seed 42
```

同一脚本可在 GPU 镜像中使用 CUDA，并用 `--model small|base` 切换模型：

```powershell
# GPU + Kronos-small
docker run --rm --gpus all `
  -v kronos-hf-cache:/home/kronos/.cache/huggingface `
  -v "${PWD}\outputs:/app/outputs" `
  kronos-gpu:local `
  python scripts/forecast_stock.py --symbol META --horizon 5 --lookback 400 --paths 100 --seed 42 `
    --model small --device cuda --output-dir /app/outputs/meta_gpu_small

# GPU + Kronos-base（102.3M 参数，约 0.4 GB 权重）
docker run --rm --gpus all `
  -v kronos-hf-cache:/home/kronos/.cache/huggingface `
  -v "${PWD}\outputs:/app/outputs" `
  kronos-gpu:local `
  python scripts/forecast_stock.py --symbol META --horizon 5 --lookback 400 --paths 100 --seed 42 `
    --model base --device cuda --output-dir /app/outputs/meta_gpu_base
```

- `--model`：`small`（默认，24.7M 参数）或 `base`（102.3M 参数）。两者都使用同一个固定的 `Kronos-Tokenizer-base` revision（与仓库回归测试一致）和 512 上下文；base 权重约 409 MB。使用不同 `--output-dir` 可保留 small/base 两份结果，避免互相覆盖。
- `--device`：`auto`（默认，有 CUDA 就用 `cuda:0`，否则 CPU）、`cpu` 或 `cuda`。在 GPU 镜像中需用 `docker run --gpus all` 暴露 GPU；显式 `--device cuda` 在无 CUDA 时会报错，而不是静默退回 CPU。CPU 镜像安装的是 CPU 版 PyTorch，`auto` 会选择 CPU。
- `summary.json` 的 `model` 字段记录实际模型 ID、size、参数量、revision；`runtime` 字段记录实际 device、PyTorch/CUDA 版本、GPU 名称、显存及 GPU 峰值显存。

不指定 `--output-dir` 时结果写到宿主机 `outputs\<symbol>\`（META 为 `outputs\meta\`）。上面的 GPU 示例显式写到 `outputs\meta_gpu_small\` 和 `outputs\meta_gpu_base\`，以便保留 CPU/GPU、small/base 的对比结果：

| 文件 | 内容 |
| --- | --- |
| `forecast.csv` | 未来交易日每天的平均预测 OHLCV、amount 代理值、收盘价 P10/P50/P90、最小/最大/标准差及相对最后收盘价的变化 |
| `scenarios.csv` | 每条采样路径、每一天的原始预测值（100 条路径 × 5 天 = 500 行） |
| `history.csv` | 实际送入模型的最近 400 条历史日线，包括估算的 amount |
| `summary.json` | 数据日期、模型及 revision、采样参数、预测值、耗时和免责声明 |
| `forecast.png` | 最近 120 个交易日收盘价、未来 5 天均值路径和 10%-90% 区间图 |

数据与推理口径：

- 数据来自 Yahoo Finance 公开 chart 接口的日线，脚本下载约 3 年 OHLCV，最后只把最近 `--lookback`（默认 400，最大 512）条送入模型。
- 使用未复权的实际 OHLC 和 Yahoo 提供的成交量；Yahoo 日线没有成交额字段，脚本用 `volume × mean(open, high, low, close)` 作为 `amount` 代理值，这也和 `KronosPredictor` 对缺失 amount 的填充方式一致。
- 若行情源返回当前尚未收盘的当日 K 线，脚本会丢弃它，只用已完成的交易日。
- 未来日期来自 XNYS 交易日历（Nasdaq 与 NYSE 共享常规休市日），自动跳过周末及圣诞节/元旦等休市日。
- 默认使用和仓库回归测试相同的固定 revision：`NeoQuasar/Kronos-small` + `NeoQuasar/Kronos-Tokenizer-base`；`--model base` 切换到固定 revision 的 `NeoQuasar/Kronos-base`。CPU 与 GPU 镜像使用相同 Python 依赖和浮点分析口径，但 GPU 采样可能因不同的随机数实现而得到不同路径。
- 采样参数为温度 1.0、top-p 0.9、top-k 关闭；每条路径独立采样，输出中的 P10/P90 是 100 条路径的 10%/90% 分位，表示模型采样不确定性，不是收益保证。
- 脚本需要网络访问 Hugging Face（第一次）和 Yahoo Finance；后者的公开接口可能限流或变更。`outputs/` 已加入 Git 忽略和 Docker 忽略列表，不会进入镜像或提交。

## 已验证的结果

2026-12-24 在本机 Docker Desktop（Linux 容器，amd64）中完成初版构建；2026-12-25 加入股票预测入口；2026-12-26 完成 GPU 镜像/Kronos-base 选项并重新验证。最终 CPU 镜像默认测试结果：

```text
10 passed, 1 skipped, 14 warnings in 39.88s
```

最终 GPU 镜像（`docker run --rm --gpus all ... kronos-gpu:local`）的默认测试结果：

```text
11 passed, 14 warnings in 21.21s
```

两个镜像都包含 4 个原仓库真实权重 CPU 回归/MSE 用例（全部通过）和 6 个离线单元测试（Yahoo 响应解析、未收盘 K 线剔除、美股节假日日期、lookback 校验、small/base 与设备选项解析）。CPU 镜像中只有 1 个仅在 CUDA 环境运行的 GPU 张量冒烟测试 skipped；GPU 镜像通过 `--gpus all` 运行了该测试，因此为 11 passed。回归测试此前首次运行的时间与详细指标为 `4 passed, 2 warnings in 56.31s`：

- 两种上下文长度（512、256）的单次预测结果与回归基准对比；
- 两种上下文长度下的多组预测 MSE 与基准值对比。

实际数值：

| 用例 | 结果 |
| --- | --- |
| 回归 512 | 最大绝对误差 0.4375，最大相对误差 7.03e-07（允许 rtol 1e-5） |
| 回归 256 | 最大绝对误差 0.8125，最大相对误差 2.04e-06（允许 rtol 1e-5） |
| MSE 512 | 0.008979009857，与基准 0.008979 相差 9.86e-09 |
| MSE 256 | 0.003741506858，与基准 0.003741 相差 5.07e-07（允许 1e-6） |

当前测试运行出现的警告来自 Matplotlib 与 pyparsing 的弃用提示，不影响测试结果。

### META 预测实跑结果：CPU / GPU、small / base

2026-12-26 用最终 CPU/GPU 镜像分别实跑。数据与参数相同：Yahoo META 日线 752 条（2023-12-27 至 2026-12-24），最后 400 条上下文（2025-05-23 至 2026-12-24），最后实际收盘价 **736.89 USD**，预测未来 5 个交易日、100 条采样路径、seed 42、lookback 400、temperature 1.0、top-p 0.9。GPU 为 RTX 3060 12GB，`torch==2.6.0+cu124`、CUDA 12.4：

| 模型 / 设备 | 脚本内部耗时（含取数/加载） | 容器墙钟耗时 | GPU 峰值分配显存 | 最后一日平均预测价 USD |
| --- | ---: | ---: | ---: | ---: |
| Kronos-small / CPU | 36.8 s | 43.3 s | — | 672.85 |
| Kronos-small / CUDA | 14.3 s | 22.1 s | 133.5 MiB | 668.43 |
| Kronos-base / CUDA | 127.1 s | 136.0 s | 444.2 MiB | 660.31 |

同一套 100 条路径、同一数据窗口下，GPU small 相比 CPU small 的脚本内部耗时约 **2.6×加速**（端到端约 2.0×）；GPU base 比 GPU small 慢约 **8.9×**。GPU small 与 CPU small 的随机数实现不同，因此路径分位数和均值略有差异，但方向一致。`--device auto` 在 GPU 镜像中实际解析为 `cuda:0`，在 CPU 镜像中为 `cpu`。

GPU 运行的每天平均预测收盘价（USD）：

| 交易日 | small / CUDA | base / CUDA |
| --- | ---: | ---: |
| 2026-12-28 | 707.24 | 712.85 |
| 2026-12-29 | 693.49 | 699.11 |
| 2026-12-30 | 678.69 | 682.79 |
| 2026-12-31 | 673.71 | 669.73 |
| 2027-01-04 | 668.43 | 660.31 |

最后一天的 small/CUDA P10-P50-P90 分别是 610.61 / 675.95 / 704.45；base/CUDA 是 636.27 / 662.16 / 682.66。small/base 在这个输入上均给出下行走势，base 的均值更低、区间也更紧；这只是单一时间点、单一模型参数下的采样结果，不代表 base 的实际预测准确率一定更高，更不能作为投资建议。

最终预测文件保留在：

- CPU small：[outputs/meta](D:/code/Kronos/outputs/meta)（2026-12-25 的首轮 CPU 结果数值一致；2026-12-26 已用最终脚本重跑并写入 runtime 信息，耗时如上表）
- GPU small：[outputs/meta_gpu_small](D:/code/Kronos/outputs/meta_gpu_small)
- GPU base：[outputs/meta_gpu_base](D:/code/Kronos/outputs/meta_gpu_base)

CPU small 的逐日 100 路径均值 / P10 / P50 / P90 结果（与最初实跑一致）：

| 交易日 | 平均预测收盘价 USD | P10 | P50 | P90 | 相对 736.89 的变化（均值） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-12-28 | 714.87 | 701.51 | 716.53 | 732.73 | -2.99% |
| 2026-12-29 | 699.40 | 666.63 | 705.90 | 724.42 | -5.09% |
| 2026-12-30 | 684.71 | 649.46 | 686.07 | 714.63 | -7.08% |
| 2026-12-31 | 680.14 | 636.16 | 686.35 | 716.25 | -7.70% |
| 2027-01-04 | 672.85 | 620.33 | 682.30 | 708.15 | -8.69% |

这些结果表示在该模型、该 400 日上下文、该随机种子和采样参数下，**100 条采样路径的平均值**呈下降方向，且不确定性随时间扩大；P10-P90 区间只是这 100 条生成路径的分位数，不是对未来概率的严格置信区间。模型预测不是投资建议，也不是对未来价格的保证。

## 范围说明

- `kronos-cpu:local` 仅用于 CPU；`kronos-gpu:local` 内置 CUDA 12.4 版 PyTorch，但必须通过 `--gpus all` 把宿主机 NVIDIA GPU 暴露给容器。GPU 版未内置宿主机驱动或 CUDA 编译器；本机 RTX 3060 12GB 已验证，其他显卡需具备兼容的 NVIDIA 驱动与计算能力。
- 预测脚本目前面向 Yahoo Finance 可获取的**美股日线**，不是面向 A 股或分钟线的通用交易系统。A 股可参考仓库原有的 `examples/prediction_cn_markets_day.py`（还需要 akshare 等额外依赖）。
- 未安装 `finetune/` 使用的 Qlib 等额外训练依赖，也未安装 `webui/requirements.txt` 中的 Flask/Plotly 等 Web 依赖。
- 模型权重不在镜像内，首次运行测试或预测时下载到挂载的 Hugging Face 缓存卷。
