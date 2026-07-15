# mr-Diff 复现指南

本仓库用于复现 ICLR 2024 论文 **Multi-Resolution Diffusion Models for Time Series Forecasting**（mr-Diff）。

> 面向后续 agent：先读本文，再读 `data/README.md` 了解数据集细节。

---

## 1. 快速开始

```bash
# 环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate timediff

# 必须在 mrDiff 目录下运行（代码使用 ../datasets 相对路径）
cd /root/autodl-tmp/mrDiff

# 示例：ETTh1 单变量训练
python -u iclr24_main_default.py \
  --dataset ETTh1 \
  --features S \
  --seq_len 336 \
  --label_len 336 \
  --pred_len 168 \
  --smoothed_factors 5 25 51 \
  --train_epochs 200 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --gpu 0 \
  --patience 10 \
  --tag paper_etth1
```

训练结束后会自动测试，指标写入 `result.txt`，模型与可视化保存在 `checkpoints/`。

---

## 2. 目录结构

```
/root/autodl-tmp/
├── mrDiff/                          # 本仓库（代码 + 真实数据）
│   ├── iclr24_main_default.py       # 训练入口
│   ├── exp/exp_main.py              # 训练/测试逻辑
│   ├── data/                        # 真实数据存放处
│   ├── logs/                        # 训练日志
│   ├── checkpoints/                 # 模型 checkpoint + 可视化 png
│   └── result.txt                   # 测试结果汇总
│
└── datasets/                        # 路径适配层（软链，供代码读取）
    ├── SCINet_timeseries/ETT-data/ETT/
    ├── prediction/data_autoformer/
    └── prediction/data_depts/
```

**关键约定**

- 真实数据在 `mrDiff/data/`
- 代码从 `mrDiff/` 运行时读取 `../datasets/...`
- 不要改 `iclr24_main_default.py` 里的路径，优先维护 `datasets/` 软链

---

## 3. 环境

| 项 | 说明 |
|----|------|
| Conda 环境 | `timediff` |
| Python 包 | 见 `requirements.txt`（另需 PyTorch + CUDA） |
| GPU | 单卡 `--gpu 0`；多数据集建议**串行**训练，避免 OOM |

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 4. 九个数据集（论文 Appendix B）

| 论文名 | `--dataset` | 文件位置 | 维度×长度 | pred_len |
|--------|-------------|----------|-----------|----------|
| ETTh1 | `ETTh1` | `data/ETT-small/ETTh1.csv` | 7×17420 | 168 |
| ETTm1 | `ETTm1` | `data/ETT-small/ETTm1.csv` | 7×69680 | 192 |
| Electricity | `autoformer_ECL` | `data/electricity/electricity.csv` | 321×26304 | 168 |
| Traffic | `autoformer_traffic` | `data/traffic/traffic.csv` | 862×17544 | 168 |
| Weather | `autoformer_weather` | `data/weather/weather.csv` | 21×52696 | 672 |
| Exchange | `autoformer_exchange` | `data/exchange_rate/exchange_rate.csv` | 8×7588 | 14 |
| Wind | `autoformer_wind` | `data/wind/wind.csv` | 7×48673 | 192 |
| Caiso | `caiso` | `data/caiso/caiso_20130101_20210630.csv` | 10×74472 | 720 |
| NorPool | `production` | `data/nordpool/production.csv` | 18×70128 | 720 |

- 单变量实验：`--features S`
- 多变量实验：`--features M`，Caiso/NorPool 用 `caiso_m` / `production_m`
- Wind 数据来自 PaddleSpatial，`target` 列已重命名为 `wind_power`

### 数据来源

| 来源 | 数据集 |
|------|--------|
| HuggingFace `thuml/Time-Series-Library` | ETT / Electricity / Traffic / Weather / Exchange |
| PaddleSpatial | Wind |
| DEPTS Google Drive（`DEPTS_data.zip`） | Caiso / NorPool |

---

## 5. 软链检查（agent 必做）

在 `mrDiff/` 下运行前，确认以下路径可读：

```bash
ls ../datasets/SCINet_timeseries/ETT-data/ETT/ETTh1.csv
ls ../datasets/prediction/data_autoformer/electricity/electricity.csv
ls ../datasets/prediction/data_depts/caiso/caiso_20130101_20210630.csv
ls ../datasets/prediction/data_depts/nordpool/production.csv
```

若软链丢失，从 `mrDiff/data/` 重建，例如：

```bash
mkdir -p /root/autodl-tmp/datasets/SCINet_timeseries/ETT-data/ETT
mkdir -p /root/autodl-tmp/datasets/prediction/data_autoformer
mkdir -p /root/autodl-tmp/datasets/prediction/data_depts

ln -sfn /root/autodl-tmp/mrDiff/data/ETT-small/ETTh1.csv \
  /root/autodl-tmp/datasets/SCINet_timeseries/ETT-data/ETT/ETTh1.csv
ln -sfn /root/autodl-tmp/mrDiff/data/ETT-small/ETTm1.csv \
  /root/autodl-tmp/datasets/SCINet_timeseries/ETT-data/ETT/ETTm1.csv
ln -sfn /root/autodl-tmp/mrDiff/data/electricity \
  /root/autodl-tmp/datasets/prediction/data_autoformer/electricity
ln -sfn /root/autodl-tmp/mrDiff/data/traffic \
  /root/autodl-tmp/datasets/prediction/data_autoformer/traffic
ln -sfn /root/autodl-tmp/mrDiff/data/weather \
  /root/autodl-tmp/datasets/prediction/data_autoformer/weather
ln -sfn /root/autodl-tmp/mrDiff/data/exchange_rate \
  /root/autodl-tmp/datasets/prediction/data_autoformer/exchange_rate
ln -sfn /root/autodl-tmp/mrDiff/data/wind \
  /root/autodl-tmp/datasets/prediction/data_autoformer/wind
ln -sfn /root/autodl-tmp/mrDiff/data/caiso \
  /root/autodl-tmp/datasets/prediction/data_depts/caiso
ln -sfn /root/autodl-tmp/mrDiff/data/nordpool \
  /root/autodl-tmp/datasets/prediction/data_depts/nordpool
```

---

## 6. 已修复的代码问题

复现过程中已 patch，后续 agent 一般无需再改：

| 文件 | 问题 | 修复 |
|------|------|------|
| `data_process/etth_dataloader.py` | pandas 2.x 不支持 `.drop(..., 1)` | 改为 `.drop(..., axis=1)` |
| `utils/tools.py` | NumPy 2.x 移除 `np.Inf` | 改为 `np.inf` |
| `exp/exp_main.py` | 测试阶段 `inputx = np.array(inputx)` 因 batch 不等长崩溃 | 改为 `np.concatenate` |

---

## 7. 论文默认超参

除 `pred_len` 外，九个数据集共用：

```
--features S
--seq_len 336
--label_len 336
--smoothed_factors 5 25 51
--train_epochs 200
--batch_size 64
--learning_rate 0.001
--patience 10
--gpu 0
```

**OOM 时**：Weather（672）、Caiso/NorPool（720）可降 `--batch_size` 到 32 或 16。

### 各数据集训练命令模板

```bash
# ETTm1
python -u iclr24_main_default.py --dataset ETTm1 --features S --pred_len 192 --tag paper_ettm1 [其余同上]

# Electricity
python -u iclr24_main_default.py --dataset autoformer_ECL --features S --pred_len 168 --tag paper_ecl [其余同上]

# Traffic
python -u iclr24_main_default.py --dataset autoformer_traffic --features S --pred_len 168 --tag paper_traffic [其余同上]

# Weather
python -u iclr24_main_default.py --dataset autoformer_weather --features S --pred_len 672 --tag paper_weather [其余同上]

# Exchange
python -u iclr24_main_default.py --dataset autoformer_exchange --features S --pred_len 14 --tag paper_exchange [其余同上]

# Wind
python -u iclr24_main_default.py --dataset autoformer_wind --features S --pred_len 192 --tag paper_wind [其余同上]

# Caiso（建议 batch_size 32）
python -u iclr24_main_default.py --dataset caiso --features S --pred_len 720 --batch_size 32 --tag paper_caiso [其余同上]

# NorPool
python -u iclr24_main_default.py --dataset production --features S --pred_len 720 --batch_size 32 --tag paper_nordpool [其余同上]
```

### 后台训练 + 日志

```bash
mkdir -p logs
nohup env PYTHONUNBUFFERED=1 python -u iclr24_main_default.py \
  ... > logs/<name>_train.log 2>&1 &
tail -f logs/<name>_train.log
```

---

## 8. 当前进度（截至 2026-07-15）

**9/9 数据集正式训练已完成**（单变量 `--features S`，论文 pred_len）

| 数据集 | tag | pred_len | MAE | 日志 |
|--------|-----|----------|-----|------|
| ETTh1 | `paper_etth1` | 168 | 0.225 | `logs/etth1_train.log` |
| ETTm1 | `paper_ettm1` | 192 | 0.173 | `logs/paper_ettm1_train.log` |
| Electricity | `paper_ecl` | 168 | 0.411 | `logs/paper_ecl_train.log` |
| Traffic | `paper_traffic` | 168 | 0.249 | `logs/paper_traffic_train.log` |
| Weather | `paper_weather` | 672 | 0.114 | `logs/paper_weather_train.log` |
| Exchange | `paper_exchange` | 14 | 0.110 | `logs/paper_exchange_train.log` |
| Wind | `paper_wind` | 192 | 1.293 | `logs/paper_wind_train.log` |
| Caiso | `paper_caiso` | 720 | 0.253 | `logs/paper_caiso_train.log` |
| NorPool | `paper_nordpool` | 720 | 0.708 | `logs/paper_nordpool_train.log` |

串行队列脚本：[`scripts/train_remaining_8.sh`](scripts/train_remaining_8.sh)  
队列总日志：`logs/queue_master.log`（2026-07-15 01:09–03:35，无错误）  
测试结果汇总见 [`result.txt`](result.txt)。

---

## 9. 训练流程说明

```
iclr24_main_default.py
  └─ Exp_Main(args)
       ├─ _get_data()      # 按 --dataset 选 dataloader
       ├─ train()          # Adam + early stopping → checkpoints/<setting>/checkpoint.pth
       └─ test()           # 加载 best checkpoint，输出 MAE/MSE 等到 result.txt
```

- `setting` 命名格式：`DDPM_<data>_ftS_sl336_ll336_pl168_lr0.001_bs64_invFalse_itr0_<tag>`
- 仅测试已有模型：加 `--evaluate True`，且 `setting` 需与训练时一致

---

## 10. 网格搜索与多变量实验（论文协议）

按论文 Appendix：先搜 lookback **L**，再搜 stages **S**，最后跑多变量（Table 2）。

### 并行加速

单任务 GPU 显存占用较低时，可并行多个实验（默认 **3 workers**）：

```bash
cd /root/autodl-tmp/mrDiff
conda activate timediff

# 后台全流程（L→S→M，断点续跑，跳过已完成 checkpoint）
WORKERS=3 nohup bash scripts/run_grid_search.sh > logs/grid_master.log 2>&1 &
tail -f logs/grid_master.log

# 手动指定并行度
python scripts/run_grid_search.py --phase all --workers 4 --pipeline

# 仅跑 Phase L
python scripts/run_grid_search.py --phase L --workers 3
```

| 参数 | 说明 |
|------|------|
| `--workers N` | 同时运行的训练任务数（默认见 `experiment_grid.yaml`） |
| `--pipeline` | 某数据集 L 完成后立即开始其 S 网格 |
| `--dataset Weather` | 仅跑指定数据集 |

OOM 时自动减半 `batch_size`；并行 OOM 时将 `WORKERS=2` 或 `1`。

### 结果文件

| 文件 | 内容 |
|------|------|
| `results/grid_search.csv` | 每次实验记录 |
| `results/grid_summary.md` | 最优超参与论文 Table 1/2 对比 |
| `logs/grid/{L,S,M}/` | 训练日志 |

配置与论文 MAE 目标见 [`scripts/experiment_grid.yaml`](scripts/experiment_grid.yaml)。

---

## 11. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| `FileNotFoundError: ETTh1.csv` | 未在 `mrDiff/` 下运行，或软链丢失 | 检查 cwd 和 `../datasets/` |
| `drop() got an unexpected keyword argument` | pandas 版本 | 已修复，确认用本仓库代码 |
| `AttributeError: Inf` | NumPy 2.x | 已修复 |
| 测试阶段 `ValueError: setting an array element with a sequence` | batch 不等长 | 已修复 |
| CUDA OOM | pred_len 大 / batch 大 / 并行过多 | 降 `--batch_size` 或 `WORKERS` |
| 日志无输出 | Python 缓冲 | 用 `python -u` 或 `PYTHONUNBUFFERED=1` |

---

## 13. 相关文件

| 文件 | 用途 |
|------|------|
| `data/README.md` | 数据集下载与路径说明 |
| `requirements.txt` | Python 依赖 |
| `logs/` | 训练日志 |
| `checkpoints/` | 模型权重与预测可视化 |
| `result.txt` | 测试指标汇总 |

---

## 14. 给后续 agent 的任务清单

网格搜索进行中，见 `results/grid_search.csv` 与 `logs/grid_master.log`。后续可选：

1. 与论文 Table 1 单变量 MAE 对比（见 `result.txt`）
2. 多变量实验：`--features M`，Caiso/NorPool 用 `caiso_m` / `production_m`
3. 重新训练某数据集：`bash scripts/train_remaining_8.sh` 或单独跑第 7 节命令
4. 仅测试已有 checkpoint：`--evaluate True`，`setting` 需与训练 tag 一致
