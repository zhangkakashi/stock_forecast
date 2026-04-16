# 📈 股票价格预测 (LSTM / GRU / Transformer / Hybrid)

[English README](README.md)

基于深度学习的股票收盘价预测工具。支持 **LSTM、GRU、Transformer、Hybrid (XGBoost+LSTM)** 四种模型，使用 Yahoo Finance 历史数据进行训练，预测未来 N 个交易日的收盘价。

**特性：**
- 🚀 **智能缓存** — 数据未变化时自动跳过训练，秒级出结果
- 📊 **一张图对比** — 所有模型预测结果汇总到一张图，只显示近 2 个月历史 + 未来走势
- 📦 **增量下载** — 只拉取缺失的交易日数据
- 🌲 **混合模型** — XGBoost 特征筛选 + 残差修正，LSTM 时序预测

---

## 项目结构

```
stock/
├── main.py                  # 主入口，串联整个流水线
├── requirements.txt         # Python 依赖
├── README.md
├── data/                    # 自动缓存的 CSV 数据
├── outputs/                 # 模型权重、scaler、可视化图表
└── src/
    ├── config.py            # 全局配置（超参数、路径等）
    ├── data_fetcher.py      # 数据下载 & 增量缓存
    ├── feature_engineering.py  # 技术指标 & MinMaxScaler
    ├── dataset.py           # PyTorch Dataset / DataLoader
    ├── model.py             # LSTM / GRU / Transformer / Hybrid 模型定义
    ├── hybrid_model.py      # Hybrid (XGBoost + LSTM) 混合模型
    ├── train.py             # 训练循环（早停 + 学习率调度）
    ├── evaluate.py          # 测试集评估（RMSE / MAE / MAPE）
    ├── predict.py           # 未来 N 天自回归预测
    └── visualize.py         # 可视化（历史 vs 预测 / 未来预测图）
```

---

## 环境准备

### 1. 安装 Python

需要 **Python 3.10+**。

### 2. 创建虚拟环境（推荐）

```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

依赖列表：

| 包 | 用途 |
|---|---|
| `yfinance` | 从 Yahoo Finance 下载股票数据 |
| `torch` | PyTorch 深度学习框架 |
| `numpy` | 数值计算 |
| `pandas` | 数据处理 |
| `scikit-learn` | MinMaxScaler、评估指标 |
| `matplotlib` | 可视化绘图 |
| `ta` | 技术指标计算（RSI、MACD、布林带等） |
| `xgboost` | XGBoost 梯度提升树（Hybrid 模型的特征筛选层） |

---

## 快速运行

### 默认运行（SPY，2015 至今，所有模型，预测未来 10 天）

```bash
python main.py
```

> 不指定 `--model` 时，**默认运行所有模型**（LSTM、GRU、Transformer），依次训练、评估、预测，最后生成一张对比图。

### 查看支持的模型列表

```bash
python main.py --list_models
```

### 指定单个模型

```bash
python main.py --model lstm           # 只跑 LSTM
python main.py --model gru            # 只跑 GRU
python main.py --model transformer    # 只跑 Transformer
python main.py --model hybrid         # 只跑 Hybrid (XGBoost+LSTM)
```

### 运行所有模型（显式指定）

```bash
python main.py --model all
```

### 指定股票代码

```bash
python main.py --ticker AAPL
python main.py --ticker TSLA
python main.py --ticker MSFT
```

### 指定日期范围

```bash
python main.py --ticker AAPL --start 2018-01-01 --end 2025-03-07
```

### 指定预测未来天数

```bash
python main.py --ticker AAPL --future_days 20
```

### 跳过未来预测

```bash
python main.py --future_days 0
```

### 完整示例

```bash
python main.py --ticker AAPL --model transformer --start 2015-01-01 --end 2025-03-07 --future_days 15
```

---

## 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--ticker` | str | `SPY` | 股票代码（Yahoo Finance 格式） |
| `--model` | str | `all` | 模型算法：`lstm`、`gru`、`transformer`、`hybrid`、`all`（全部运行） |
| `--start` | str | `2015-01-01` | 历史数据起始日期 |
| `--end` | str | 今天 | 历史数据结束日期 |
| `--future_days` | int | `10` | 预测未来交易日天数，设为 0 跳过 |
| `--list_models` | flag | — | 列出所有支持的模型并退出 |

---

## 模型算法对比

| 模型 | 说明 | 特点 |
|---|---|---|
| **LSTM** | 长短期记忆网络 | 经典 RNN 变体，擅长时间序列，有遗忘门控制长期记忆 |
| **GRU** | 门控循环单元 | 比 LSTM 参数更少、训练更快，效果通常相当 |
| **Transformer** | 自注意力机制 | 并行计算、能直接建模任意时间步之间的依赖关系 |
| **Hybrid** | XGBoost + LSTM | XGBoost 特征筛选+残差修正 → LSTM 时序预测，兼顾静态特征和时序模式 |

> 不同模型、不同股票的权重分别保存为 `outputs/{TICKER}_best_{model}.pt`，互不覆盖。

---

## 运行流程

程序执行时会依次完成以下步骤：

1. **下载数据** — 从 Yahoo Finance 拉取 OHLCV 数据，自动缓存到 `data/{TICKER}.csv`。再次运行时只增量下载缺失的日期。
2. **特征工程** — 计算技术指标（SMA、EMA、RSI、MACD、布林带、ATR、OBV），然后用 MinMaxScaler 归一化。
3. **构建数据集** — 按 70% / 15% / 15% 划分训练集 / 验证集 / 测试集，回看窗口为 60 个交易日。
4. **训练模型** — 依次训练所选模型。如果数据未变化且已有 checkpoint，**自动跳过训练**。
5. **评估模型** — 在测试集上计算 RMSE、MAE、MAPE。
6. **未来预测** — 用自回归方式逐天预测未来 N 天收盘价。
7. **出图** — 生成**一张合并图**，显示近 2 个月历史走势 + 所有模型的未来预测，并在终端打印对比表格。

---

## 输出文件

运行完成后在 `outputs/` 目录生成：

| 文件 | 说明 |
|---|---|
| `{TICKER}_best_{model}.pt` | 模型权重（按股票+算法分别保存，互不覆盖） |
| `{TICKER}_best_{model}.meta.json` | 训练数据指纹，用于判断是否需要重新训练 |
| `scaler.pkl` | MinMaxScaler，用于反归一化还原真实价格 |
| `{TICKER}_forecast.png` | 近 2 个月历史 + 所有模型未来预测对比图 |

---

## 模型配置

可在 `src/config.py` 中修改超参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `MODEL_TYPE` | `lstm` | 模型架构（`lstm` / `gru` / `transformer`） |
| `SEQ_LEN` | 60 | 回看窗口长度（交易日） |
| `HIDDEN_SIZE` | 128 | LSTM 隐藏层维度 |
| `NUM_LAYERS` | 2 | LSTM 层数 |
| `DROPOUT` | 0.2 | Dropout 比率 |
| `BATCH_SIZE` | 64 | 训练批大小 |
| `LR` | 0.001 | 学习率 |
| `EPOCHS` | 100 | 最大训练轮数 |
| `PATIENCE` | 15 | 早停耐心值 |
| `TRAIN_RATIO` | 0.70 | 训练集比例 |
| `VAL_RATIO` | 0.15 | 验证集比例 |

---

## ⚠️ 免责声明

- 本项目仅供 **学习和研究** 使用。
- LSTM 模型的未来预测存在 **误差累积**，预测天数越多偏差越大。
- **不构成任何投资建议**，请勿依据预测结果进行实际交易。

