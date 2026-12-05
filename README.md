# tool-use-aug

基于 **BFCL v4** (`bfcl-eval==2026.3.23`) 的本地开源模型工具调用（Function Calling）评测、LoRA SFT 训练与轨迹分析工作台。

---

## 目录

- [架构与核心设计](#架构与核心设计)
- [目录结构](#目录结构)
- [环境配置](#环境配置)
- [BFCL 评测](#bfcl-评测)
- [LoRA SFT 训练与权重导出](#lora-sft-训练与权重导出)
- [轨迹看板（Traceboard）](#轨迹看板traceboard)
- [代码质量检查](#代码质量检查)

---

## 架构与核心设计

项目由**推理后端层（SGLang）**、**评测与训练层（BFCL + LoRA SFT）**和**只读轨迹看板层（Traceboard）**组成，彼此通过本地 HTTP 接口和磁盘上的运行产物目录（`runs/`）解耦：

```text
  configs/eval.yaml                           configs/sft.yaml
          │                                           │
          ▼                                           ▼
  tool_use_aug.eval.run_eval               tool_use_aug.train.{prepare_sft,train_lora}
  - 校验配置 / 独占文件锁 / 原子发布          - Glaive 数据清洗与 BFCL 防泄漏去重
  - 拉起本地 SGLang 服务                      - BF16 LoRA SFT（仅 assistant 计算 loss）
  - BFCL 生成 → ID/异常校验 → 官方评分        - eval.merge_lora_for_eval 合并导出权重
          │                                           │
          ├──► backends/sglang (Py 3.12)              └──► model_checkpoints/<merged>/
          │      tool_use_aug.backend (OpenAI API :8107)
          │
          ▼
  runs/<run_name>/  （只读评测产物：result/ + score/ + server.log + config.resolved.json）
          │
          ▼
  tool_use_aug.traceboard.server (:8765) + web/ (React + Vite)
  - SQLite 字节偏移索引（缓存至 outputs/traceboard/）
  - 单轮/多轮轨迹归一化 + 可选 BFCL 离线复核诊断
```

关键工程设计：
- **双环境隔离**：根项目固定 Python 3.10（承载 BFCL `2026.3.23`、LoRA 训练与看板后端）；推理后端在 `backends/sglang/` 下维护独立的 Python 3.12 `uv` 环境（SGLang `0.5.23` + PyTorch `cu130`），避免依赖冲突。
- **原子发布与独占锁**：`run_eval` 会在目标 `run_dir` 上持有 `.pipeline.lock`，所有输出先写入临时目录 `.attempt-xxxx/`，仅在“生成 → 校验 → 评分”全部成功后原子替换发布，中途失败不破坏已有结果。
- **只读按需索引**：Traceboard 将每题统计信息与 JSONL 字节偏移写入 `outputs/traceboard/index.sqlite3`，查看单题时按偏移精准读取，避免大文件常驻内存。

---

## 目录结构

```text
tool-use-aug/
├── pyproject.toml                  # Hatchling 构建配置、根依赖与 Ruff 规则
├── uv.lock                         # 根项目依赖锁（Python 3.10）
├── .pre-commit-config.yaml         # Ruff pre-commit 钩子配置
├── AGENTS.md                       # 代码与工程规范
├── configs/                        # 全部 Hydra YAML 配置
│   ├── eval.yaml                   # BFCL 评测与 SGLang 服务配置
│   ├── sft.yaml                    # LoRA SFT 数据准备、训练与合并配置
│   └── traceboard.yaml             # 轨迹看板路径与绑定端口
├── backends/
│   ├── sglang/                     # SGLang 0.5.23 独立 uv 项目（Python 3.12）
│   └── .cuda-compat/               # 本地 CUDA 13.2 兼容库（可选，不入库）
├── src/tool_use_aug/               # 可复用源码（包内统一绝对导入）
│   ├── backend.py                  # SGLang 推理服务启动器
│   ├── config.py                   # Hydra 配置加载器
│   ├── logging.py                  # Rich 终端日志配置
│   ├── eval/
│   │   ├── run_eval.py             # BFCL 评测全流程编排
│   │   ├── bfcl_cli.py             # BFCL CLI 包装（外部数据目录 & JSON 正则修复）
│   │   ├── check_results.py        # 样本 ID 完整性校验与推理异常归因
│   │   └── merge_lora_for_eval.py  # 合并 LoRA adapter 导出独立 BF16 checkpoint
│   ├── train/
│   │   ├── sft_common.py           # SFT 配置加载与 Qwen non-thinking 提示模板
│   │   ├── prepare_sft.py          # Glaive 首轮工具调用数据清洗、去重与分词
│   │   └── train_lora.py           # BF16 LoRA SFT 训练（按验证集 loss 选最优）
│   └── traceboard/
│       ├── settings.py             # 加载 configs/traceboard.yaml
│       ├── index.py                # SQLite 只读索引构建与文件签名检测
│       ├── trajectory.py           # 单轮/多轮轨迹归一化
│       ├── bfcl.py                 # 离线调用 BFCL 复核通过题目与失败诊断
│       └── server.py               # FastAPI 看板接口与静态前端服务
├── web/                            # Traceboard 前端（React 19 + Vite 7）
├── model_checkpoints/              # 本地模型权重（不入库）
├── runs/                           # 评测与训练产物（不入库）
└── outputs/                        # 看板缓存等运行产物（不入库）
```

---

## 环境配置

### 前置要求
- **系统与硬件**：Linux `x86_64` + NVIDIA GPU
- **包管理**：[`uv`](https://docs.astral.sh/uv/)（已默认配置清华 PyPI 镜像源，PyTorch 从官方 CUDA index 安装）
- **前端构建（可选）**：Node.js 20.19+ 或 22.12+（仅重新构建 `web/` 前端时需要）

### 1. 同步根环境（Python 3.10）

```bash
# 基础环境（BFCL 评测 + Traceboard 看板）
uv sync --locked

# 若需要运行 LoRA SFT 训练或权重合并，追加 sft 依赖组
uv sync --locked --group sft
```

### 2. 同步 SGLang 推理后端（Python 3.12）

```bash
uv sync --project backends/sglang --python 3.12 --locked
```

> **旧宿主机 NVIDIA 驱动兼容说明**：若宿主机驱动不支持 CUDA 13（如 R535），需将 NVIDIA CUDA 13.2 用户态兼容库（包含 `libcuda.so.1`）放置到 `backends/.cuda-compat/13.2`，并在 `configs/eval.yaml` 中配置 `server.cuda_compat_dir: backends/.cuda-compat/13.2`（若驱动本身支持 CUDA 13，可设为 `null`）。

### 3. 构建看板前端（可选）

```bash
cd web && npm ci && npm run build
```

---

## BFCL 评测

默认配置文件为 `configs/eval.yaml`：

```yaml
model:
  path: model_checkpoints/Qwen3-1.7B
  bfcl_name: Qwen/Qwen3-1.7B-FC

server:
  devices: [0, 1, 2, 3, 4, 5, 6, 7]
  port: 8107
  tensor_parallel_size: 8
  memory_fraction: 0.9
  cuda_compat_dir: backends/.cuda-compat/13.2

dataset:
  categories: [single_turn, multi_turn, memory]

generation:
  temperature: 0.001
  threads: 512

execution:
  stage: all
  run_dir: runs/qwen3-1.7b-bfcl-v4
  allow_overwrite: true
```

### 运行评测

```bash
# 按默认配置执行完整流程（启动 SGLang → 生成 → 校验 → 官方评分）
uv run python -m tool_use_aug.eval.run_eval configs/eval.yaml

# Qwen3.8-27B 的 BFCL v4 多轮评测，四类各 200 题，使用 8 卡
uv run python -m tool_use_aug.eval.run_eval configs/eval_qwen38_multiturn.yaml

# 使用 Hydra 命令行覆写常用参数（如更换模型、单卡运行、新输出目录）
uv run python -m tool_use_aug.eval.run_eval configs/eval.yaml \
  model.path=model_checkpoints/Qwen3-1.7B-LoRA-SFT \
  server.devices=[0] \
  server.tensor_parallel_size=1 \
  execution.run_dir=runs/qwen3-1.7b-lora-bfcl

# 仅对已有生成结果重新评分（不启动推理服务）
# 按当前配置与覆写参数评分，题目清单自动沿用 run_dir/test_case_ids_to_generate.json；
# 若原 run 使用了非默认 model.bfcl_name 或 dataset.directory，需一并传入相同配置
uv run python -m tool_use_aug.eval.run_eval configs/eval.yaml \
  execution.stage=evaluate \
  execution.run_dir=runs/qwen3-1.7b-bfcl-v4
```

除 `configs/eval.yaml` 中的常用项外，`RunConfig` 还支持以下可覆写字段（均有默认值）：
- `server.dtype` (`bfloat16`)、`server.seed` (`42`)、`server.startup_timeout_seconds` (`300`)、`server.extra_args` (`[]`)
- `dataset.directory`（外部 BFCL v4 数据目录）、`dataset.cases_file`（与 `categories` 二选一，指定部分题目 JSON 清单）
- `generation.include_input_log` (`true`)、`generation.exclude_state_log` (`false`)
- `execution.stage`（`all` / `generate` / `evaluate`）、`execution.runs_root` (`runs/configured`，当 `run_dir=null` 时自动创建时间戳目录）

### 评测产物目录

一次成功的运行会在 `execution.run_dir` 下原子写入：
- `result/`：按 BFCL 类别存放的逐题原始轨迹 JSONL
- `score/`：官方评测结果、各分类汇总 CSV、`inference_errors.json`（推理异常归因）与 `config.resolved.json`
- `server.log`：SGLang 服务端完整日志
- `config.resolved.json`、`test_case_ids_to_generate.json`：解析后的配置与题目清单快照

### 独立工具命令

```bash
# 单独启动 SGLang 服务（用于本地联调）
CUDA_COMPAT_DIR="$PWD/backends/.cuda-compat/13.2" \
  uv run python -m tool_use_aug.backend model_checkpoints/Qwen3-1.7B

# 对已有 run_dir 单独执行结果 ID 校验
uv run python -m tool_use_aug.eval.check_results --run-dir runs/qwen3-1.7b-bfcl-v4
```

---

## LoRA SFT 训练与权重导出

训练链路统一使用 `configs/sft.yaml`（包含数据路径、样本规模、LoRA 超参、学习率与导出路径），执行时均启用 `--group sft`，并支持任意 Hydra 覆写（如 `learning_rate=5e-5`、`output_dir=runs/lora_exp2`）。

### 1. 准备训练与验证数据

从 Glaive Function Calling v2 提取无歧义的首轮调用/不调用决策样本，使用 JSON Schema 校验参数合法性，自动剔除重复问题及与 BFCL v4 存在精确或 13-gram 重叠的样本，并按 Qwen non-thinking 模板完成分词：

```bash
uv run --group sft python -m tool_use_aug.train.prepare_sft
```

产物输出到 `prepared_dir`（默认 `data/glaive_sft/`）：`train.jsonl`、`validation.jsonl` 和 `preparation.json`。

### 2. 启动 LoRA SFT 训练

采用 BF16 + 梯度检查点 + 仅对 assistant token 计算 loss，按验证集 `eval_loss` 自动保存最优 adapter：

```bash
# 新建训练
uv run --group sft python -m tool_use_aug.train.train_lora

# 从 checkpoint 断点续训
uv run --group sft python -m tool_use_aug.train.train_lora --resume runs/lora_sft/checkpoint-80
```

产物输出到 `output_dir`（默认 `runs/lora_sft/`）：`adapter/`、`training_summary.json` 与 `experiment.json`。

### 3. 合并权重并用于评测

将训练好的 LoRA adapter 安全合并为独立的 BF16 checkpoint（默认导出至 `merged_output_dir`，即 `model_checkpoints/Qwen3-1.7B-LoRA-SFT`）：

```bash
uv run --group sft python -m tool_use_aug.eval.merge_lora_for_eval
```

合并完成后，直接通过 `model.path=model_checkpoints/Qwen3-1.7B-LoRA-SFT` 调用 `tool_use_aug.eval.run_eval` 即可进行完整 BFCL 评测。

---

## 轨迹看板（Traceboard）

Traceboard 用于离线浏览 `runs/` 下的评测总览、分类得分、错误分布以及单题完整单轮/多轮调用轨迹。默认配置在 `configs/traceboard.yaml`：

```yaml
runs: runs
cache: outputs/traceboard
web: web/dist
host: 127.0.0.1
port: 8765
```

### 启动看板

```bash
uv run python -m tool_use_aug.traceboard.server
# 默认监听 http://127.0.0.1:8765，支持 --port / --runs / --cache 覆写
```

### 可选：生成通过题目的 BFCL 离线复核证据

BFCL 默认只为失败题落盘详细诊断；如需在看板中查看**通过题目**的离线复核证据，可提前为指定 run 生成证据缓存：

```bash
uv run python -m tool_use_aug.traceboard.bfcl --run qwen3-1.7b-bfcl-v4
```

---

## 代码质量检查

项目使用 `ruff`（lint 与格式化）、`pre-commit` 与 `ty`（静态类型检查，不放进 pre-commit）：

```bash
uv run ruff check src
uv run ruff format --check src
uv run --group sft ty check src
uv run pre-commit install
```
