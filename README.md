# tool-use-aug

基于 **BFCL v4** (`bfcl-eval==2026.3.23`) 的本地开源模型工具调用（Function Calling）评测与轨迹分析工作台。

## 实验报告与提交材料

- [中文 PDF 初稿（15 页）](reports/preliminary_report_zh.pdf) 与 [可编辑 HTML](reports/preliminary_report_zh.html)：训练数据与清洗、LoRA 设置、SFT 前后分类结果及过度调用初步分析。
- [完整复现说明](docs/reproduce_sft.html)：环境、资源版本、处理 / 训练 / 评测命令、日志恢复与 adapter 获取方式。
- [压缩运行档案](artifacts/run_archives/) 与 [文件校验清单](artifacts/run_archives/manifest.json)：保留训练和评测原始记录；大型逐题 JSONL 以 `.jsonl.gz` 保存。

当前报告的第 5 节只保留“调用决策与过度调用”的拟研究问题，专门实验设计、结果和案例待开展；成员分工与个人总结待填写。历史候选工具逆序检查仍保留在仓库，但不替代这一待开展的探索。

**本次不上传权重**：基础模型、LoRA adapter、合并模型和优化器状态均排除。适配器可联系维护者获取，或按固定配置重训；原文件 SHA-256 在 `artifacts/lora_adapter_manifest.json`。从 Git 克隆后，先按复现说明解压运行档案，再读取 `runs/` 下的记录。

---

## 目录

- [项目架构](#项目架构)
- [目录结构](#目录结构)
- [环境配置](#环境配置)
- [用 JSON 运行完整流程](#用-json-运行完整流程)
- [使用轨迹看板查看数据](#使用轨迹看板查看数据)
- [单独启动推理服务（调试用）](#单独启动推理服务调试用)
- [常见问题与排查](#常见问题与排查)

---

## 项目架构

整个项目分成**评测编排层**、**推理后端层**和**轨迹看板层**三部分，中间通过本地 HTTP 接口和磁盘上的评测产物目录（`runs/`）解耦：

```text
                    configs/*.json（运行配置）
                                │
                                ▼
             ┌──────────────────────────────────────┐
             │  eval/run_eval.py（评测编排入口）       │
             │  - 校验配置 / 持文件锁 / 原子发布产物    │
             └───────────┬──────────────┬───────────┘
                         │              │
        1. 启动并等待就绪  │              │ 2. 调用生成与官方评分
                         ▼              ▼
  ┌────────────────────────────┐  ┌─────────────────────────────┐
  │ 推理后端（独立 uv 环境）      │  │ BFCL 客户端（根项目 Py3.10）  │
  │ scripts/serve_backend.sh   │◄─┤ eval/bfcl_cli.py            │
  │ - sglang (0.5.23, Py3.12)  │  │   └─ OpenAI HTTP 接口        │
  │ - vllm (0.34.0, Py3.12)    │  │      (127.0.0.1:8107)       │
  │ - bfcl-sglang (0.4.9, 3.10)│  │ eval/check_results.py       │
  │ - vllm-original (0.8.5)    │  │   └─ ID 校验 & 推理异常归因    │
  └────────────────────────────┘  └──────────────┬──────────────┘
                                                 │ 3. 原子写入
                                                 ▼
                              runs/<run_name>/（只读评测产物）
                              ├── result/   （逐题原始轨迹 JSONL）
                              ├── score/    （官方打分 / CSV / 错误报告）
                              ├── server.log
                              ├── config.resolved.json
                              └── test_case_ids_to_generate.json
                                                 │
                                                 │ 4. 扫描建索引 & 按字节偏移直读
                                                 ▼
             ┌──────────────────────────────────────────────────┐
             │  traceboard（本地只读轨迹看板）                     │
             │  - index.py      SQLite 索引 + 文件变更签名检测     │
             │  - trajectory.py 单轮/多轮轨迹归一化               │
             │  - bfcl.py       可选：调用 BFCL 离线复核通过题目    │
             │  - server.py     FastAPI API + 静态前端 (:8765)    │
             │  - web/          React + Vite 前端界面             │
             └──────────────────────────────────────────────────┘
```

### 几个关键设计

- **双环境隔离**：根项目固定 `bfcl-eval==2026.3.23` + `transformers==4.51.3`（Python 3.10），只负责出题、发请求和打分；推理后端在 `configs/backends/` 下各自维护 `pyproject.toml` 和 `uv.lock`，按需切换，互不影响。
- **原子发布与独占锁**：`run_eval.py` 运行时会在目标 `run_dir` 下加 `.pipeline.lock` 锁，并把所有输出先写到临时目录 `.attempt-xxxx/`；只有“生成 → 校验 → 评分”全部成功才会原子替换发布，中途出错不会破坏已有结果（失败时的 `.attempt-*` 会保留，方便排障）。
- **只读索引 + 按需读取**：`traceboard` 不会把大体积 JSONL 全塞进内存，而是把每道题的统计字段和文件字节偏移写入 `analyze/traceboard/.cache/index.sqlite3`，点开单题时再按偏移精准读取对应行。如果底层产物发生变化，会通过文件签名检测并提示刷新。

---

## 目录结构

```text
tool-use-aug/
├── train/                        # 数据下载、样本准备、LoRA 训练与续训
│   ├── prepare_sft.py
│   ├── prepare_public_continual.py
│   └── train_lora.py
├── eval/                         # 推理、工具执行与 BFCL 评分
│   ├── run_eval.py               # JSON 驱动的端到端评测
│   ├── eval_sft.py               # 基础模型或 LoRA 的单轮评测
│   └── run_extended_eval.py      # 扩展评测与文件系统实验
├── analyze/                      # 逐题对比、诊断、报告生成与归档
│   ├── compare_sft.py
│   ├── build_preliminary_report.py
│   └── traceboard/               # FastAPI 轨迹看板与 web/ 下的 React 前端
├── scripts/                      # Shell 启动脚本
│   └── serve_backend.sh
├── test/                         # 训练数据、BFCL 兼容性与文件系统回归测试
├── configs/                      # 训练、评测、实验协议与依赖配置
│   ├── qwen3-1.7b_full_eval.json
│   ├── python/                   # 根评测环境的 Python 版本、依赖与 uv 锁文件
│   ├── backends/                 # 三个独立推理后端的 uv 项目
│   └── traceboard/               # 看板前端的 npm 清单与锁文件
├── artifacts/                    # 实验记录、校验清单和压缩档案
├── reports/                      # 实验报告
├── docs/                         # 复现说明
├── model_checkpoints/            # 本地模型权重（不入库）
└── runs/                         # 本地评测产物（不入库）
```

以下命令从仓库根目录运行。根目录的 uv 文件和前端目录的 npm 清单通过相对符号链接读取 `configs/` 下的配置。历史日志、代码快照和 PDF 中的 `scripts/` 路径对应实验当时的版本，当前复现命令见本文和 `docs/`。

准备好 Qwen3-1.7B 分词器和 `data/public_continual_v1/` 续训数据后，可用 `.venv-sft/bin/python -m unittest discover -s test` 运行全部测试。

---

## 环境配置

### 前置要求

- **操作系统与硬件**：Linux `x86_64` + NVIDIA GPU
- **Python 包管理**：[`uv`](https://docs.astral.sh/uv/)（项目已默认配置清华 PyPI 镜像源）
- **Node.js / npm**：构建看板前端（`analyze/traceboard/web`）时需要 Node.js 20.19+（20.x）或 22.12+

### 1. 同步根评测环境（必做）

根环境用于运行 `run_eval.py`、BFCL 官方评分和 `traceboard` 后端服务（固定 Python 3.10）：

```bash
uv sync --locked
```

> 根环境通过 `bfcl-eval[oss-eval-vllm]==2026.3.23` 同步依赖，同时包含 `fastapi`、`uvicorn`、`httpx2[socks]`、`requests[socks]` 等，无需为看板单独建虚拟环境。

### 2. 按需同步推理后端环境

项目支持四种推理后端，可根据需要安装其中一种或多种：

| `server.backend` | 推理引擎与版本 | 环境位置与 Python 版本 | 特点与适用场景 |
| --- | --- | --- | --- |
| `sglang`（推荐） | SGLang `0.5.23` | `configs/backends/sglang`（Python 3.12） | 本机实测吞吐最高，默认推荐 |
| `vllm` | vLLM `0.34.0` | `configs/backends/vllm`（Python 3.12） | 新版 vLLM |
| `bfcl-sglang` | SGLang `0.4.9.post3` | `configs/backends/bfcl-sglang`（Python 3.10） | 对齐 BFCL 2026.3.23 官方依赖解析结果 |
| `vllm-original` | vLLM `0.8.5` | 根环境（Python 3.10） | BFCL 内置原版（`VLLM_USE_V1=0`），无需额外同步 |

按需同步对应后端：

```bash
# 推荐：新版 SGLang（Python 3.12）
uv sync --project configs/backends/sglang --python 3.12 --locked

# 可选：新版 vLLM（Python 3.12）
uv sync --project configs/backends/vllm --python 3.12 --locked

# 可选：BFCL 官方依赖版 SGLang（需要带开发头文件的 uv 托管 Python 3.10.20）
uv python install 3.10.20
uv sync --directory configs/backends/bfcl-sglang --managed-python --locked
```

> 说明：`scripts/serve_backend.sh` 在首次启动 `sglang` / `vllm` 时若检测到缺少 `nvcc`，也会自动执行一次 `uv sync`，提前手动同步可以避免启动阶段超时。

### 3. CUDA 前向兼容库（仅旧显卡驱动需要）

如果宿主机 NVIDIA 驱动较旧（例如 R535），直接运行依赖 CUDA 13 的新版 `sglang` / `vllm` 会报驱动版本不足。此时需要把 NVIDIA CUDA 13.2 的用户态兼容库放到 `backends/.cuda-compat/13.2`（需包含 `libcuda.so.1`），并在 JSON 配置中设置 `"cuda_compat_dir": "backends/.cuda-compat/13.2"`。

- **如果机器驱动原生支持 CUDA 13**：直接把配置里的 `server.cuda_compat_dir` 设为 `null` 即可。
- **如果旧驱动需要兼容库**：从 NVIDIA 软件源获取适用于本机发行版的 `cuda-compat-13-2`，解压后将兼容库放到上述目录。

### 4. 准备本地模型权重

将 Hugging Face 格式的模型权重放在 `model_checkpoints/` 下（目录内必须有 `config.json`），例如：

```text
model_checkpoints/
└── Qwen3-1.7B/
    ├── config.json
    ├── tokenizer.json
    └── model-*.safetensors
```

注意：配置文件中的 `model.bfcl_name` 必须是 BFCL 已注册的本地开源模型名称（例如 `Qwen/Qwen3-1.7B-FC`），而 `model.path` 指向本地权重目录。

### 已下载的作业资源（当前服务器）

- 模型：`/data/public_models/Qwen3-1.7B`，仓库内 `model_checkpoints/Qwen3-1.7B` 已软链接到该目录。
- BFCL v4：`/data/public_data/BFCL/bfcl-eval-2026.3.23/source/bfcl_eval/data`。从固定版本官方 wheel 提取，包含题目、参考答案、工具定义和记忆前置数据；可直接作为 `dataset.directory`。
- SFT 原始数据：`/data/public_data/glaive-function-calling-v2/glaive-function-calling-v2.json`，来源为 `glaiveai/glaive-function-calling-v2`。尚未清洗、划分训练/验证集或执行与 BFCL 的重复检查，不能直接视为已准备好的训练集。
- 版本与 SHA-256 清单：`artifacts/resources.json`；结构检查与样本统计：`artifacts/resource_validation.json`。

下载脚本固定模型和训练数据的 Hugging Face commit，以及 BFCL 包版本；已有文件会复用，大文件会对照官方 SHA-256 校验。脚本使用上述公共目录，写入时需要相应权限。

```bash
# 原站 + 本地代理
python train/download_resources.py --proxy http://127.0.0.1:17890 --parallel-training
# 或镜像直连
python train/download_resources.py --hf-endpoint https://hf-mirror.com --direct --parallel-training
# 检查权重结构、BFCL 数据和训练数据是否可读取
python train/verify_resources.py
```

### 5. 构建看板前端（首次使用看板前）

看板后端直接托管 `analyze/traceboard/web/dist/` 中的静态文件。如果是刚拉取的干净仓库，先编译前端：

```bash
npm --prefix analyze/traceboard/web ci
npm --prefix analyze/traceboard/web run build
```

---

## 用 JSON 运行完整流程

### 快速开始

仓库提供了八卡全量评测配置 [configs/qwen3-1.7b_full_eval.json](configs/qwen3-1.7b_full_eval.json)。单卡首次试跑时，先复制一份配置，将 `server.devices` 改为 `[0]`、`server.tensor_parallel_size` 改为 `1`、`generation.threads` 改为 `16`。驱动原生支持 CUDA 13 时，将 `server.cuda_compat_dir` 改为 `null`。按下文「跑小样本 / 自定义题目子集」设置 `dataset.cases_file`，并将 `execution.run_dir` 指向新的试跑目录。

在仓库根目录执行以下命令，试跑时将参数替换为复制后的配置路径：

```bash
uv run --locked python eval/run_eval.py configs/qwen3-1.7b_full_eval.json
```

脚本会自动完成以下步骤：
1. 校验 JSON 配置、模型目录、GPU 数量、端口空闲状态以及题库 ID 合法性。
2. 启动指定推理后端，并将日志写入临时目录的 `server.log`，轮询 `/v1/models` 等待模型加载完成。
3. 运行 `bfcl generate` 生成模型响应。
4. 停止推理服务并回收整个进程组（含多卡 worker，Ctrl-C 或 `SIGTERM` 也会安全清理）。
5. 运行 `check_results.py` 校验每类题目的返回数量和 ID 是否与清单完全一致，并提取推理异常。
6. 运行 `bfcl evaluate` 完成官方评分、生成各维度 CSV 和 `inference_errors.json`。
7. 将全部产物原子发布到 `execution.run_dir`。

### 配置文件说明

下面是一份带注释的完整配置参考（实际 JSON 文件中请去掉注释）：

```jsonc
{
  "model": {
    "path": "model_checkpoints/Qwen3-1.7B",  // 本地模型目录（相对路径按仓库根目录解析）
    "bfcl_name": "Qwen/Qwen3-1.7B-FC"        // BFCL 注册的模型名（决定提示模板与工具解析器）
  },
  "server": {
    "backend": "sglang",                     // "sglang" | "vllm" | "bfcl-sglang" | "vllm-original"
    "devices": [0, 1, 2, 3, 4, 5, 6, 7],     // 可见 GPU 编号列表，长度需 >= tensor_parallel_size
    "port": 8107,                            // 本地服务端口（启动前必须空闲）
    "startup_timeout_seconds": 300,          // 等待模型就绪的超时秒数
    "cuda_compat_dir": "backends/.cuda-compat/13.2", // 可选，原生高版本驱动设为 null
    "dtype": "bfloat16",                     // 模型精度
    "tensor_parallel_size": 8,               // 张量并行度（TP）
    "memory_fraction": 0.9,                  // 显存占用比例（默认 0.35）
    "seed": 42,                              // 随机种子
    "extra_args": []                         // 透传给推理后端的额外 CLI 参数列表
  },
  "dataset": {
    "directory": null,                       // null 使用 BFCL 内置题库；也可填外部 BFCL v4 目录
    "categories": ["single_turn", "multi_turn", "memory"]
    // 注意：categories 与 cases_file 必须且只能二选一
    // "cases_file": "configs/my_subset_ids.json"
  },
  "generation": {
    "temperature": 0.001,                    // 采样温度（默认 0.001）
    "threads": 512,                          // BFCL 客户端并发线程数（默认 16）
    "include_input_log": true,               // 是否记录实际发给模型的 Prompt（建议开启，看板更全）
    "exclude_state_log": false               // 是否省略多轮环境状态日志（默认 false）
  },
  "execution": {
    "stage": "all",                          // "all"（生成+评分）| "generate"（仅生成）| "evaluate"（仅评分）
    "run_dir": "runs/qwen3-1.7b-bfcl-v4",    // 输出目录；设为 null 则自动在 runs/configured/ 下按时间创建
    "allow_overwrite": true                  // 目标目录已有产物时是否允许覆盖（默认 false）
  }
}
```

### 常见运行场景

#### 1. 跑小样本 / 自定义题目子集

把 `dataset.categories` 换成 `dataset.cases_file`，指向一个按具体 BFCL 题型组织的 ID 清单 JSON（注意这里必须写具体子题型，不能写 `single_turn` 这种聚合名）：

```json
{
  "simple_python": ["simple_python_0", "simple_python_1"],
  "multiple": ["multiple_0", "multiple_1"],
  "irrelevance": ["irrelevance_0"]
}
```

`run_eval.py` 会自动给 BFCL 加上 `--run-ids` 和 `--partial-eval`。

#### 2. 只生成，或对已有结果重新评分

- **只跑推理生成**：设置 `"stage": "generate"`，完成后会在 `run_dir` 下保存 `result/`、`config.resolved.json` 和 `test_case_ids_to_generate.json`。
- **只跑评分**：设置 `"stage": "evaluate"` 并指定已有的 `execution.run_dir`（如需替换旧分数，设置 `"allow_overwrite": true`）。此时会自动继承该目录里 `config.resolved.json` 的模型和数据集配置，也无需启动 GPU 推理服务；评分时还会优先使用当时保存的 `test_case_ids_to_generate.json` 快照，保证结果与题目清单严格一致。

#### 3. 使用外部 / 自定义 BFCL v4 数据集

将 `dataset.directory` 指向外部数据集目录（需包含对应的题目文件以及 `possible_answer/`、`multi_turn_func_doc/` 等子目录）。`eval/bfcl_cli.py` 会在 BFCL 加载数据前动态重定向路径，并且兼容“只包含部分题型”或“单题评测时 `stdev` 计算”等边界情况。

### 评测产物说明

一次完整的 `"stage": "all"` 运行后，`runs/<run_name>/` 下的文件结构如下：

```text
runs/qwen3-1.7b-bfcl-v4/
├── config.resolved.json              # 实际生效的完整配置快照
├── test_case_ids_to_generate.json    # 本次运行的题目 ID 清单
├── server.log                        # 推理后端完整启动与运行日志
├── result/<Model>/...                # BFCL 原始生成轨迹（JSONL）
└── score/
    ├── data_overall.csv              # BFCL 官方总分与各维度汇总表
    ├── data_non_live.csv             # Non-Live 分项表
    ├── data_live.csv                 # Live 分项表
    ├── data_multi_turn.csv           # Multi-Turn 分项表
    ├── data_agentic.csv              # Agentic（Memory / Web Search）分项表
    ├── data_format_sensitivity.csv   # Format Sensitivity 分项表
    ├── inference_errors.json         # 推理异常自动归因报告（超长、工具调用格式缺字段、OOM、超时等）
    ├── config.resolved.json          # 评分阶段配置快照
    └── <Model>/...                   # BFCL 逐题失败明细（JSONL）
```

> **提示**：`score/inference_errors.json` 不仅按异常类型（`context_length_exceeded`、`malformed_tool_call`、`out_of_memory`、`timeout` 等）汇总推理报错，还会对照官方评分结果检查是否存在 `inference_errors_credited_by_bfcl > 0`（即明明推理报错却被 BFCL 误判为通过的题目，例如 `irrelevance` 类题）。

---

## 使用轨迹看板查看数据

`traceboard` 是一个面向分析人员的本地只读 Web 看板，适合快速看总分、按错误类型聚类定位 Bad Case、逐轮检查模型思考与工具调用过程。

### 1. 启动看板服务

在仓库根目录执行：

```bash
uv run --locked python -m analyze.traceboard.server
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--port` | `8765` | 本地监听端口（固定绑定 `127.0.0.1`） |
| `--runs` | `./runs` | 要扫描的评测产物根目录 |
| `--cache` | `./analyze/traceboard/.cache` | SQLite 索引与离线复核缓存目录 |

启动后在浏览器访问：`http://127.0.0.1:8765`。

如果评测跑在远程 GPU 服务器上，在本机建立 SSH 端口转发后打开浏览器即可：

```bash
ssh -L 8765:127.0.0.1:8765 <user>@<server_host>
```

### 2. 看板功能导览

#### ① 顶部栏：切换批次与热刷新

- **评测批次下拉框**：自动发现 `runs/` 下所有包含 `test_case_ids_to_generate.json` 的运行目录。如果有正在进行或失败保留的 `.attempt-*` 中间产物，也会标为「`中间产物 · ...`」供排查。
- **刷新数据按钮**：新跑完一轮评测或修改产物后，不需要重启看板，点「刷新数据」即可原子重建索引。

#### ② 评测概览与 BFCL 榜单分项

- **四张核心指标卡**：一眼看清「BFCL 本地总分（Overall Acc）」「题目通过率」「已生成题目数（含 Memory 前置条目提示）」和「推理异常数」。
- **产物校验提示**：如果某批次存在缺失行、重复题目 ID、生成与评分配置不一致等问题，会在指标卡下方以折叠提示列出。
- **BFCL 榜单分项**：按 Berkeley 官方榜单顺序分组展示 `Web Search`、`Memory`、`Multi Turn`、`Non-live (AST)`、`Live (AST)`、`Hallucination Measurement`，以及 `Format Sensitivity` 和 `Latency (s)`。点开任意分组可查看细分题型得分，点开「本地总分的计算」可核对五项官方加权明细（Non-Live 10%、Live 10%、Irrelevance 10%、Multi Turn 30%、Agentic 40%）。

#### ③ 快速定位 Bad Case：题型通过率 & 错误分布

- **题型通过率**（左侧）：按通过率**从低到高**排列，最薄弱的题型排在最上面。点击题型名筛选该类全部题目；点击右侧的失败数字直接跳到该题型的失败列表。
- **Bad case 分布**（右侧）：同时聚合 **官方判分失败类型**（如 `value_error:string`、`multi_turn:instance_state_mismatch`、`agentic:answer_not_found`）和 **推理异常类型**（如 `context_length_exceeded`、`malformed_tool_call`），并附带中文解释。点击任意一条，下方题目列表立刻筛选出对应样本。

#### ④ 题目浏览与筛选

- 支持按**题目 ID 关键词搜索**、按**题型**筛选、按**状态**筛选（通过 / 判分失败 / 推理异常 / 未评分 / 缺少生成记录 / Memory 前置记录）。
- 支持按 **题号**、**耗时最高**、**步骤最多**、**输出 Token 最多** 排序，方便揪出长耗时或死循环样本。
- 所有筛选条件与页码都会同步到浏览器 URL，刷新不丢状态，也可以直接把链接发给同事看同一批筛选结果。

#### ⑤ 单题轨迹详情页

点击任意题目进入详情页，顶部支持「上一题 / 下一题」连续翻看当前筛选列表：

- **左侧主视图（三个标签页）**：
  - **轨迹**：按对话轮次（Turn）和步骤（Step）展示完整时间线——包括用户输入、模型回复、折叠的 `reasoning_content`（思考链）、解析后的工具调用、工具返回结果，以及折叠的系统消息、环境状态与实际发送的 Prompt（开启 `include_input_log: true` 时可见）。多轮失败题会自动标出「判分定位」轮次。
  - **题目与工具**：查看题库原始问题与该题提供的所有工具 Schema 定义。
  - **原始 JSON**：按需加载该题的原始生成记录与官方评分记录，支持一键复制。
- **右侧「判分依据」侧栏**：
  - 展示官方判定结果（通过 / 失败 / 未评分）、该题型适用的 BFCL 判定规则、失败原因与官方差异明细。
  - 如果能定位到出错轮次，会提供「跳到第 N 轮」快捷按钮。
  - 可展开对比「预期答案 / 允许的调用」与「实际判分输入」，以及推理异常的完整堆栈。
  - 底部附带文件溯源信息（原始轨迹和评分文件的路径与行号 `file · L行号`）。

### 3. 可选：为“通过题目”生成离线复核证据

BFCL 官方 `score/` 文件只记录失败题目的详情，通过的题目不会写入解析细节。如果你想在看板里同时核验**通过的题目**到底是如何被解析和判对的，可以跑一次离线复核脚本：

```bash
# --run 传相对于 runs/ 的批次 ID，例如 qwen3-1.7b-bfcl-v4
uv run --locked python -m analyze.traceboard.bfcl --run qwen3-1.7b-bfcl-v4
```

脚本会用当前固定版本的 BFCL 打分器逐题离线重放所有已通过的样本，并将证据写入 `analyze/traceboard/.cache/evidence-<revision>.sqlite3`（与当前批次文件版本绑定）。

运行完成后刷新浏览器页面，点开任意通过题目，右侧「判分依据」会额外显示：
- **固定版本 BFCL 离线复核通过** 标识；
- 多轮题目的**各轮通过条件**（可点击直达对应轮次）；
- Agentic / Memory 题目的**命中的可接受答案**；
- AST 题目的**解析后的实际函数调用**。

---

## 单独启动推理服务（调试用）

如果不想走 `run_eval.py` 自动启停，只想在终端单独起一个推理服务做调试或手工发请求，可以直接调用 `scripts/serve_backend.sh`：

```bash
# 语法：bash scripts/serve_backend.sh <backend> [model_path [extra_args...]]
CUDA_VISIBLE_DEVICES=0 \
CUDA_COMPAT_DIR="$PWD/backends/.cuda-compat/13.2" \
LOCAL_SERVER_PORT=8107 \
bash scripts/serve_backend.sh sglang model_checkpoints/Qwen3-1.7B
```

- 不传第三个及以后的参数时，脚本会使用保守的默认启动参数（`bfloat16`、单卡、显存占比 `0.35`、关闭 CUDA Graph 与前缀缓存，便于稳定调试和测速）。
- 如果传入第三个及以后的参数，会完全替换默认参数列表（`run_eval.py` 就是这样把 JSON 里的 `dtype`、TP、`memory_fraction`、`extra_args` 完整传给后端的）。

---

## 作业 LoRA SFT 实验

本轮使用独立 `.venv-sft` 环境，核心版本为 PyTorch 2.5.0+cu124、Transformers 4.51.3、PEFT 0.15.2、Accelerate 1.6.0、BFCL 2026.3.23。环境复用本机 `movies` 环境的 PyTorch，在仓库内安装覆盖依赖；实际依赖快照随训练产物保存。`configs/sft_requirements.txt` 列出新增环境的主要依赖。

- 实验配置：`configs/lora_sft.json`。BF16 LoRA，rank 16、alpha 32、dropout 0.05，覆盖 attention 与 MLP 的七类线性层；学习率 1e-4、cosine 调度、3% warmup、1 epoch，micro batch 4 × 梯度累积 8。仅 assistant 目标 token 参与 loss，开启梯度检查点。
- 数据：Glaive 原始数据的第一个用户轮次，合并同轮连续 assistant 消息中的过渡语和调用；不跨用户轮次取标签。检查函数、必需参数及 JSON Schema，统一为 Qwen 的 `<tool_call>` 格式；过滤含糊的“不调用”过渡语。按规范化用户请求去重，排除与 BFCL 用户请求完全相同或共享连续 13 个词的记录。此规则不保证消除语义层面的重复。
- 划分：5,120 条训练、400 条验证，均为 80% 调用、20% 不调用；不调用包含询问缺失信息及拒绝，不能全部视为无适用工具。原始行号、过滤统计与数据 SHA-256 见 `artifacts/sft_data_manifest.json`。数据预处理文件位于 `data/glaive_sft_v2/`。
- 推理：采用固定版本 BFCL Qwen formatter，统一追加空 `<think>` 前缀，明确使用非思考模式。训练前后均用 Transformers + BF16 + SDPA，禁用 cuDNN SDPA，greedy decoding，最多 512 个新 token，不截断测试输入。此生成实现与官方服务端默认设置不完全相同，评分仍调用固定版本官方 BFCL CLI。
- 测试：随机种子 42，各选定类别最多抽 100 条，`live_relevance` 全部 16 条，共 816 条。公开 ID 见 `configs/sft_eval_ids.json`。仅报告分类成绩及该子集的样本平均通过率，**不是 BFCL v4 官方总分**。
- 深入探索：在 `multiple`、`live_multiple` 共 200 条上，只反转候选工具列表顺序。每个模型分别运行原顺序控制组与逆序组，并检查输入长度及批次分组一致。格式敏感性官方类别、多轮、Web Search 和 Memory 不在本轮实验范围内。
- 模型选择：在第 80、160 步用独立验证集计算 loss，选择验证 loss 较低的 checkpoint；不根据 BFCL 测试分数选模型。早期数据审查发现标签问题的 `lora_sft_v1` 已中断并标记，最终实验使用从原模型重新训练的 `lora_sft_v2`。
- 恢复记录：v2 首次运行在第 160 步后的验证过程中收到 SIGTERM，从第 80 步完整 checkpoint 恢复后完成。`training_summary.json` 的运行时间只覆盖最后一次恢复运行，不包含中断运行和重复计算；不将它作为完整训练成本。

复现命令（GPU 编号需按机器空闲情况调整）：

```bash
USE_TF=0 .venv-sft/bin/python train/prepare_sft.py
.venv-sft/bin/python test/test_sft_data.py
CUDA_VISIBLE_DEVICES=1 USE_TF=0 .venv-sft/bin/python eval/eval_sft.py --run-dir runs/baseline_v1
CUDA_VISIBLE_DEVICES=5 USE_TF=0 .venv-sft/bin/python train/train_lora.py
CUDA_VISIBLE_DEVICES=1 USE_TF=0 .venv-sft/bin/python eval/eval_sft.py --run-dir runs/sft_v2 --adapter runs/lora_sft_v2/adapter
USE_TF=0 .venv-sft/bin/python analyze/compare_sft.py --baseline runs/baseline_v1 --finetuned runs/sft_v2
```

推理拒绝覆盖已有结果，复现时请改用新目录。工具顺序控制组在评测命令中加 `--order-study`，逆序组加 `--reverse-tools`；SFT 组保留 `--adapter`。使用 `analyze/analyze_tool_order.py` 汇总这四组结果。批量推理记录的逐题 latency 是共享批次耗时，不能当作单请求延迟比较。

### 实测结果：调用更积极，总体通过率未提高

在固定的 **816 条 BFCL v4 子集**上，原模型与 SFT 模型均通过 **647 条（79.29%）**。共有 47 条从错误变正确，也有 47 条从正确变错误。以下是各类别官方评分；不是 BFCL v4 官方总分。

| 类别 | 样本数 | 原模型 | LoRA SFT | 变化（百分点） |
| --- | ---: | ---: | ---: | ---: |
| simple_python | 100 | 93% | 93% | 0 |
| multiple | 100 | 92% | 96% | +4 |
| parallel | 100 | 84% | 83% | -1 |
| parallel_multiple | 100 | 74% | 83% | +9 |
| irrelevance | 100 | 87% | 70% | -17 |
| live_simple | 100 | 66% | 75% | +9 |
| live_multiple | 100 | 57% | 63% | +6 |
| live_irrelevance | 100 | 81% | 70% | -11 |
| live_relevance | 16 | 81.25% | 87.50% | +6.25 |

将需调用的类别合并（含 `live_relevance`），通过数从 **479/616 增至 507/616**；两类 irrelevance 则从 **168/200 降至 140/200**，新增的 28 条正确调用恰好被 28 条拒绝判断退步抵消。按官方解析器统计，需调用样本未解析出调用的比例从 **24/616（3.90%）降至 5/616（0.81%）**，无适用工具样本的可解析调用比例却从 **32/200（16%）升至 60/200（30%）**。这支持“本轮 SFT 使模型更倾向调用，但没有同步增强适用性判断”的观察，不支持全面增强的结论。

错误类型也符合这个现象：`multiple` 的调用数量错误从 8 减至 1，`parallel` 系列的调用数量错误从 23 减至 12；字符串取值错误仍为 41→43，不能声称参数语义理解普遍改善。验证 loss 从 **0.4729** 降至最终复核的 **0.0605**，也没有转化为子集总体通过率提升。最终保存的是验证集选择的 **checkpoint-160**，adapter 路径为 `runs/lora_sft_v2/adapter`。

训练数据中的“不调用”不能简单等同于无适用工具负例：1,024 条 no_call 中，920 条含问号，130 条含拒绝措辞，两者存在重叠。这只是文本特征统计，不是人工语义标签；它提示后续应区分澄清、无需工具、无适用工具，并增加相似但不适用工具的难负例。当前没有负例比例消融，不能把退步的原因完全归结于这一点。

代表性案例（完整问题、工具与前后输出见 `artifacts/lora_comparison/representative_cases.json`）：

- `multiple_124`：原模型直接给出了正确的抽牌概率，但没有调用工具，BFCL 判错；SFT 后正确调用 `probabilities.calculate_single`。这是调用协议改善，不代表数学能力本身提高。
- `parallel_multiple_103`：原输出最后一个调用缺少闭合标签，SFT 后四个调用完整，官方判分由错变对。
- `irrelevance_10`：题目要求求导，候选工具只有定积分。原模型未调用；SFT 后编造了并不存在的 `calculus.compute_derivative`，由对变错。

### 深入探索：候选工具顺序

仅在同样 200 条多候选工具题上反转工具列表，分别运行原顺序控制组和逆序组。四组的题目 ID、输入长度、批次分组、解码设置均已校验；不同于主实验的 816 条批次，避免批次形状差异混入顺序效应。

| 模型 | 类别（各 100 条） | 原顺序 | 逆序 | 对错状态翻转数 |
| --- | --- | ---: | ---: | ---: |
| 原模型 | multiple | 92% | 93% | 1 |
| 原模型 | live_multiple | 56% | 57% | 19 |
| LoRA SFT | multiple | 96% | 93% | 3 |
| LoRA SFT | live_multiple | 62% | 64% | 16 |

总分变化较小仍可能掩盖逐题不稳定：例如原模型 `live_multiple` 只增加 1 个百分点，却有 19 条对错翻转。SFT 后该类翻转数降低至 16，但 `multiple` 从 1 增至 3；本轮不足以证明普遍的顺序鲁棒性提升。这里只研究一次逆序和一个训练种子，不能外推到任意排列或未见工具。完整配对 bootstrap 区间见 `artifacts/lora_comparison/tool_order.json`。

### 评测复核与产物

两组均无记录到的推理异常、缺失或重复样本，各有 1 条生成达到 512-token 上限。另有两例格式问题需要区分：原模型 `live_irrelevance_501-146-1` 输出非法 JSON，SFT 模型 `live_irrelevance_430-105-0` 多出一个右花括号；官方解析器均未得到调用，因而各被 irrelevance 评分计为正确。保留官方分数，同时单独列出这些案例，不将其当作可靠拒绝。若在诊断中额外扣除这类得分，两组均少 1 条正确，总体持平结论不变。

- 主结果、分类配对 95% bootstrap 区间与错误分布：`artifacts/lora_comparison/comparison.json`、`comparison.csv`。
- 全部逐题前后结果：`artifacts/lora_comparison/paired_cases.jsonl`。
- 官方原始轨迹与评分：`runs/baseline_v1/`、`runs/sft_v2/`。
- 顺序实验：`runs/baseline_order_control_v1/`、`runs/baseline_reversed_v1/`、`runs/sft_order_control_v2/`、`runs/sft_reversed_v2/`。
- 训练统计与真实依赖快照：`runs/lora_sft_v2/training_summary.json`、`environment.txt`；adapter 文件校验值：`artifacts/lora_adapter_manifest.json`。

这里评估的是单轮调用匹配和适用性判断，不等于真实工具执行或最终任务完成率。bootstrap 区间只反映当前样本的抽样不确定性，不覆盖训练种子差异，也未作多重比较校正。训练样本较短、数据为合成数据、只有一轮训练和一个种子；未覆盖多轮错误恢复、Web Search、Memory，也未证明对未见工具的泛化。

## 扩展评测：除 Web Search 外的完整类别

在上述 816 条子集实验之后，增加一组独立的完整类别对照。沿用相同的原始模型与 `runs/lora_sft_v2/adapter`，不重新训练或根据测试结果选择 checkpoint。主评测覆盖所有单轮、相关性判断、四类多轮和三类记忆任务：每个模型 4,906 条计分样本，另执行 111 条记忆初始化样本。格式敏感性单独运行官方 200 题 × 26 种格式，共 5,200 条。Web Search 不运行，因此不报告 BFCL v4 官方总分。

本组使用 BFCL 2026.3.23 的完整输入预处理、交互循环、工具执行和评分。主评测采用官方 Qwen FC handler；格式敏感性按官方限制采用 Qwen Prompt handler。两种 handler 都追加空 `<think>` 前缀关闭思考。基线与 SFT 的模式、题目、解码和预算一致：vLLM 0.8.5、PyTorch 2.6.0+cu124、BF16、temperature 0、seed 42、每步最多 4,096 个新 token、上下文 40,960；多轮按官方最多 20 步限制。此协议与前面的 Transformers 512-token 子集实验不同，结果分别保存，不混算。

LoRA 权重在 CPU 上合并并保存为 `model_checkpoints/Qwen3-1.7B-LoRA-SFT`，来源见其中的 `merge_provenance.json`。向量记忆的 `sentence-transformers/all-MiniLM-L6-v2` 固定 revision 为 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`，缓存位于 `model_checkpoints/hf-cache`。每个模型使用独立的 BFCL 工作目录，避免记忆状态交叉污染。

```bash
# 选用有足够显存的 GPU 和空闲端口。运行目录已有结果时需显式 --resume。
USE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \
  --model base --gpu 4 --port 8124 --run-dir runs/extended_base_v1
USE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \
  --model sft --gpu 0 --port 18210 --run-dir runs/extended_sft_v1

# 格式敏感性使用独立目录和 Prompt 模式。
USE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \
  --model base --gpu 5 --port 57451 --run-dir runs/format_base_v1 --format-only
USE_TF=0 .venv-sft/bin/python eval/run_extended_eval.py \
  --model sft --gpu 6 --port 39595 --run-dir runs/format_sft_v1 --format-only
```

各运行目录保存 `status.json`、完整样本 ID、配置、输入与执行轨迹、官方评分和推理异常报告。依赖版本及数据文件校验值见 `artifacts/extended_*environment.txt`、`artifacts/extended_provenance.json`。

### 完整非 Web 类别结果

两组主评测均已完成：4,906 条计分样本、111 条记忆初始化，样本 ID 无缺失或重复。以下是按官方定义计算的分项成绩，各分项不重新加权合成总分。原生 CSV 会将缺失的 Web Search 按零参与部分汇总，因此其中的 Overall / Agentic Overall 数值不作为本实验成绩；保留原始文件供审计，报告采用下列完整分项：

| 分项 | 原模型 | LoRA SFT |
| --- | ---: | ---: |
| Non-Live 单轮调用 | 81.69% | 82.96% |
| Live 单轮调用 | 66.17% | 69.06% |
| Irrelevance | 82.21% | 67.45% |
| Multi-Turn | 5.00% | 8.00% |
| Memory | 11.83% | 11.61% |

Non-Live 的 simple 子项先对 Python、Java、JavaScript 等权平均，再与 multiple、parallel、parallel_multiple 等权平均；Live 对四类调用按样本数加权；Irrelevance 对两类等权平均；Multi-Turn 与 Memory 分别对四类和三类等权平均。`live_relevance` 另列，格式敏感性也另列。

| 类别 | 样本数 | 原模型 | LoRA SFT |
| --- | ---: | ---: | ---: |
| simple_python | 400 | 92.25% | 93.00% |
| simple_java | 100 | 63.00% | 64.00% |
| simple_javascript | 50 | 66.00% | 60.00% |
| multiple | 200 | 93.00% | 94.00% |
| parallel | 200 | 82.00% | 85.00% |
| parallel_multiple | 200 | 78.00% | 80.50% |
| irrelevance | 240 | 85.00% | 69.17% |
| live_simple | 258 | 68.99% | 72.87% |
| live_multiple | 1053 | 65.62% | 68.47% |
| live_parallel | 16 | 62.50% | 62.50% |
| live_parallel_multiple | 24 | 62.50% | 58.33% |
| live_irrelevance | 884 | 79.41% | 65.72% |
| live_relevance | 16 | 81.25% | 93.75% |
| multi_turn_base | 200 | 7.00% | 8.50% |
| multi_turn_long_context | 200 | 4.50% | 4.00% |
| multi_turn_miss_func | 200 | 2.50% | 12.50% |
| multi_turn_miss_param | 200 | 6.00% | 7.00% |
| memory_kv | 155 | 3.87% | 2.58% |
| memory_vector | 155 | 9.68% | 12.90% |
| memory_rec_sum | 155 | 21.94% | 19.35% |

这轮 SFT 改善了部分调用匹配和多轮任务，但没有带来全面增强。完整单轮中，有适用工具时没有可解析调用的比例从 3.26% 降至 0.83%；无适用工具时的可解析调用率则从 19.40% 增至 33.54%。因此，调用意愿增强同时伴随明显的过度调用。此现象与训练数据侧重正例、负例多为澄清问题的特点一致，但未进行负例配比消融，不能据此确定因果。

多轮中，官方 `empty_turn_model_response` 错误从 134 条降至 27 条，但 `force_terminated` 从 2 条增至 45 条；更多调用并不总能完成任务。记忆平均表现基本持平，三种后端的变化方向不一致。尤其是 SFT 的部分递归摘要初始化会连续生成至 token 上限，明显增加推理成本。保留了这些原始轨迹，没有通过缩短对话、跳过依赖或重试挑选结果来替换失败。

推理异常：基线 18 条（12 条上下文超限、6 条调用缺少字段），SFT 35 条（31 条上下文超限、4 条调用缺少字段）；其中分别有 1、2 条发生在不计分的记忆初始化中。其余异常均被官方评分判为失败，没有异常被误计为正确。另有基线 6 条、SFT 3 条格式错误的单轮输出被 irrelevance 解析器视为未调用并计为正确，作为评分局限单独记录。所有样本均保留在原定分母中。这些成绩反映固定 40,960 上下文、每步最多 4,096 新 token 的设置，不能外推到更大推理预算。

产物：`artifacts/extended_comparison/comparison.json` 保存分项与逐类别结果、配对区间及异常报告，`comparison.csv` 为分类表，`paired_cases.jsonl` 为逐题判定与错误详情；单轮调用诊断见 `artifacts/extended_single_decisions.json`。Memory 的题目共享场景记忆，未把它们当作独立样本计算普通 bootstrap 区间。原始输入、工具执行轨迹、记忆快照及评分在 `runs/extended_base_v1/`、`runs/extended_sft_v1/`。

```bash
USE_TF=0 .venv-sft/bin/python analyze/compare_extended.py \
  --baseline runs/extended_base_v1 --finetuned runs/extended_sft_v1 \
  --output artifacts/extended_comparison
USE_TF=0 .venv-sft/bin/python analyze/compare_extended.py \
  --baseline runs/format_base_v1 --finetuned runs/format_sft_v1 \
  --output artifacts/format_comparison
```

### 完整格式敏感性结果

| 指标 | 原模型 | LoRA SFT |
| --- | ---: | ---: |
| 26 种格式平均通过率 | 47.19%（2454/5200） | 47.60%（2475/5200） |
| 不同格式最高与最低分差 | 71.0 个百分点 | 72.5 个百分点 |
| 格式间标准差（官方样本标准差） | 25.93 个百分点 | 27.54 个百分点 |

按原始题目聚类的配对 bootstrap 95% 区间为差值 **[-1.58, +2.37] 个百分点**，不支持稳定提升的结论。411 条由错变对、390 条由对变错，且某些格式明显退步：例如 verbose XML 输出、XML 工具说明、不带 TOOLCALL 标签的组合从 36.5% 降到 7.0%。这些结果不能解释为普遍的格式鲁棒性增强。完整 26 格式结果与逐题判定见 `artifacts/format_comparison/`；该指标不计入官方总分。

评分兼容修复：BFCL 2026.3.23 的 JSON 提取正则在截断数组上出现指数回溯，导致 SFT 格式评分卡住。`eval/bfcl_cli.py` 在本地适配层删除被懒惰通配符涵盖的重复对象组，保持匹配语言与最左匹配区间；不修改生成文本、JSON 解码或正确性规则。约 211 万次短串穷举/随机匹配对照通过，基线 5,200 条使用原解析器与修复后的对错判定、完整分数表一致。实际 JSON 格式输出另有 2,398 条解码结果一致，2 条在原解析器中超时、修复后正常返回解码失败。验证见 `artifacts/json_regex_validation.json`、`artifacts/format_parser_score_validation.json`、`artifacts/json_parser_actual_outputs_validation.json`，回归检查为 `test/test_bfcl_compat.py`。同时保留 `statistics` 的完整接口，修复早期小样本汇总兼容层缺失 `variance` 的问题。

## 常见问题与排查

### 1. 代理环境变量会不会影响本地推理？

不会。`run_eval.py` 和 `serve_backend.sh` 会自动把 `127.0.0.1,localhost` 合并到 `NO_PROXY` / `no_proxy` 中，确保本地模型调用不走代理；同时保留外部网络代理（支持 SOCKS 代理）供需要联网的外部工具或 Hugging Face 下载使用，并自动清理 `REMOTE_OPENAI_*` 环境变量以防误连远端 API。

### 2. 启动时报错 `local port 8107 is already in use`

`run_eval.py` 要求端口在启动前空闲，避免连到别人或上次残留的推理进程。排查占用进程（`ss -tlnp | grep 8107`）或在 JSON 配置中修改 `server.port`。

### 3. 报错 `... already exist; set execution.allow_overwrite to replace outputs`

这是防误覆盖保护。可以选择：
- 把 `execution.run_dir` 改成新目录；
- 把 `execution.run_dir` 设为 `null`（自动在 `runs/configured/` 下生成带时间戳的新目录）；
- 确认要替换旧结果时，把 `execution.allow_overwrite` 设为 `true`。

### 4. 报错 `BFCL format_sensitivity requires a prompting model`

BFCL 的 `format_sensitivity` 题型只支持 prompting 模式模型，不能用于 `*-FC`（Function Calling）模型。

### 5. 打开看板显示 `请先在 analyze/traceboard/web 执行 npm ci && npm run build`

`analyze/traceboard/web/dist/` 尚未构建（它在 `.gitignore` 中，不会随代码仓库分发）。按 [构建看板前端](#5-构建看板前端首次使用看板前) 执行一次编译即可。

### 6. 看板里提示「已更新，请刷新索引」

说明在浏览期间 `runs/` 下的对应 JSONL 文件发生了变化或被新评测覆盖。直接点击看板右上角的 **「刷新数据」** 按钮即可。

### 7. 怎么排查评测中出现的推理异常？

1. 先看 `runs/<run_name>/score/inference_errors.json`，按 `inference_errors_by_kind` 确认错误大类：
   - `context_length_exceeded`：多见于 `multi_turn_long_context`，输入 token 数超过了模型的上下文长度上限（例如 Qwen3-1.7B 默认 40960）。
   - `malformed_tool_call`：模型输出的工具调用 JSON 缺少 `name` 或 `arguments` 字段，导致 BFCL 的解析器抛出 `KeyError`。
   - `out_of_memory` / `connection_error` / `timeout`：调低 `generation.threads`、调整 `server.memory_fraction` 或增大 `tensor_parallel_size`。
2. 再看 `runs/<run_name>/server.log` 查看推理引擎侧的详细报错。
3. 在看板的「Bad case 分布」中直接点击对应推理异常类型，逐题点开右侧「展开推理异常堆栈」与左侧对话轨迹定位具体轮次。

### 文件系统 harness 探索实验（2026-12-01）

固定 SFT 权重，对 `multi_turn_base` 全部 50 条文件系统任务比较原始流程、状态前缀、停止提示及最近工具反馈。整段通过数分别为 2、3、4、2；最近反馈修正了两个目录案例，首轮通过由 23 增至 29，但尚未证明端到端收益或减少无效调用。因此主报告预留的深入探索部分暂未替换。

- [独立实验报告（中文 PDF）](reports/filesystem_harness_experiment_zh.pdf)
- [协议、运行与指标说明](docs/filesystem_harness_experiment.html)
- [全部对照、配对分析及案例](artifacts/filesystem_harness/comparison.json)
- [原始记录压缩包及校验和](artifacts/filesystem_harness/repro_manifest.json)

主指标保留全部 50 条；基线 1 条推理异常按失败计入，成本统一比较共同有完整轨迹的 49 条任务。所有新材料仅本地保存，未提交或推送 GitHub。

### 公开数据继续 SFT（2026-12-01—02）

在原 LoRA 适配器上，以 APIGen-MT、When2Call、Hammer 无适用工具负例和 Glaive 回放组成的 3,072 个样本继续训练一轮，并完成相同 4,441 条单轮/多轮测试。本次配方没有整体收益：多轮成功率 8.0% → 3.5%，适用工具单轮成功率 76.80% → 51.01%；无适用工具时调用率虽由 33.54% 降至 5.43%，却伴随大量过度追问/拒绝。追加相同反馈 harness 的 50 条对照也没有收益。旧模型保留，不以这版替换。

- [公开数据增训报告（中文 PDF）](reports/public_continual_sft_zh.pdf)
- [数据来源、清洗、训练和复现说明](docs/public_continual_sft.html)
- [完整分类与逐题对照](artifacts/public_continual_comparison/comparison.json)
- [训练配置](configs/public_continual_sft.json)、[来源及样本清单](artifacts/public_continual_data_manifest.json)
- [原始运行记录与代码快照校验](artifacts/public_continual_comparison/repro_manifest.json)

所有改动仅本地保存，权重未上传，也未提交或推送 GitHub。
