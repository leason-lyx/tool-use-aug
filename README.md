# tool-use-aug

基于 **BFCL v4** (`bfcl-eval==2026.3.23`) 的本地开源模型工具调用（Function Calling）评测与轨迹分析工作台。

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
             │  scripts/run_eval.py（评测编排入口）    │
             │  - 校验配置 / 持文件锁 / 原子发布产物    │
             └───────────┬──────────────┬───────────┘
                         │              │
        1. 启动并等待就绪  │              │ 2. 调用生成与官方评分
                         ▼              ▼
  ┌────────────────────────────┐  ┌─────────────────────────────┐
  │ 推理后端（独立 uv 环境）      │  │ BFCL 客户端（根项目 Py3.10）  │
  │ scripts/serve_backend.sh   │◄─┤ scripts/bfcl_cli.py         │
  │ - sglang (0.5.23, Py3.12)  │  │   └─ OpenAI HTTP 接口        │
  │ - vllm (0.34.0, Py3.12)    │  │      (127.0.0.1:8107)       │
  │ - bfcl-sglang (0.4.9, 3.10)│  │ scripts/check_results.py    │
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

- **双环境隔离**：根项目固定 `bfcl-eval==2026.3.23` + `transformers==4.51.3`（Python 3.10），只负责出题、发请求和打分；推理后端在 `backends/` 下各自维护 `pyproject.toml` 和 `uv.lock`，按需切换，互不影响。
- **原子发布与独占锁**：`run_eval.py` 运行时会在目标 `run_dir` 下加 `.pipeline.lock` 锁，并把所有输出先写到临时目录 `.attempt-xxxx/`；只有“生成 → 校验 → 评分”全部成功才会原子替换发布，中途出错不会破坏已有结果（失败时的 `.attempt-*` 会保留，方便排障）。
- **只读索引 + 按需读取**：`traceboard` 不会把大体积 JSONL 全塞进内存，而是把每道题的统计字段和文件字节偏移写入 `traceboard/.cache/index.sqlite3`，点开单题时再按偏移精准读取对应行。如果底层产物发生变化，会通过文件签名检测并提示刷新。

---

## 目录结构

```text
tool-use-aug/
├── pyproject.toml                # 根评测环境依赖（Python 3.10 + BFCL v4 + FastAPI/Uvicorn）
├── uv.lock                       # 根环境锁文件
├── backends/                     # 独立推理后端环境与测速说明
│   ├── sglang/                   # SGLang 0.5.23（Python 3.12，推荐）
│   ├── vllm/                     # vLLM 0.34.0（Python 3.12）
│   ├── bfcl-sglang/              # 按 BFCL 官方依赖解析的 SGLang 0.4.9.post3（Python 3.10）
│   └── .cuda-compat/             # （可选，不入库）旧显卡驱动使用的 CUDA 13.2 前向兼容库
├── configs/
│   └── qwen3-1.7b_full_eval.json # Qwen3-1.7B 全量评测配置示例
├── model_checkpoints/            # 本地模型权重目录（不入库）
├── runs/                         # 评测运行产物目录（不入库）
├── scripts/
│   ├── run_eval.py               # JSON 驱动的端到端评测入口
│   ├── serve_backend.sh          # 推理服务统一启动脚本
│   ├── bfcl_cli.py               # BFCL CLI 包装器（支持自定义数据集目录与边界汇总修复）
│   └── check_results.py          # 结果 ID 完整性校验与推理异常分类报告
└── traceboard/                   # 本地只读轨迹看板
    ├── server.py                 # FastAPI 后端服务入口
    ├── index.py                  # 产物发现、SQLite 索引构建与字节偏移读取
    ├── trajectory.py             # 单轮/多轮轨迹转时间线事件
    ├── bfcl.py                   # 离线复核通过题目并生成证据库
    ├── .cache/                   # SQLite 索引与离线复核缓存（自动生成，不入库）
    └── web/                      # React + Vite 前端源码与编译产物（web/dist）
```

---

## 环境配置

### 前置要求

- **操作系统与硬件**：Linux `x86_64` + NVIDIA GPU
- **Python 包管理**：[`uv`](https://docs.astral.sh/uv/)（项目已默认配置清华 PyPI 镜像源）
- **Node.js / npm**：构建看板前端（`traceboard/web`）时需要 Node.js 20.19+（20.x）或 22.12+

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
| `sglang`（推荐） | SGLang `0.5.23` | `backends/sglang`（Python 3.12） | 本机实测吞吐最高，默认推荐 |
| `vllm` | vLLM `0.34.0` | `backends/vllm`（Python 3.12） | 新版 vLLM |
| `bfcl-sglang` | SGLang `0.4.9.post3` | `backends/bfcl-sglang`（Python 3.10） | 对齐 BFCL 2026.3.23 官方依赖解析结果 |
| `vllm-original` | vLLM `0.8.5` | 根环境（Python 3.10） | BFCL 内置原版（`VLLM_USE_V1=0`），无需额外同步 |

按需同步对应后端：

```bash
# 推荐：新版 SGLang（Python 3.12）
uv sync --project backends/sglang --python 3.12 --locked

# 可选：新版 vLLM（Python 3.12）
uv sync --project backends/vllm --python 3.12 --locked

# 可选：BFCL 官方依赖版 SGLang（需要带开发头文件的 uv 托管 Python 3.10.20）
uv python install 3.10.20
uv sync --directory backends/bfcl-sglang --managed-python --locked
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

### 5. 构建看板前端（首次使用看板前）

看板后端直接托管 `traceboard/web/dist/` 中的静态文件。如果是刚拉取的干净仓库，先编译前端：

```bash
cd traceboard/web
npm ci
npm run build
cd ../..
```

---

## 用 JSON 运行完整流程

### 快速开始

仓库提供了八卡全量评测配置 [configs/qwen3-1.7b_full_eval.json](configs/qwen3-1.7b_full_eval.json)。单卡首次试跑时，先复制一份配置，将 `server.devices` 改为 `[0]`、`server.tensor_parallel_size` 改为 `1`、`generation.threads` 改为 `16`。驱动原生支持 CUDA 13 时，将 `server.cuda_compat_dir` 改为 `null`。按下文「跑小样本 / 自定义题目子集」设置 `dataset.cases_file`，并将 `execution.run_dir` 指向新的试跑目录。

在仓库根目录执行以下命令，试跑时将参数替换为复制后的配置路径：

```bash
uv run --locked python scripts/run_eval.py configs/qwen3-1.7b_full_eval.json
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

将 `dataset.directory` 指向外部数据集目录（需包含对应的题目文件以及 `possible_answer/`、`multi_turn_func_doc/` 等子目录）。`scripts/bfcl_cli.py` 会在 BFCL 加载数据前动态重定向路径，并且兼容“只包含部分题型”或“单题评测时 `stdev` 计算”等边界情况。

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
uv run --locked python -m traceboard.server
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--port` | `8765` | 本地监听端口（固定绑定 `127.0.0.1`） |
| `--runs` | `./runs` | 要扫描的评测产物根目录 |
| `--cache` | `./traceboard/.cache` | SQLite 索引与离线复核缓存目录 |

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
uv run --locked python -m traceboard.bfcl --run qwen3-1.7b-bfcl-v4
```

脚本会用当前固定版本的 BFCL 打分器逐题离线重放所有已通过的样本，并将证据写入 `traceboard/.cache/evidence-<revision>.sqlite3`（与当前批次文件版本绑定）。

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

### 5. 打开看板显示 `请先在 traceboard/web 执行 npm ci && npm run build`

`traceboard/web/dist/` 尚未构建（它在 `.gitignore` 中，不会随代码仓库分发）。按 [构建看板前端](#5-构建看板前端首次使用看板前) 执行一次编译即可。

### 6. 看板里提示「已更新，请刷新索引」

说明在浏览期间 `runs/` 下的对应 JSONL 文件发生了变化或被新评测覆盖。直接点击看板右上角的 **「刷新数据」** 按钮即可。

### 7. 怎么排查评测中出现的推理异常？

1. 先看 `runs/<run_name>/score/inference_errors.json`，按 `inference_errors_by_kind` 确认错误大类：
   - `context_length_exceeded`：多见于 `multi_turn_long_context`，输入 token 数超过了模型的上下文长度上限（例如 Qwen3-1.7B 默认 40960）。
   - `malformed_tool_call`：模型输出的工具调用 JSON 缺少 `name` 或 `arguments` 字段，导致 BFCL 的解析器抛出 `KeyError`。
   - `out_of_memory` / `connection_error` / `timeout`：调低 `generation.threads`、调整 `server.memory_fraction` 或增大 `tensor_parallel_size`。
2. 再看 `runs/<run_name>/server.log` 查看推理引擎侧的详细报错。
3. 在看板的「Bad case 分布」中直接点击对应推理异常类型，逐题点开右侧「展开推理异常堆栈」与左侧对话轨迹定位具体轮次。
