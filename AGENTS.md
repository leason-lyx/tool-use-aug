## 技术栈与工具链
- **环境与构建**：使用 `uv` + `hatchling`，`pyproject.toml` 为唯一依赖与配置源。
- **PyTorch 源**：`torch` 通过 `[tool.uv.sources]` 绑定显式 PyTorch CUDA index（按集群驱动选 `cuXXX`），不从 PyPI 安装。
- **代码质量**：使用 `ruff`（格式化与 lint）、`pre-commit`（排除 `^third_party/`，禁止 `--no-verify`，`ruff-pre-commit` 版本与 `uv.lock` 对齐）和 `ty`（类型检查，不放进 `pre-commit`）。
- **配置管理**：使用 `Hydra` + `OmegaConf`。

## Ruff 规则（全部写在 `pyproject.toml`，不建 `ruff.toml`）
- `line-length = 120`，`extend-exclude = ["third_party/"]`，`docstring-code-format = true`。
- `select = ["E", "W", "F", "I", "B", "UP", "SIM", "C4", "PIE", "PGH", "RUF", "N", "NPY"]`。
- `ignore = ["E501", "E741", "N803", "N806", "N812", "RUF001", "RUF002", "RUF003"]`；`__init__.py` 忽略 `F401`。
- 行内 `# noqa` 必须带具体规则号和原因（批量禁用放 `per-file-ignores`）；`--unsafe-fixes` 需审 diff 后提交。

## 目录结构
- `src/<pkg>/`：唯一放可复用代码的地方，包内一律绝对导入，禁止 import 副作用。
- `configs/`：Hydra 配置；`scripts/`：仅放启动脚本与一次性脚本，不放可复用逻辑。
- `third_party/`：外部代码原样保留（排除出 lint 和 pre-commit）；确需修改时注明原因与上游版本。
- 运行产物（checkpoint、日志、wandb）只写入 `outputs/` 或被忽略的目录，不入库。

## 编码与注释约定
- **类型标注**：所有函数签名必须写类型标注，用 `ty` 检查。
- **Docstring**：公开函数和类写 Google 风格 docstring（Args / Returns / Raises），中英文均可，单文件保持一致。
- **注释**：只解释“为什么”，不复述代码在做什么
- **参数与日志**：超参数/路径/开关进 Hydra 配置（无魔法数字）；路径用 `pathlib.Path`；日志用 `logging+ rich 或 hydra-colorlog`；不静默吞异常，跳过时至少打 warning。