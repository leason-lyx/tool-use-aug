"""Launch the SGLang inference server from its locked uv environment."""

import argparse
import os
import subprocess
from pathlib import Path

from tool_use_aug.config import PROJECT_ROOT, load_config

SGLANG_PROJECT = PROJECT_ROOT / "backends/sglang"
CUDA_TOOLKIT_SUBPATH = Path("lib/python3.12/site-packages/nvidia/cu13")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_SGLANG_ARGS = (
    "--dtype",
    "bfloat16",
    "--mem-fraction-static",
    "0.35",
    "--random-seed",
    "42",
    "--cuda-graph-backend-decode",
    "disabled",
    "--cuda-graph-backend-prefill",
    "disabled",
    "--disable-radix-cache",
)


def _prepend_paths(env: dict[str, str], key: str, *paths: Path) -> None:
    previous = env.get(key)
    values = [str(path) for path in paths]
    if previous:
        values.append(previous)
    env[key] = os.pathsep.join(values)


def _cuda_environment(uv: list[str], environment: Path, toolkit: Path, env: dict[str, str]) -> None:
    if not (toolkit / "bin/nvcc").is_file():
        subprocess.run([*uv, "sync", "--locked"], env=env, check=True)
    env["CUDA_HOME"] = str(toolkit)
    _prepend_paths(env, "PATH", toolkit / "bin")
    # FlashInfer links with -lcudart, but the CUDA wheel ships the SONAME only.
    link_dir = environment / "cuda-link"
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / "libcudart.so"
    runtime = toolkit / "lib/libcudart.so.13"
    try:
        link.symlink_to(runtime)
    except FileExistsError:
        if not link.is_symlink() or link.readlink() != runtime:
            raise
    _prepend_paths(env, "LIBRARY_PATH", link_dir, toolkit / "lib")


def main() -> None:
    """Prepare the locked SGLang environment and exec the inference server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/eval.yaml")
    parser.add_argument("model_path", nargs="?")
    parser.add_argument("server_options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = load_config(args.config)
    server_cfg = config.get("server", {})

    env = os.environ.copy()
    default_devices = ",".join(map(str, server_cfg.get("devices", [0])))
    env.setdefault("CUDA_VISIBLE_DEVICES", default_devices)
    bypass = dict.fromkeys(
        host.strip()
        for value in ("127.0.0.1,localhost", env.get("NO_PROXY", ""), env.get("no_proxy", ""))
        for host in value.split(",")
        if host.strip()
    )
    env["NO_PROXY"] = env["no_proxy"] = ",".join(bypass)
    if cuda_dir := env.get("CUDA_COMPAT_DIR"):
        compat = Path(cuda_dir)
        if not os.access(compat / "libcuda.so.1", os.R_OK):
            parser.error(f"Missing readable libcuda.so.1 in {compat}")
        _prepend_paths(env, "LD_LIBRARY_PATH", compat)

    # An isolated backend must use the environment belonging to its own lock.
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    uv = ["uv", "--project", str(SGLANG_PROJECT)]
    environment = SGLANG_PROJECT / ".venv"
    _cuda_environment(uv, environment, environment / CUDA_TOOLKIT_SUBPATH, env)

    model_path = args.model_path or str(PROJECT_ROOT / config["model"]["path"])
    port = env.get("LOCAL_SERVER_PORT", str(server_cfg.get("port", 8107)))
    command = [
        *uv,
        "run",
        "--locked",
        "--inexact",
        "sglang",
        "serve",
        "--model-path",
        model_path,
        *(args.server_options or DEFAULT_SGLANG_ARGS),
        "--host",
        DEFAULT_HOST,
        "--port",
        port,
    ]
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
