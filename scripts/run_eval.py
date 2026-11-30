"""Deploy a local backend, generate BFCL responses and score them from one JSON config."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.request import ProxyHandler, build_opener

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from bfcl_cli import configure_data
from check_results import check_results, write_error_report

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = Path("runs/configured")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Model(Settings):
    bfcl_name: str = Field(min_length=1)
    path: Path | None = None


class Server(Settings):
    backend: Literal["sglang", "bfcl-sglang", "vllm", "vllm-original"]
    devices: list[int] = Field(default_factory=lambda: [0], min_length=1)
    port: int = Field(default=8107, ge=1, le=65535)
    startup_timeout_seconds: float = Field(default=300, gt=0)
    cuda_compat_dir: Path | None = None
    dtype: str = "bfloat16"
    tensor_parallel_size: int = Field(default=1, ge=1)
    memory_fraction: float = Field(default=0.35, gt=0, le=1)
    seed: int = 42
    extra_args: list[str] = Field(default_factory=list)

    @property
    def bfcl_backend(self) -> str:
        return "sglang" if "sglang" in self.backend else "vllm"

    @model_validator(mode="after")
    def validate_devices(self):
        if min(self.devices) < 0 or len(set(self.devices)) != len(self.devices):
            raise ValueError("devices must contain unique, nonnegative GPU indices")
        if self.tensor_parallel_size > len(self.devices):
            raise ValueError("tensor_parallel_size cannot exceed the number of visible GPUs")
        return self

    def arguments(self) -> list[str]:
        if self.bfcl_backend == "sglang":
            flags = ["--tp-size", "--mem-fraction-static", "--random-seed"]
        else:
            flags = ["--tensor-parallel-size", "--gpu-memory-utilization", "--seed"]
        parallel, memory, seed = flags
        return ["--dtype", self.dtype, parallel, str(self.tensor_parallel_size),
                memory, str(self.memory_fraction), seed, str(self.seed), *self.extra_args]


class Dataset(Settings):
    directory: Path | None = None
    cases_file: Path | None = None
    categories: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_selection(self):
        if (self.cases_file is None) == (self.categories is None):
            raise ValueError("set exactly one of cases_file or categories")
        return self


class Generation(Settings):
    temperature: float = Field(default=0.001, ge=0)
    threads: int = Field(default=16, ge=1)
    include_input_log: bool = False
    exclude_state_log: bool = False


class Execution(Settings):
    stage: Literal["all", "generate", "evaluate"] = "all"
    run_dir: Path | None = None
    allow_overwrite: bool = False

    @field_validator("run_dir", mode="before")
    @classmethod
    def reject_blank_run_dir(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("use null for an automatically created run directory")
        return value

    @model_validator(mode="after")
    def validate_run_dir(self):
        if self.run_dir is None and (self.stage == "evaluate" or self.allow_overwrite):
            raise ValueError("set execution.run_dir for evaluate or allow_overwrite")
        return self


class RunConfig(Settings):
    model: Model
    dataset: Dataset
    server: Server | None = None
    generation: Generation = Field(default_factory=Generation)
    execution: Execution = Field(default_factory=Execution)

    @model_validator(mode="after")
    def validate_generation(self):
        if self.execution.stage != "evaluate":
            if self.model.path is None or self.server is None:
                raise ValueError("generation requires model.path and server")
        return self


def select_cases(
    config: RunConfig, recorded_manifest: Path | None = None
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
    from bfcl_eval.utils import is_memory_prereq, load_dataset_entry, parse_test_category_argument

    model = MODEL_CONFIG_MAPPING.get(config.model.bfcl_name)
    if model is None or not issubclass(model.model_handler, OSSHandler):
        raise ValueError(f"{config.model.bfcl_name!r} must name a registered local BFCL model")

    dataset = config.dataset
    requested = None
    cases_file = recorded_manifest or dataset.cases_file
    if cases_file is not None:
        requested = TypeAdapter(dict[str, list[str]]).validate_json(cases_file.read_text())
        if not requested or any(not ids for ids in requested.values()):
            raise ValueError(f"{cases_file}: expected at least one ID per category")
        categories = list(requested)
        if set(parse_test_category_argument(categories)) != set(categories):
            raise ValueError(f"{cases_file}: use individual BFCL categories")
    else:
        categories = parse_test_category_argument(dataset.categories)

    manifest = {}
    score_ids = {}
    for category in categories:
        if category == "format_sensitivity" and model.is_fc_model:
            raise ValueError("BFCL format_sensitivity requires a prompting model")
        all_ids = [case["id"] for case in load_dataset_entry(category)]
        ids = requested[category] if requested is not None else all_ids
        if not ids or len(ids) != len(set(ids)) or set(ids) - set(all_ids):
            raise ValueError(f"{category}: expected unique IDs from the configured dataset")
        manifest[category] = ids
        # BFCL stores memory prerequisites in a separate file.
        score_ids[category] = [case_id for case_id in ids if not is_memory_prereq(case_id)]
        if not score_ids[category]:
            raise ValueError(f"{category}: select at least one scoreable case")
    return manifest, score_ids


@contextmanager
def process_group(command, *, env, stdout=None):
    # GPU workers and the uv child belong to one group so cancellation cleans up both.
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout,
                               stderr=subprocess.STDOUT if stdout is not None else None,
                               start_new_session=True)
    try:
        yield process
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                continue
        process.wait()


def wait_for_model(server, port: int, model_path: str, timeout: float) -> None:
    client = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"model server exited (status {server.returncode})")
        try:
            with client.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                models = [entry["id"] for entry in json.load(response)["data"]]
        except OSError:
            time.sleep(0.5)
            continue
        if model_path not in models:
            raise RuntimeError(f"server advertised {models}, expected {model_path}")
        return
    raise TimeoutError(f"server did not become ready within {timeout:g} seconds")


def run_bfcl(command, env, server=None) -> None:
    with process_group([sys.executable, "-u", "scripts/bfcl_cli.py", *command], env=env) as child:
        while True:
            try:
                status = child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                if server is not None and server.poll() is not None:
                    raise RuntimeError(f"model server exited during generation (status {server.returncode})")
                continue
            if status:
                raise RuntimeError(f"BFCL {command[0]} exited with status {status}")
            return


def resolve_paths(config: RunConfig) -> None:
    # Relative paths have the same meaning regardless of where the config is saved.
    for obj, key in [(config.model, "path"), (config.dataset, "directory"), (config.dataset, "cases_file")]:
        path = getattr(obj, key)
        if path is not None:
            setattr(obj, key, (ROOT / path).resolve())
    if config.dataset.directory is not None and not config.dataset.directory.is_dir():
        raise ValueError(f"dataset.directory does not exist: {config.dataset.directory}")


def validate_server(config: RunConfig) -> None:
    if not (config.model.path / "config.json").is_file():
        raise ValueError(f"model.path must be a local checkpoint directory: {config.model.path}")
    server = config.server
    if server.cuda_compat_dir is not None:
        server.cuda_compat_dir = (ROOT / server.cuda_compat_dir).resolve()
        if not (server.cuda_compat_dir / "libcuda.so.1").is_file():
            raise ValueError(f"CUDA compatibility library not found in {server.cuda_compat_dir}")
    # A generation run owns its server and must start with a free port.
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", server.port)) == 0:
            raise ValueError(f"local port {server.port} is already in use")


def bfcl_environment(config: RunConfig) -> dict[str, str]:
    env = dict(os.environ, LOCAL_SERVER_ENDPOINT="127.0.0.1",
               LOCAL_BFCL_DATA_DIR=str(config.dataset.directory))
    if config.server is not None:
        env["LOCAL_SERVER_PORT"] = str(config.server.port)
    # Keep proxy routing for external tools and Hugging Face, and bypass it for the local model.
    bypass = ["127.0.0.1", "localhost", *env.get("NO_PROXY", "").split(","),
              *env.get("no_proxy", "").split(",")]
    env["NO_PROXY"] = env["no_proxy"] = ",".join(dict.fromkeys(filter(None, bypass)))
    for key in ("REMOTE_OPENAI_BASE_URL", "REMOTE_OPENAI_API_KEY", "REMOTE_OPENAI_TOKENIZER_PATH"):
        env.pop(key, None)
    return env


def generate_results(config: RunConfig, work: Path, categories: str, env: dict[str, str]) -> None:
    server, model, gen = config.server, config.model, config.generation
    server_env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, server.devices)),
                      LOCAL_SERVER_PORT=str(server.port), CUDA_COMPAT_DIR=str(server.cuda_compat_dir or ""))
    generate = ["generate", "--model", model.bfcl_name, "--local-model-path", str(model.path),
                "--skip-server-setup", "--backend", server.bfcl_backend,
                "--temperature", str(gen.temperature), "--num-threads", str(gen.threads)]
    generate += ["--run-ids"] if config.dataset.cases_file is not None else ["--test-category", categories]
    if gen.include_input_log:
        generate.append("--include-input-log")
    if gen.exclude_state_log:
        generate.append("--exclude-state-log")
    launch = ["bash", "scripts/serve_backend.sh", server.backend, str(model.path), *server.arguments()]
    log_path = work / "server.log"
    with log_path.open("w") as log, process_group(launch, env=server_env, stdout=log) as service:
        print(f"Starting {server.backend} on 127.0.0.1:{server.port}. Log: {log_path}", flush=True)
        wait_for_model(service, server.port, str(model.path), server.startup_timeout_seconds)
        run_bfcl(generate, env, service)


GENERATION_ARTIFACTS = ("result", "server.log", "config.resolved.json", "test_case_ids_to_generate.json")


def publish_outputs(work: Path, run_dir: Path, publish: tuple[str, ...], replace: tuple[str, ...]) -> None:
    # Publish only after every requested stage succeeds. An overwrite that fails
    # during generation or scoring leaves the previous committed outputs intact.
    backup = work / "previous"
    backup.mkdir()
    moved = []
    installed = []
    try:
        for name in replace:
            old = run_dir / name
            if old.exists() or old.is_symlink():
                old.rename(backup / name)
                moved.append(name)
        for name in publish:
            (work / name).rename(run_dir / name)
            installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (run_dir / name).rename(work / name)
        for name in reversed(moved):
            (backup / name).rename(run_dir / name)
        raise


def run_stages(config: RunConfig, run_dir: Path, work: Path) -> None:
    generating = config.execution.stage != "evaluate"
    scoring = config.execution.stage != "generate"
    os.environ["BFCL_PROJECT_ROOT"] = str(work)
    config.dataset.directory = configure_data(config.dataset.directory)

    # Score the saved sample snapshot even if the original ID file has since changed.
    manifest_path = run_dir / "test_case_ids_to_generate.json"
    saved_manifest = manifest_path if not generating and manifest_path.is_file() else None
    manifest, score_ids = select_cases(config, saved_manifest)
    categories = ",".join(manifest)
    env = bfcl_environment(config)

    if generating:
        (work / "config.resolved.json").write_text(config.model_dump_json(indent=2) + "\n")
        (work / "test_case_ids_to_generate.json").write_text(json.dumps(manifest, indent=2) + "\n")
        generate_results(config, work, categories, env)

    result_run = work if generating else run_dir
    inference_errors = check_results(result_run, config.model.bfcl_name, score_ids)
    if scoring:
        evaluate = ["evaluate", "--model", config.model.bfcl_name, "--test-category", categories,
                    "--result-dir", str(result_run / "result")]
        if config.dataset.cases_file is not None:
            evaluate.append("--partial-eval")
        run_bfcl(evaluate, env)
        score_dir = work / "score"
        write_error_report(score_dir, config.model.bfcl_name, score_ids, inference_errors)
        (score_dir / "config.resolved.json").write_text(config.model_dump_json(indent=2) + "\n")


def run(config_path: Path) -> Path:
    data = json.loads(config_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("the configuration must be a JSON object")
    if "output_dir" in data:
        raise ValueError("remove output_dir and use execution.run_dir; null creates a run under runs/configured")
    execution = Execution.model_validate(data.get("execution", {}))
    generating = execution.stage != "evaluate"
    scoring = execution.stage != "generate"
    config = RunConfig.model_validate(data) if generating else None
    if config is not None:
        resolve_paths(config)

    run_dir = (ROOT / execution.run_dir).resolve() if execution.run_dir is not None else None
    if run_dir is None:
        runs_dir = ROOT / DEFAULT_RUNS_DIR
        runs_dir.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("%Y%m%d-%H%M%S-")
        run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=runs_dir))
    elif generating:
        run_dir.mkdir(parents=True, exist_ok=True)
    if not run_dir.is_dir():
        raise ValueError(f"execution.run_dir does not exist: {run_dir}")
    publish = GENERATION_ARTIFACTS if generating else ()
    if scoring:
        publish += ("score",)
    # Generation changes the meaning of all existing scores in this run.
    replace = (*GENERATION_ARTIFACTS, "score") if generating else ("score",)

    with (run_dir / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"run directory is already in use: {run_dir}") from None
        if not execution.allow_overwrite:
            conflicts = [name for name in replace if (run_dir / name).exists() or (run_dir / name).is_symlink()]
            if conflicts:
                raise ValueError(f"{run_dir}: {', '.join(conflicts)} already exist; set execution.allow_overwrite to replace outputs")
        if generating:
            validate_server(config)
        elif not (run_dir / "result").is_dir():
            raise ValueError(f"no BFCL result directory to score: {run_dir / 'result'}")

        if config is None:
            # Load provenance while holding the same lock as generation, so
            # scoring cannot pair an old config with newly replaced results.
            saved = run_dir / "config.resolved.json"
            if saved.is_file():
                saved_config = json.loads(saved.read_text())
                # Existing runs may carry the former directory field in their provenance.
                saved_config.pop("output_dir", None)
                data = saved_config | data
            config = RunConfig.model_validate(data)
            resolve_paths(config)
        config.execution.run_dir = run_dir

        print(f"Run directory: {run_dir}", flush=True)
        work = Path(tempfile.mkdtemp(prefix=".attempt-", dir=run_dir))
        try:
            run_stages(config, run_dir, work)
            publish_outputs(work, run_dir, publish, replace)
        except BaseException:
            print(f"Attempt files: {work}", file=sys.stderr)
            raise
        shutil.rmtree(work)

    return run_dir / ("score" if scoring else "result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to a run configuration in JSON")
    args = parser.parse_args()
    try:
        result = run(args.config)
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"Evaluation failed: {error}")
    print(f"Done. Results: {result}")


if __name__ == "__main__":
    # Route external termination through the same cleanup path as Ctrl-C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
