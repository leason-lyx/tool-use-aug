"""Read-only BFCL artifact indexing, with on-demand JSONL record access."""

import csv
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.check_results import describe_inference_error


ARTIFACT = re.compile(r"BFCL_v\d+_(.+)_(result|score)\.json$")
MANIFEST = "test_case_ids_to_generate.json"
SCHEMA_VERSION = 4
OVERALL_REPORT = "data_overall.csv"
# BFCL v4's pinned scorer weights these five inputs in its overall score.
OFFICIAL_COMPONENTS = (
    ("non_live", "data_non_live.csv", "Non-Live Overall Acc", 10),
    ("live", "data_live.csv", "Live Overall Acc", 10),
    ("irrelevance", OVERALL_REPORT, "Irrelevance Detection", 10),
    ("multi_turn", "data_multi_turn.csv", "Multi Turn Overall Acc", 30),
    ("agentic", "data_agentic.csv", "Agentic Overall Acc", 40),
)
OFFICIAL_REPORTS = tuple(dict.fromkeys(source for _, source, _, _ in OFFICIAL_COMPONENTS))
COUNTS = """
    COUNT(*) FILTER (WHERE prerequisite = 0) AS total,
    COUNT(*) FILTER (WHERE prerequisite = 0 AND result_span IS NOT NULL) AS generated,
    COUNT(*) FILTER (WHERE verdict IS NOT NULL) AS scored,
    COUNT(*) FILTER (WHERE verdict = 1) AS passed,
    COUNT(*) FILTER (WHERE verdict = 0) AS failed,
    COUNT(*) FILTER (WHERE inference_kind IS NOT NULL) AS inference_errors,
    COUNT(*) FILTER (WHERE prerequisite = 1) AS prerequisites
"""
LIST_FIELDS = """category, case_id, prerequisite, verdict, inference_kind, error_type,
    result_span IS NOT NULL AS generated, turns, steps, input_tokens, output_tokens, latency"""
SCHEMA = """
CREATE TABLE runs (
    id TEXT PRIMARY KEY, label TEXT NOT NULL, model TEXT, backend TEXT, stage TEXT,
    partial INTEGER NOT NULL, official TEXT NOT NULL, issues TEXT NOT NULL,
    dataset TEXT, updated REAL NOT NULL, revision TEXT NOT NULL
);
CREATE TABLE cases (
    run_id TEXT NOT NULL, category TEXT NOT NULL, case_id TEXT NOT NULL,
    prerequisite INTEGER NOT NULL, verdict INTEGER, inference_kind TEXT, error_type TEXT,
    result_span TEXT, score_span TEXT, turns INTEGER, steps INTEGER,
    input_tokens INTEGER, output_tokens INTEGER, latency REAL,
    PRIMARY KEY (run_id, category, case_id)
);
"""


class StaleArtifact(Exception):
    pass


def signature(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def files_for(run, kind, model):
    folder = run / kind
    if model:
        folder /= model.replace("/", "_")
    return [
        path for path in sorted(folder.rglob(f"*_{kind}.json"))
        if ARTIFACT.fullmatch(path.name)
    ]


def read_object(path, default):
    if not path.is_file():
        return default
    with path.open() as stream:
        return json.load(stream)


def records(path, root, issues):
    """Yield each complete record and a verified location without retaining the log."""
    with path.open("rb") as stream:
        stamp = signature(os.fstat(stream.fileno()))
        relative = str(path.relative_to(root))
        end = stamp[2]
        line = 0
        while (offset := stream.tell()) < end:
            raw = stream.readline(end - offset)
            line += 1
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("expected JSON object")
            except ValueError:
                issues.append(f"{relative}:{line} 无法读取该条 JSON 记录")
                continue
            yield row, (relative, offset, len(raw), line, stamp)
        after = signature(os.fstat(stream.fileno()))
        if stamp != after or after != signature(path.stat()):
            raise StaleArtifact(f"{relative} 正在更新，稍后刷新索引")


def read_span(root, encoded):
    if encoded is None:
        return None
    relative, offset, size, line, stamp = json.loads(encoded)
    path = root / relative
    try:
        with path.open("rb") as stream:
            if tuple(stamp) != signature(os.fstat(stream.fileno())):
                raise StaleArtifact(f"{relative} 已更新，请刷新索引")
            stream.seek(offset)
            row = json.loads(stream.read(size))
            if tuple(stamp) != signature(os.fstat(stream.fileno())):
                raise StaleArtifact(f"{relative} 已更新，请刷新索引")
    except (FileNotFoundError, ValueError) as error:
        raise StaleArtifact(f"{relative}:{line} 已更新，请刷新索引") from error
    return row


def source(encoded):
    if encoded:
        path, _, _, line, _ = json.loads(encoded)
        return {"file": path, "line": line}
    return None


def numeric_total(value):
    if isinstance(value, list):
        totals = [numeric_total(item) for item in value]
        return sum(item for item in totals if item is not None) if any(
            item is not None for item in totals
        ) else None
    if type(value) in (float, int) and 0 <= value < float("inf"):
        return value
    return None


def step_counts(record):
    result = record.get("result")
    inference_log = record.get("inference_log") or []
    turns = [
        item for item in inference_log
        if isinstance(item, dict) and "begin_of_turn_query" in item
    ]
    if turns:
        return len(turns), sum(sum(key.startswith("step_") for key in turn) for turn in turns)
    if isinstance(result, list) and all(isinstance(item, list) for item in result):
        return len(result), sum(map(len, result))
    return (1, 1) if result is not None and "traceback" not in record else (None, None)


def score_candidates(path, root, expected, cases, issues):
    rows = records(path, root, issues)
    header, header_location = next(rows, ({}, None))
    explicit = {}
    valid = True
    for row, location in rows:
        case_id = row.get("id")
        verdict = row.get("valid", False)
        if case_id not in cases or case_id in explicit or type(verdict) is not bool:
            valid = False
            continue
        error = row.get("error")
        kind = row.get("error_type") or (error.get("error_type") if isinstance(error, dict) else None)
        explicit[case_id] = (int(verdict), kind or (None if verdict else "unspecified"), location)

    total, correct = header.get("total_count"), header.get("correct_count")
    failures = sum(not row[0] for row in explicit.values())
    covered = (
        valid and expected is not None and expected == set(cases)
        and len(issues) == 0 and type(total) is int and type(correct) is int
        and total == len(cases) and total - correct == failures and 0 <= correct <= total
    )
    if not covered:
        issues.append(f"{path.relative_to(root)} 的评分覆盖无法与题目清单核对")
        return explicit if valid else {}
    return {
        case_id: explicit.get(case_id, (1, None, header_location))
        for case_id in cases
    }


def report_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def reported_value(row, column):
    value = (row.get(column) or "").strip()
    return value if value and value.upper() != "N/A" else None


def official_scores(score_dir, root):
    overall_path = score_dir / OVERALL_REPORT
    model_rows = report_rows(overall_path)
    if len(model_rows) != 1:
        return {}
    overall, = model_rows
    model = overall.get("Model")
    reports = {OVERALL_REPORT: overall}
    for filename in OFFICIAL_REPORTS:
        if filename != OVERALL_REPORT:
            matches = [row for row in report_rows(score_dir / filename) if row.get("Model") == model]
            if len(matches) == 1:
                reports[filename] = matches[0]
    return {
        "overall": reported_value(overall, "Overall Acc"),
        "file": str(overall_path.relative_to(root)),
        "model": model,
        "components": [
            {"key": key, "score": reported_value(reports.get(filename, {}), column),
             "weight": weight, "file": filename}
            for key, filename, column, weight in OFFICIAL_COMPONENTS
        ],
        "columns": {
            field: reported_value(overall, field)
            for field in overall
            if field and field not in {"Rank", "Overall Acc", "Model", "Model Link", "Organization", "License"}
        },
    }


def index_run(connection, root, run, file_lists, revision):
    relative = run.relative_to(root)
    run_id = relative.as_posix()
    config = read_object(run / "config.resolved.json", {})
    score_config = read_object(run / "score/config.resolved.json", {})
    manifest = read_object(run / MANIFEST, {})
    model = config.get("model", {}).get("bfcl_name")
    backend = config.get("server", {}).get("backend")
    dataset = config.get("dataset", {}).get("directory")
    expected = defaultdict(set)
    issues = []
    cases = defaultdict(dict)
    for category, ids in manifest.items():
        if len(set(ids)) != len(ids):
            issues.append(f"{category} 的题目清单含重复 ID")
        for case_id in ids:
            group = f"{category}_prereq" if "_prereq_" in case_id else category
            expected[group].add(case_id)
            cases[group][case_id] = {}

    result_files, score_files = file_lists
    duplicates = defaultdict(set)
    for path in result_files:
        category = ARTIFACT.fullmatch(path.name)[1]
        for row, location in records(path, root, issues):
            if not isinstance(case_id := row.get("id"), str):
                issues.append(f"{location[0]}:{location[3]} 缺少题目 ID")
                continue
            info = cases[category].setdefault(case_id, {})
            if info.get("result_span"):
                duplicates[category].add(case_id)
                continue
            turns, steps = step_counts(row)
            inference_kind = None
            if "traceback" in row:
                inference_kind = describe_inference_error(
                    row, category, path, location[3], scored=not category.endswith("_prereq")
                )["kind"]
            info.update(
                result_span=location, inference_kind=inference_kind, turns=turns, steps=steps,
                input_tokens=numeric_total(row.get("input_token_count")),
                output_tokens=numeric_total(row.get("output_token_count")),
                latency=numeric_total(row.get("latency")),
            )
    for category, ids in duplicates.items():
        issues.append(f"{category} 有 {len(ids)} 条重复题目 ID")

    score_model = score_config.get("model", {}).get("bfcl_name")
    score_dataset = score_config.get("dataset", {}).get("directory")
    if score_config and (score_model != model or score_dataset != dataset):
        issues.append("生成与评分配置中的模型或数据集路径不一致")
        score_files = []

    for path in score_files:
        category = ARTIFACT.fullmatch(path.name)[1]
        found = {case_id for case_id, info in cases[category].items() if info.get("result_span")}
        problems = [f"{category} 的结果有重复 ID"] if duplicates[category] else []
        verdicts = score_candidates(path, root, expected.get(category), found, problems)
        issues.extend(problems)
        for case_id, (verdict, error_type, score_span) in verdicts.items():
            cases[category][case_id].update(verdict=verdict, error_type=error_type, score_span=score_span)

    official = official_scores(run / "score", root) if score_files else {}

    partial = run.name.startswith(".attempt-")
    label = f"{run.parent.name} / {run.name}" if partial else run_id
    connection.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, label, model, backend, config.get("execution", {}).get("stage"), partial,
         json.dumps(official), json.dumps(issues, ensure_ascii=False), dataset, run.stat().st_mtime, revision),
    )
    fields = (
        "verdict", "inference_kind", "error_type", "result_span", "score_span",
        "turns", "steps", "input_tokens", "output_tokens", "latency",
    )
    connection.executemany(
        "INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            (run_id, category, case_id, category.endswith("_prereq"),
             *[json.dumps(info[key]) if key.endswith("_span") and info.get(key) is not None
               else info.get(key) for key in fields])
            for category, entries in cases.items()
            for case_id, info in entries.items()
        ),
    )


def artifact_state(root):
    for directory in sorted(root.rglob(MANIFEST)):
        run = directory.parent
        config = read_object(run / "config.resolved.json", {})
        model = config.get("model", {}).get("bfcl_name")
        if not model:
            continue
        result_files = files_for(run, "result", model)
        score_files = files_for(run, "score", model)
        relevant = [
            directory, run / "config.resolved.json", run / "score/config.resolved.json",
            *(run / "score" / filename for filename in OFFICIAL_REPORTS),
            *result_files, *score_files,
        ]
        stamp = [
            (str(path.relative_to(root)), signature(path.stat()))
            for path in relevant if path.is_file()
        ]
        revision = hashlib.sha256(json.dumps(stamp).encode()).hexdigest()
        yield run, (result_files, score_files), revision


def connect(database):
    connection = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return closing(connection)


def rebuild(root, database):
    """Publish a whole index atomically so requests see one generation of the data."""
    state = list(artifact_state(root))
    revisions = {path.relative_to(root).as_posix(): revision for path, _, revision in state}
    if database.is_file():
        with connect(database) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == SCHEMA_VERSION and revisions == dict(connection.execute("SELECT id, revision FROM runs").fetchall()):
                return len(state)
    database.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=database.parent, prefix="index-", suffix=".sqlite3", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with closing(sqlite3.connect(staging)) as connection:
            connection.executescript(SCHEMA)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            for run, files, revision in state:
                index_run(connection, root, run, files, revision)
            if [(run, rev) for run, _, rev in state] != [
                (run, rev) for run, _, rev in artifact_state(root)
            ]:
                raise StaleArtifact("BFCL 产物正在更新，稍后刷新索引")
            connection.commit()
        staging.replace(database)
    finally:
        staging.unlink(missing_ok=True)
    return len(state)
