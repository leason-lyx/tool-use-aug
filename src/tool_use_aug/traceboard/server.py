"""Serve a local, read-only BFCL dashboard and its indexed query API."""

import argparse
import json
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tool_use_aug.config import PROJECT_ROOT as ROOT
from tool_use_aug.logging import configure_logging
from tool_use_aug.traceboard.bfcl import (
    RULES,
    dataset_case,
    dataset_entries,
    diagnosis,
    evidence_path,
    failed_turn,
    rule_for,
)
from tool_use_aug.traceboard.index import (
    COUNTS,
    LIST_FIELDS,
    StaleArtifactError,
    connect,
    read_span,
    rebuild,
    source,
)
from tool_use_aug.traceboard.settings import settings
from tool_use_aug.traceboard.trajectory import timeline

STATUS = {
    "passed": "verdict = 1",
    "failed": "verdict = 0",
    "inference": "inference_kind IS NOT NULL",
    "unscored": "verdict IS NULL AND prerequisite = 0 AND result_span IS NOT NULL",
    "missing": "result_span IS NULL",
    "prerequisite": "prerequisite = 1",
}
SORT = {
    "id": "category, case_id",
    "latency": "latency DESC NULLS LAST, category, case_id",
    "steps": "steps DESC NULLS LAST, category, case_id",
    "tokens": "output_tokens DESC NULLS LAST, category, case_id",
}


def select_run(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    """Look up an indexed run by its public identifier.

    Args:
        connection: Read-only index connection.
        run_id: Run path relative to the configured runs directory.

    Returns:
        The indexed run row.

    Raises:
        HTTPException: The index does not contain this run.
    """
    row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "找不到此评测批次")
    return row


def load_proof(cache: Path, revision: str, category: str, case_id: str) -> dict[str, Any] | None:
    """Retrieve stored replay evidence for a passing case.

    Args:
        cache: Dashboard cache directory.
        revision: Indexed source fingerprint.
        category: BFCL category.
        case_id: Case identifier.

    Returns:
        The replay payload if this revision has evidence.
    """
    path = evidence_path(cache, revision)
    if not path.is_file():
        return None
    with connect(path) as connection:
        row = connection.execute(
            "SELECT payload FROM evidence WHERE category = ? AND case_id = ?",
            (category, case_id),
        ).fetchone()
    return json.loads(row[0]) if row else None


def create_app(runs: Path, cache: Path, web: Path | None = None) -> FastAPI:
    """Create the read-only dashboard API and serve any built frontend.

    Args:
        runs: Directory containing evaluation runs and staged attempts.
        cache: Directory where the dashboard stores its SQLite index.
        web: Optional path to built frontend assets.

    Returns:
        An app that refreshes its index when started.
    """
    if web is None:
        web = ROOT / settings()["web"]
    database = cache / "index.sqlite3"
    refresh_lock = Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        rebuild(runs, database)
        yield

    app = FastAPI(title="BFCL Traceboard", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/api/runs")
    def run_list() -> list[dict[str, Any]]:
        with connect(database) as connection:
            rows = connection.execute(
                """SELECT id, label, model, backend, partial, updated, official
                   FROM runs ORDER BY (official != '{}') DESC, partial ASC, updated DESC"""
            )
            return [{**dict(row), "official": json.loads(row["official"])} for row in rows]

    @app.post("/api/refresh")
    def refresh() -> dict[str, int]:
        if not refresh_lock.acquire(blocking=False):
            raise HTTPException(409, "正在刷新索引")
        try:
            count = rebuild(runs, database)
            dataset_entries.cache_clear()
        except StaleArtifactError as error:
            raise HTTPException(409, str(error)) from error
        finally:
            refresh_lock.release()
        return {"runs": count}

    @app.get("/api/overview")
    def overview(run: str, category: str = "") -> dict[str, Any]:
        with connect(database) as connection:
            current = select_run(connection, run)
            categories = [
                dict(row)
                for row in connection.execute(
                    f"""SELECT category, {COUNTS} FROM cases WHERE run_id = ?
                        GROUP BY category ORDER BY category""",
                    (run,),
                )
            ]
            filters = ["run_id = ?"]
            args = [run]
            if category:
                filters.append("category = ?")
                args.append(category)
            where = " AND ".join(filters)
            summary = dict(
                connection.execute(
                    f"SELECT {COUNTS} FROM cases WHERE {where}",
                    args,
                ).fetchone()
            )
            errors = [
                dict(row)
                for row in connection.execute(
                    f"""SELECT 'score' AS kind, error_type AS type, COUNT(*) AS count
                        FROM cases WHERE {where} AND verdict = 0 GROUP BY error_type
                        UNION ALL
                        SELECT 'inference' AS kind, inference_kind AS type, COUNT(*) AS count
                        FROM cases WHERE {where} AND inference_kind IS NOT NULL GROUP BY inference_kind
                        ORDER BY count DESC, type""",
                    [*args, *args],
                )
            ]
        return {
            "run": {
                "id": run,
                "model": current["model"],
                "backend": current["backend"],
                "partial": bool(current["partial"]),
                "official": json.loads(current["official"]),
                "issues": json.loads(current["issues"]),
            },
            "summary": summary,
            "categories": categories,
            "errors": errors,
        }

    @app.get("/api/cases")
    def case_list(
        run: str,
        category: str = "",
        status: str = "",
        q: str = "",
        error: str = "",
        error_kind: str = "",
        sort: str = "id",
        page: int = Query(1, ge=1),
        limit: int = Query(30, ge=1, le=100),
    ) -> dict[str, Any]:
        filters = ["run_id = ?"]
        args = [run]
        if category:
            filters.append("category = ?")
            args.append(category)
        if status in STATUS:
            filters.append(STATUS[status])
        elif status:
            raise HTTPException(422, "未知题目状态")
        if q.strip():
            filters.append("instr(lower(case_id), lower(?)) > 0")
            args.append(q.strip())
        if error:
            filters.append("inference_kind = ?" if error_kind == "inference" else "error_type = ?")
            args.append(error)
        where = " AND ".join(filters)
        order = SORT.get(sort, SORT["id"])
        with connect(database) as connection:
            select_run(connection, run)
            count = connection.execute(f"SELECT COUNT(*) FROM cases WHERE {where}", args).fetchone()[0]
            items = connection.execute(
                f"""SELECT {LIST_FIELDS} FROM cases WHERE {where}
                    ORDER BY {order} LIMIT ? OFFSET ?""",
                [*args, limit, (page - 1) * limit],
            ).fetchall()
        return {
            "total": count,
            "page": page,
            "limit": limit,
            "items": [dict(row) for row in items],
        }

    def lookup_case(run: str, category: str, case_id: str) -> tuple[sqlite3.Row, dict[str, Any]]:
        with connect(database) as connection:
            current = select_run(connection, run)
            case = connection.execute(
                f"""SELECT {LIST_FIELDS}, result_span, score_span FROM cases
                    WHERE run_id = ? AND category = ? AND case_id = ?""",
                (run, category, case_id),
            ).fetchone()
        if case is None:
            raise HTTPException(404, "找不到此题")
        return current, dict(case)

    def read_case(span: str | None) -> dict[str, Any] | None:
        try:
            return read_span(runs, span)
        except StaleArtifactError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/case")
    def case_detail(run: str, category: str, id: str) -> dict[str, Any]:
        current, case = lookup_case(run, category, id)
        result_span, score_span = case.pop("result_span"), case.pop("score_span")
        result, score = read_case(result_span), read_case(score_span)
        entry, expected = dataset_case(current["dataset"], category, id)
        entry = entry or {}
        question = entry.get("question") or (score or {}).get("prompt")
        if isinstance(question, dict):
            question = question.get("question")
        proof = load_proof(cache, current["revision"], category, id) if case["verdict"] == 1 else None
        actual = (proof or {}).get("actual", {})
        score = score or {}
        parsed = actual.get("parsed_calls") or score.get("model_result_decoded") or score.get("decoded_result")
        return {
            "case": case,
            "question": question,
            "tools": entry.get("function"),
            "turns": timeline(result, question, parsed),
            "sources": {
                "result": source(result_span),
                "score": source(score_span),
                "dataset": Path(current["dataset"]).name if current["dataset"] else None,
            },
            "judgment": {
                "rule": None if case["prerequisite"] else RULES[rule_for(category)],
                "expected": score.get("possible_answer", expected),
                "actual": actual or parsed or score.get("last_non_fc_message"),
                "message": diagnosis(score),
                "details": score.get("error", {}).get("details") if isinstance(score.get("error"), dict) else None,
                "failed_turn": failed_turn(score),
                "proof": proof,
            },
            "inference_error": result.get("traceback") if result else None,
        }

    @app.get("/api/case/raw")
    def raw_case(run: str, category: str, id: str) -> dict[str, dict[str, Any] | None]:
        _, case = lookup_case(run, category, id)
        return {
            "result": read_case(case["result_span"]),
            "score": read_case(case["score_span"]),
        }

    if (web / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        if not (web / "index.html").is_file():
            raise HTTPException(503, "请先在 web 目录执行 npm ci && npm run build")
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def main() -> None:
    """Run the dashboard with the configured bind address and paths."""
    import uvicorn

    configure_logging()
    cfg = settings()

    parser = argparse.ArgumentParser(description="Serve the local BFCL trajectory dashboard.")
    parser.add_argument("--port", type=int, default=cfg["port"])
    parser.add_argument("--runs", type=Path, default=ROOT / cfg["runs"])
    parser.add_argument("--cache", type=Path, default=ROOT / cfg["cache"])
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.runs.resolve(), args.cache.resolve(), (ROOT / cfg["web"]).resolve()),
        host=cfg["host"],
        port=args.port,
    )


if __name__ == "__main__":
    main()
