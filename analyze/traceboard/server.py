"""Serve a local, read-only BFCL dashboard and its indexed query API."""

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .bfcl import CACHE, ROOT, RULES, dataset_case, dataset_entries, diagnosis, evidence_path, failed_turn, rule_for
from .index import COUNTS, LIST_FIELDS, StaleArtifact, connect, read_span, rebuild, source
from .trajectory import timeline


WEB = Path(__file__).resolve().parent / "web/dist"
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


def select_run(connection, run_id):
    row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "找不到此评测批次")
    return row


def load_proof(cache, revision, category, case_id):
    path = evidence_path(cache, revision)
    if not path.is_file():
        return None
    with connect(path) as connection:
        row = connection.execute(
            "SELECT payload FROM evidence WHERE category = ? AND case_id = ?", (category, case_id)
        ).fetchone()
    return json.loads(row[0]) if row else None


def create_app(runs: Path, cache: Path):
    database = cache / "index.sqlite3"
    refresh_lock = Lock()

    @asynccontextmanager
    async def lifespan(_app):
        rebuild(runs, database)
        yield

    app = FastAPI(title="BFCL Traceboard", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/api/runs")
    def run_list():
        with connect(database) as connection:
            rows = connection.execute(
                """SELECT id, label, model, backend, partial, updated, official
                   FROM runs ORDER BY (official != '{}') DESC, partial ASC, updated DESC"""
            )
            return [{**dict(row), "official": json.loads(row["official"])} for row in rows]

    @app.post("/api/refresh")
    def refresh():
        if not refresh_lock.acquire(blocking=False):
            raise HTTPException(409, "正在刷新索引")
        try:
            count = rebuild(runs, database)
            dataset_entries.cache_clear()
        except StaleArtifact as error:
            raise HTTPException(409, str(error)) from error
        finally:
            refresh_lock.release()
        return {"runs": count}

    @app.get("/api/overview")
    def overview(run: str, category: str = ""):
        with connect(database) as connection:
            current = select_run(connection, run)
            categories = [
                dict(row) for row in connection.execute(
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
            summary = dict(connection.execute(
                f"SELECT {COUNTS} FROM cases WHERE {where}", args,
            ).fetchone())
            errors = [
                dict(row) for row in connection.execute(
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
                "id": run, "model": current["model"], "backend": current["backend"],
                "partial": bool(current["partial"]), "official": json.loads(current["official"]),
                "issues": json.loads(current["issues"]),
            },
            "summary": summary, "categories": categories, "errors": errors,
        }

    @app.get("/api/cases")
    def case_list(
        run: str, category: str = "", status: str = "", q: str = "",
        error: str = "", error_kind: str = "", sort: str = "id",
        page: int = Query(1, ge=1), limit: int = Query(30, ge=1, le=100),
    ):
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
        return {"total": count, "page": page, "limit": limit, "items": [dict(row) for row in items]}

    def lookup_case(run, category, case_id):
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

    def read_case(span):
        try:
            return read_span(runs, span)
        except StaleArtifact as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/case")
    def case_detail(run: str, category: str, id: str):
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
    def raw_case(run: str, category: str, id: str):
        _, case = lookup_case(run, category, id)
        return {"result": read_case(case["result_span"]), "score": read_case(case["score_span"])}

    if (WEB / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        if not (WEB / "index.html").is_file():
            raise HTTPException(503, "请先在 analyze/traceboard/web 执行 npm ci && npm run build")
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the local BFCL trajectory dashboard.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    uvicorn.run(create_app(args.runs.resolve(), args.cache.resolve()), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
