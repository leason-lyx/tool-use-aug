import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { GitFork, RefreshCw } from "lucide-react";
import { Detail } from "./Detail";
import { Cases, Overview } from "./Overview";
import { query, request, useLocation, useResource } from "./data";
import "./style.css";

function App() {
  const [route, navigate] = useLocation();
  const [revision, setRevision] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState("");
  const returnPosition = useRef(null);
  const runs = useResource("/api/runs", revision);
  const run = route.run || runs.data?.[0]?.id;
  const scope = run ? { run, category: route.category } : null;
  const overview = useResource(scope ? query("/api/overview", scope) : null, revision);
  const filters = { ...scope, status: route.status, q: route.q, error: route.error,
    error_kind: route.error_kind, sort: route.sort, page: route.page };
  const cases = useResource(scope ? query("/api/cases", filters) : null, revision);
  const selection = run && route.case ? { run, category: route.caseCategory, id: route.case } : null;
  const detail = useResource(selection ? query("/api/case", selection) : null, revision);
  const openCase = (row) => {
    if (!route.case) returnPosition.current = window.scrollY;
    navigate({ case: row.case_id, caseCategory: row.category });
    window.scrollTo(0, 0);
  };
  const back = () => navigate({ case: "", caseCategory: "" });
  useEffect(() => {
    if (!selection && returnPosition.current !== null && cases.data) {
      window.scrollTo(0, returnPosition.current);
      returnPosition.current = null;
    }
  }, [Boolean(selection), cases.data]);

  function updateFilter(changes, scrollToList = false) {
    navigate({ page: "", ...changes });
    if (scrollToList) requestAnimationFrame(() => document.getElementById("cases")?.scrollIntoView({ behavior: "smooth" }));
  }

  async function refresh() {
    setRefreshing(true);
    setRefreshError("");
    try {
      await request("/api/refresh", { method: "POST" });
      setRevision((value) => value + 1);
    } catch (error) {
      setRefreshError(error.message);
    } finally {
      setRefreshing(false);
    }
  }

  const currentIndex = cases.data?.items.findIndex((row) => row.case_id === route.case && row.category === route.caseCategory) ?? -1;
  const previous = currentIndex > 0 && cases.data.items[currentIndex - 1];
  const next = currentIndex >= 0 && cases.data.items[currentIndex + 1];
  return <>
    <header className="topbar">
      <div className="topbar-inner">
        <button className="brand" onClick={() => { back(); window.scrollTo(0, 0); }}>
          <span className="brand-icon"><GitFork size={20} /></span>
          <span>BFCL 轨迹看板</span>
        </button>
        <div className="topbar-controls">
          <select aria-label="评测批次" value={run || ""} onChange={(event) => {
            navigate({ run: event.target.value, category: "", status: "", q: "", error: "", error_kind: "", page: "", case: "", caseCategory: "" });
            returnPosition.current = null;
            window.scrollTo(0, 0);
          }}>
            {!runs.data?.length && <option value="">{runs.loading ? "正在读取批次…" : "暂无评测批次"}</option>}
            {run && runs.data?.length > 0 && !runs.data.some((item) => item.id === run) && <option value={run}>{run}</option>}
            {runs.data?.map((item) => <option value={item.id} key={item.id}>
              {item.partial ? `中间产物 · ${item.label}` : item.label}
            </option>)}
          </select>
          <button className="button" onClick={refresh} disabled={refreshing}>
            <RefreshCw size={16} className={refreshing ? "spinning" : ""} /> <span>{refreshing ? "刷新中" : "刷新数据"}</span>
          </button>
        </div>
      </div>
    </header>
    <main>
      {refreshError && <p className="data-notice error-text" role="alert">{refreshError}</p>}
      {runs.error && <p className="empty error-text" role="alert">{runs.error}</p>}
      {runs.data?.length === 0 && <p className="panel empty">暂无带题目清单的 BFCL 评测批次。新增产物后可刷新数据。</p>}
      {selection ? <>
        {!detail.data && <div className="panel empty">
          {detail.error ? <p className="error-text">{detail.error}</p> : "正在读取单题轨迹…"}
          <button className="text-button back" onClick={back}>返回题目列表</button>
        </div>}
        {detail.data && <Detail key={query("", selection)} data={detail.data} back={back}
          previous={previous ? () => openCase(previous) : null} next={next ? () => openCase(next) : null}
          rawUrl={query("/api/case/raw", selection)} revision={revision} />}
      </> : <>
        {overview.error && <p className="panel empty error-text">{overview.error}</p>}
        {(runs.loading || overview.loading) && <p className="panel empty" role="status">正在读取评测数据…</p>}
        {overview.data && <Overview data={overview.data} category={route.category}
          setCategory={(category) => updateFilter({ category, error: "", error_kind: "" })}
          filterFailures={(category) => updateFilter({ category, status: "failed", error: "", error_kind: "" }, true)}
          setError={(error) => updateFilter({ status: error.kind === "inference" ? "inference" : "failed", error: error.type, error_kind: error.kind }, true)} />}
        {scope && !overview.error && <Cases filters={filters} categories={overview.data?.categories || []}
          resource={cases} update={updateFilter} openCase={openCase} />}
      </>}
    </main>
  </>;
}

createRoot(document.getElementById("root")).render(<App />);
