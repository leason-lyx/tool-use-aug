import React, { useEffect, useState } from "react";
import {
  Activity, AlertTriangle, ArrowDownRight, ArrowUpRight, BarChart3, CheckCircle2,
  ChevronDown, ChevronLeft, ChevronRight, Layers3, Search, Target, X,
} from "lucide-react";
import { count, errorLabels, rate, statusFor, statuses, time } from "./data";

export function Status({ row }) {
  const key = statusFor(row);
  const official = key === "inference" && row.verdict != null ? (row.verdict ? "BFCL 判分通过" : "BFCL 判分失败") : null;
  return <span className={`status ${key}`} title={official || undefined}><i />{statuses[key]}</span>;
}

function Metric({ icon: Icon, label, value, detail, tone = "" }) {
  return <article className="metric">
    <div className="metric-top"><span>{label}</span><span className={`metric-icon ${tone}`}><Icon size={17} /></span></div>
    <strong>{value}</strong>
    <p>{detail}</p>
  </article>;
}

const officialLabels = {
  non_live: "Non-Live", live: "Live", irrelevance: "Hallucination (Irrelevance)",
  multi_turn: "Multi Turn", agentic: "Agentic",
};

const leaderboardGroups = [
  { label: "Web Search", heading: "Agentic", total: "Web Search Acc", fields: [
    ["Base", "Web Search Base"], ["No Snippet", "Web Search No Snippet"],
  ] },
  { label: "Memory", heading: "Agentic", total: "Memory Acc", fields: [
    ["KV", "Memory KV"], ["Vector", "Memory Vector"], ["Recursive Sum", "Memory Recursive Summarization"],
  ] },
  { label: "Multi Turn", total: "Multi Turn Acc", fields: [
    ["Base", "Multi Turn Base"], ["Miss Func", "Multi Turn Miss Func"],
    ["Miss Param", "Multi Turn Miss Param"], ["Long Context", "Multi Turn Long Context"],
  ] },
  { label: "Non-live (AST)", heading: "Single Turn", total: "Non-Live AST Acc", fields: [
    ["Simple", "Non-Live Simple AST"], ["Multiple", "Non-Live Multiple AST"],
    ["Parallel", "Non-Live Parallel AST"], ["Multiple Parallel", "Non-Live Parallel Multiple AST"],
  ] },
  { label: "Live (AST)", heading: "Single Turn", total: "Live Acc", fields: [
    ["Simple", "Live Simple AST"], ["Multiple", "Live Multiple AST"],
    ["Parallel", "Live Parallel AST"], ["Multiple Parallel", "Live Parallel Multiple AST"],
  ] },
  { label: "Hallucination Measurement", total: "Irrelevance Detection", weightedKey: "irrelevance", fields: [
    ["Irrelevance（计分）", "Irrelevance Detection"], ["Relevance（单独报告）", "Relevance Detection"],
  ] },
];

function ScoreFields({ columns, fields, className }) {
  return <dl className={className}>
    {fields.map(([label, field]) => <div key={field}>
      <dt>{label}</dt><dd>{columns[field] ?? "N/A"}</dd>
    </div>)}
  </dl>;
}

function OfficialScores({ official }) {
  const { columns, components } = official;
  if (!columns) return null;
  return <section className="panel official-panel">
    <div className="panel-heading">
      <div><h2><Target size={19} /> BFCL 榜单分项</h2><p>按 Berkeley 榜单顺序 · 数值来自本批次评分文件</p></div>
      <a className="text-button" href="https://gorilla.cs.berkeley.edu/leaderboard.html" target="_blank" rel="noreferrer">
        官网榜单 <ArrowUpRight size={14} />
      </a>
    </div>
    <div className="leaderboard-groups">
      {leaderboardGroups.map((group) => {
        const weighted = group.weightedKey && components?.find((item) => item.key === group.weightedKey);
        return <details className="leaderboard-group" key={group.total}>
          <summary>
            <span>{group.label}{group.heading && <small>{group.heading}</small>}</span>
            <span className="leaderboard-value">
              <strong>{columns[group.total] ?? "N/A"}</strong>
              {weighted && <small>Irrelevance · 权重 {weighted.weight}%</small>}
            </span>
            <ChevronDown size={15} />
          </summary>
          <ScoreFields columns={columns} fields={group.fields} className="leaderboard-subitems" />
        </details>;
      })}
    </div>
    <div className="leaderboard-extra">
      <section aria-label="Format Sensitivity">
        <h3>Format Sensitivity</h3>
        <ScoreFields columns={columns} className="official-secondary" fields={[
          ["Max Delta", "Format Sensitivity Max Delta"], ["SD", "Format Sensitivity Standard Deviation"],
        ]} />
      </section>
      <section aria-label="Latency">
        <h3>Latency (s)</h3>
        <ScoreFields columns={columns} className="official-secondary" fields={[
          ["Mean", "Latency Mean (s)"], ["SD", "Latency Standard Deviation (s)"], ["P95", "Latency 95th Percentile (s)"],
        ]} />
      </section>
    </div>
    {components?.length > 0 && <details className="overall-formula">
      <summary>本地总分的计算</summary>
      <p>本批次的 Overall Acc 按以下五项加权，直接读取打分器输出的总分。</p>
      <dl>
        {components.map((item) => <div key={item.key} title={`来源 ${item.file}`}>
          <dt>{officialLabels[item.key]}</dt>
          <dd><strong>{item.score ?? "N/A"}</strong><small>权重 {item.weight}%</small></dd>
        </div>)}
      </dl>
    </details>}
  </section>;
}

function CategoryChart({ categories, category, setCategory, filterFailures }) {
  const scored = categories.filter((row) => !row.category.endsWith("_prereq"));
  const rows = scored.sort((a, b) => (a.scored ? a.passed / a.scored : 2) - (b.scored ? b.passed / b.scored : 2));
  return <section className="panel chart-panel">
    <div className="panel-heading">
      <div><h2><BarChart3 size={19} /> 题型通过率</h2><p>按通过率从低到高 · 点击题型筛选题目</p></div>
      <span className="quiet-chip">{count(rows.length)} 个题型</span>
    </div>
    <div className="chart-head"><span>题型</span><span className="chart-axis"><b>0%</b><b>50%</b><b>100%</b></span><span>通过 / 已评分</span><span>失败</span></div>
    <div className="category-scroll" aria-label="各题型通过率">
      {rows.length === 0 && <p className="empty">暂无题型记录</p>}
      {rows.map((row) => <div className={`category-row ${category === row.category ? "selected" : ""}`} key={row.category}>
        <button className="category-button" onClick={() => setCategory(row.category)} aria-pressed={category === row.category}>
          <span className="mono category-name" title={row.category}>{row.category}</span>
          <span className="bar-track" aria-label={rate(row.passed, row.scored)}>
            {row.scored > 0 && <span style={{ width: rate(row.passed, row.scored) }} className="bar-fill" />}
          </span>
          <span className="rate-cell">
            <strong>{rate(row.passed, row.scored)}</strong>
            <small>{row.scored ? `${count(row.passed)} / ${count(row.scored)}` : "未评分"}</small>
          </span>
        </button>
        <button className="failure-link" disabled={!row.failed} onClick={() => filterFailures(row.category)}
          aria-label={`${row.category} 的 ${row.failed} 道失败题`}>{row.scored ? count(row.failed) : "—"}</button>
      </div>)}
    </div>
  </section>;
}

function ErrorList({ errors, category, setError }) {
  const [expanded, setExpanded] = useState(false);
  const visible = expanded ? errors : errors.slice(0, 6);
  return <section className="panel error-panel">
    <div className="panel-heading">
      <div><h2><Activity size={19} /> Bad case 分布</h2>
        <p>{category || "当前批次"} · 按错误类型定位样本</p></div>
      <span className="quiet-chip">{count(errors.length)} 种</span>
    </div>
    {errors.length === 0 && <p className="empty">当前题型暂无判分失败或推理异常记录</p>}
    <div className="error-scroll">
      {visible.map((error) => <button className="error-row" key={`${error.kind}:${error.type}`} onClick={() => setError(error)}>
        <span className={`error-icon ${error.kind}`}><ArrowDownRight size={15} /></span>
        <span className="error-name">
          <strong>{errorLabels[error.type] || error.type}</strong>
          {errorLabels[error.type] && <small className="mono" title={error.type}>{error.type}</small>}
        </span>
        <span className="error-count">{count(error.count)}</span><ChevronRight size={15} className="muted" />
      </button>)}
    </div>
    {errors.length > 6 && <button className="text-button expand-errors" onClick={() => setExpanded(!expanded)}>
      {expanded ? "收起错误类型" : `查看全部 ${errors.length} 种错误`}
    </button>}
  </section>;
}

export function Overview({ data, category, setCategory, filterFailures, setError }) {
  const { run, summary: s, categories, errors } = data;
  return <>
    <header className="view-header">
      <div><h1>评测概览</h1>
        <div className="run-meta">
          <span>{run.model || run.id}</span>{run.backend && <span className="quiet-chip">{run.backend}</span>}
          {run.partial && <span className="quiet-chip amber">中间产物</span>}
        </div>
      </div>
      {category && <button className="filter-pill" onClick={() => setCategory("")} title="清除题型筛选">
        <span className="mono">{category}</span><X size={15} />
      </button>}
    </header>
    <div className="metrics">
      <Metric icon={Target} label="BFCL 本地总分" value={run.official.overall || "—"}
        detail={run.official.overall ? "当前批次 · Overall Acc" : "等待评分汇总"} tone="teal" />
      <Metric icon={CheckCircle2} label="题目通过率" value={rate(s.passed, s.scored)}
        detail={s.scored ? `${count(s.passed)} 通过 / ${count(s.scored)} 已评分` : "当前范围暂无官方判定"} tone="mint" />
      <Metric icon={Layers3} label="已生成题目" value={count(s.generated)}
        detail={`计划 ${count(s.total)} 题${s.prerequisites ? ` · 另有 ${s.prerequisites} 条 Memory 前置` : ""}`} tone="blue" />
      <Metric icon={AlertTriangle} label="推理异常" value={count(s.inference_errors)}
        detail={s.inference_errors ? "可在 Bad case 列表筛选" : "当前范围暂无记录"} tone="amber" />
    </div>
    {run.issues.length > 0 && <details className="data-notice"><summary>{run.issues.length} 条产物校验提示</summary>
      <ul>{run.issues.map((issue, i) => <li key={i}>{issue}</li>)}</ul></details>}
    <OfficialScores official={run.official} />
    <div className="insights">
      <CategoryChart categories={categories} category={category || ""} setCategory={setCategory} filterFailures={filterFailures} />
      <ErrorList errors={errors} category={category} setError={setError} />
    </div>
  </>;
}

export function Cases({ filters, categories, resource, update, openCase }) {
  const [search, setSearch] = useState(filters.q || "");
  useEffect(() => setSearch(filters.q || ""), [filters.q]);
  const { data, error, loading } = resource;
  const page = Number(filters.page || 1);
  const pages = data ? Math.max(1, Math.ceil(data.total / data.limit)) : 1;
  return <section id="cases" className="panel cases-panel">
    <div className="panel-heading">
      <div><h2><Layers3 size={19} /> 题目浏览</h2><p>{data ? `${count(data.total)} 条匹配记录` : "按题号、题型或判定筛选"}</p></div>
    </div>
    <div className="filters">
      <form className="search" onSubmit={(event) => { event.preventDefault(); update({ q: search }); }}>
        <Search size={17} />
        <input aria-label="搜索题目 ID" placeholder="搜索题目 ID" value={search} onChange={(event) => setSearch(event.target.value)} />
        {search && <button type="button" className="icon-button" aria-label="清除搜索" onClick={() => { setSearch(""); update({ q: "" }); }}><X size={16} /></button>}
      </form>
      <select aria-label="题型" value={filters.category || ""} onChange={(event) => update({ category: event.target.value, error: "", error_kind: "" })}>
        <option value="">全部题型</option>
        {categories.map((row) => <option key={row.category} value={row.category}>{row.category}</option>)}
      </select>
      <select aria-label="状态" value={filters.status || ""} onChange={(event) => update({ status: event.target.value, error: "", error_kind: "" })}>
        <option value="">全部状态</option>
        {Object.entries(statuses).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select>
      <select aria-label="排序" value={filters.sort || "id"} onChange={(event) => update({ sort: event.target.value })}>
        <option value="id">题号排序</option><option value="latency">耗时最高</option>
        <option value="steps">步骤最多</option><option value="tokens">输出 Token 最多</option>
      </select>
      {filters.error && <button className="filter-pill" onClick={() => update({ error: "", error_kind: "", status: "" })}>
        {errorLabels[filters.error] || filters.error}<X size={15} />
      </button>}
      {Boolean(filters.category || filters.status || filters.q || filters.error) &&
        <button className="text-button" onClick={() => update({ category: "", status: "", q: "", error: "", error_kind: "" })}>重置筛选</button>}
    </div>
    {error && <p className="empty error-text">{error}</p>}
    {loading && <p className="empty" role="status">正在加载题目…</p>}
    {data && (data.items.length ? <div className="table-wrap">
      <table>
        <thead><tr><th>题目 ID</th><th>题型</th><th>状态</th><th>失败或异常类型</th><th className="number">轮次 / 步骤</th><th className="number">推理耗时</th><th aria-label="打开轨迹" /></tr></thead>
        <tbody>{data.items.map((row) => <tr key={`${row.category}:${row.case_id}`} onClick={() => openCase(row)}>
          <td><button className="case-link mono" onClick={(event) => { event.stopPropagation(); openCase(row); }}>{row.case_id}</button></td>
          <td className="mono muted">{row.category}</td><td><Status row={row} /></td>
          <td className="muted" title={row.inference_kind || row.error_type}>{errorLabels[row.inference_kind || row.error_type] || row.error_type || "—"}</td>
          <td className="number">{row.turns == null ? "—" : `${row.turns} / ${row.steps}`}</td>
          <td className="number">{time(row.latency)}</td><td><ChevronRight size={16} className="muted" /></td>
        </tr>)}</tbody>
      </table>
    </div> : <p className="empty">没有匹配的题目</p>)}
    {data && pages > 1 && <div className="pagination">
      <span>第 {page} / {pages} 页</span>
      <button className="icon-button" aria-label="上一页" disabled={page <= 1} onClick={() => update({ page: page - 1 })}><ChevronLeft size={18} /></button>
      <button className="icon-button" aria-label="下一页" disabled={page >= pages} onClick={() => update({ page: page + 1 })}><ChevronRight size={18} /></button>
    </div>}
  </section>;
}
