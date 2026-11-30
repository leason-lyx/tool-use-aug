import React, { useState } from "react";
import {
  ArrowLeft, ArrowUpRight, Check, ChevronLeft, ChevronRight, CircleAlert, Code2,
  Copy, Gavel, MessagesSquare, Terminal, Wrench,
} from "lucide-react";
import { count, errorLabels, time, useResource } from "./data";
import { Status } from "./Overview";

const roles = {
  user: "用户输入", assistant: "模型回复", system: "系统消息",
  inference_input: "实际发送的 Prompt", handler_log: "解析日志", tool: "工具返回",
  tool_call: "解析后的工具调用", state_info: "工具状态", inference_error: "推理异常",
};

function plain(value) {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

function Content({ value, limit = 660 }) {
  const [expanded, setExpanded] = useState(false);
  if (value == null) return <p className="empty-inline">未记录</p>;
  const text = plain(value);
  const long = text.length > limit;
  return <div className="content">
    <pre>{long && !expanded ? `${text.slice(0, limit)}…` : text || "（空）"}</pre>
    {long && <button className="text-button" onClick={() => setExpanded(!expanded)}>
      {expanded ? "收起内容" : `展开全部（${count(text.length)} 字符）`}
    </button>}
  </div>;
}

function Fold({ label, value, open = false, children }) {
  return <details className="fold" open={open || undefined}>
    <summary>{label}</summary>
    {children || <Content value={value} />}
  </details>;
}

function Event({ event }) {
  const { role, step, content, model_response_decoded: decoded } = event;
  const taggedCall = role === "handler_log" && Array.isArray(decoded) && decoded.length > 0;
  const kind = taggedCall ? "tool_call" : role;
  const title = roles[kind] || kind || "日志记录";
  const value = taggedCall ? decoded : content;
  const closed = ["system", "state_info", "inference_input", "handler_log"].includes(kind);
  const heading = <span className="event-meta">
    <span className={`event-tag ${kind}`}>{title}</span>
    {step != null && <small>步骤 {step + 1}</small>}
    {event.class_name && <small className="mono">{event.class_name}</small>}
    {event.origin === "dataset" && <small>来自题库</small>}
  </span>;

  if (closed) return <details className={`event quiet-event ${kind}`}>
    <summary>{heading}</summary><Content value={value} />
  </details>;
  return <article className={`event ${kind}`}>
    <div className="event-heading">{heading}</div>
    <Content value={value} />
    {event.reasoning_content && <Fold label="已记录的 reasoning_content" value={event.reasoning_content} />}
  </article>;
}

function Provenance({ data }) {
  const entries = [["轨迹", data.sources.result], ["评分", data.sources.score]];
  return <div className="provenance">
    {entries.filter(([, source]) => source).map(([name, source]) =>
      <div key={name}><span>{name}</span><code title={source.file}>{source.file} · L{source.line}</code></div>
    )}
  </div>;
}

function Judgment({ data, goToTurn }) {
  const { case: row, judgment, inference_error: inference } = data;
  const proof = judgment.proof;
  const result = row.verdict == null ? (row.prerequisite ? "Memory 前置记录" : "未评分") : (row.verdict ? "通过" : "失败");
  return <aside className="panel judge">
    <div className="panel-heading"><div><h2><Gavel size={18} /> 判分依据</h2><p>BFCL 判定与可核验的证据</p></div></div>
    <div className="judge-content">
      <div className={`verdict ${row.verdict == null ? "" : row.verdict ? "pass" : "fail"}`}>
        {row.verdict === 1 ? <Check size={19} /> : <Gavel size={18} />}
        <div><strong>{result}</strong><small>{row.verdict == null ? "暂无官方逐题判定" : "BFCL 官方判定"}</small></div>
        {row.verdict != null && <b>{row.verdict} / 1</b>}
      </div>
      {judgment.rule && <p className="rule">{judgment.rule}</p>}
      {row.verdict === 1 && <div className={`proof ${proof?.passed ? "verified" : ""}`}>
        {proof?.passed ? <><Check size={16} /> 固定版本 BFCL 离线复核通过</> :
          <><CircleAlert size={16} /> 根据评分覆盖与失败明细确认通过{proof ? " · 离线复核结果不同" : ""}</>}
      </div>}
      {inference && <div className="inference-note">
        <strong>{errorLabels[row.inference_kind] || "推理异常"}</strong>
        <Fold label="展开推理异常堆栈" value={inference} />
      </div>}
      {judgment.message && <div className="judge-message"><Content value={judgment.message} limit={340} /></div>}
      {judgment.failed_turn != null && judgment.failed_turn < data.turns.length && <button className="button jump" onClick={() => goToTurn(judgment.failed_turn)}>
        跳到第 {judgment.failed_turn + 1} 轮 <ArrowUpRight size={16} />
      </button>}
      {proof?.turn_checks?.length > 0 && <Fold label="各轮通过条件">
        <div className="turn-checks">{proof.turn_checks.map((item) =>
          <button className="check-row" key={item.turn} disabled={item.turn >= data.turns.length} onClick={() => goToTurn(item.turn)}>
            <Check size={15} /><strong>第 {item.turn + 1} 轮</strong>
            {item.expected_calls === 0 ? "无需工具调用" : "状态与工具返回匹配"}<ChevronRight size={14} />
          </button>
        )}</div>
      </Fold>}
      {proof?.actual?.matched_answers?.length > 0 && <Fold label="命中的可接受答案" value={proof.actual.matched_answers} open />}
      {judgment.expected != null && <Fold label="预期答案 / 允许的调用" value={judgment.expected} />}
      {judgment.actual != null && <Fold label="实际判分输入" value={judgment.actual} />}
      {judgment.details != null && <Fold label="官方检查差异" value={judgment.details} />}
      <Provenance data={data} />
    </div>
  </aside>;
}

function ToolList({ tools }) {
  if (!Array.isArray(tools) || tools.length === 0) return <Content value={tools} />;
  return <div className="tool-list">{tools.map((tool, index) =>
    <Fold key={index} label={tool.name || tool.function?.name || `工具 ${index + 1}`} value={tool} />
  )}</div>;
}

function Raw({ url, revision }) {
  const { data, error, loading } = useResource(url, revision);
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(plain(data));
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };
  if (loading) return <p className="empty">正在读取原始 JSON…</p>;
  if (error) return <p className="empty error-text">{error}</p>;
  if (!data) return null;
  return <div className="tab-content">
    <button className="button raw-copy" onClick={copy}>{copied ? <Check size={16} /> : <Copy size={16} />}{copied ? "已复制" : "复制 JSON"}</button>
    <Fold label="原始生成记录" value={data.result} />
    <Fold label="官方评分记录" value={data.score} />
  </div>;
}

export function Detail({ data, back, previous, next, rawUrl, revision }) {
  const [turn, setTurn] = useState(0);
  const [tab, setTab] = useState("trace");
  const row = data.case;
  const turnEvents = data.turns[turn] || [];
  const goToTurn = (index) => {
    setTurn(index);
    setTab("trace");
    requestAnimationFrame(() => document.getElementById("turn-start")?.scrollIntoView({ block: "nearest" }));
  };
  return <>
    <div className="detail-nav">
      <button className="text-button back" onClick={back}><ArrowLeft size={17} /> 返回题目列表</button>
      <div><button className="button" onClick={previous} disabled={!previous}><ChevronLeft size={16} />上一题</button>
        <button className="button" onClick={next} disabled={!next}>下一题<ChevronRight size={16} /></button></div>
    </div>
    <header className="view-header detail-header">
      <div><span className="mono muted">{row.category}</span><h1>{row.case_id}</h1>
        <div className="run-meta"><Status row={row} />
          <span>{row.turns ?? "—"} 轮 · {row.steps ?? "—"} 步</span>
          <span>{time(row.latency)}</span>
          <span>Token 输入 {count(row.input_tokens)} / 输出 {count(row.output_tokens)}</span>
        </div>
      </div>
    </header>
    <div className="detail-layout">
      <section className="panel trace-panel">
        <div className="tabs" role="tablist" aria-label="单题详情">
          <button role="tab" aria-selected={tab === "trace"} onClick={() => setTab("trace")}><MessagesSquare size={17} /> 轨迹</button>
          <button role="tab" aria-selected={tab === "tools"} onClick={() => setTab("tools")}><Wrench size={17} /> 题目与工具</button>
          <button role="tab" aria-selected={tab === "raw"} onClick={() => setTab("raw")}><Code2 size={18} /> 原始 JSON</button>
        </div>
        {tab === "trace" && <div role="tabpanel" className="trace-body">
          {data.turns.length > 1 && <nav className="turns" aria-label="选择对话轮次">
            {data.turns.map((events, index) =>
              <button key={index} aria-pressed={turn === index} onClick={() => goToTurn(index)}>
                第 {index + 1} 轮 {judgmentMarker(index, data.judgment.failed_turn)}
                <small>{events.filter((event) => event.role === "assistant").length} 次模型回复</small>
              </button>
            )}
          </nav>}
          {turnEvents.length === 0 ? <p className="empty">这道题没有可用的生成轨迹</p> :
            <div className="event-list" key={turn}>
              <div className="turn-heading" id="turn-start"><Terminal size={17} /><h2>第 {turn + 1} 轮</h2>
                {data.judgment.failed_turn === turn && <span className="quiet-chip amber">判分定位</span>}
              </div>
              {turnEvents.map((event, index) => <Event event={event} key={index} />)}
            </div>}
        </div>}
        {tab === "tools" && <div role="tabpanel" className="tab-content">
          <Fold label="题目原文" value={data.question} open />
          <h2 className="tool-title">题库工具定义 {Array.isArray(data.tools) && <span className="quiet-chip">{data.tools.length}</span>}</h2>
          <ToolList tools={data.tools} />
        </div>}
        {tab === "raw" && <div role="tabpanel"><Raw url={rawUrl} revision={revision} /></div>}
      </section>
      <Judgment data={data} goToTurn={goToTurn} />
    </div>
  </>;
}

function judgmentMarker(turn, failedTurn) {
  return turn === failedTurn ? <CircleAlert size={14} className="error-text" aria-label="判分定位" /> : null;
}
