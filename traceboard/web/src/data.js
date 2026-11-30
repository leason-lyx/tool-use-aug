import { useEffect, useState } from "react";

export const count = (value) => value == null ? "—" : new Intl.NumberFormat("en-US").format(value);
export const rate = (passed, scored) => scored ? `${(passed / scored * 100).toFixed(2)}%` : "—";
export const time = (value) => value == null ? "—" : `${value.toFixed(1)} s`;

export const statuses = {
  passed: "通过",
  failed: "判分失败",
  inference: "推理异常",
  unscored: "未评分",
  missing: "缺少生成记录",
  prerequisite: "Memory 前置记录",
};

export const errorLabels = {
  "ast_decoder:decoder_failed": "输出无法解析",
  "ast_decoder:decoder_wrong_output_format": "工具调用格式错误",
  "multi_turn:force_terminated": "模型提前终止",
  "multi_turn:instance_state_mismatch": "工具状态不一致",
  "multi_turn:execution_response_mismatch": "工具返回不匹配",
  "multi_turn:empty_turn_model_response": "该轮缺少工具调用",
  "multi_turn:irrelevance_error:decoder_success": "不应调用时调用了工具",
  "multi_turn:inference_error": "推理阶段出错",
  "agentic:answer_not_found": "最终回复未命中答案",
  "agentic:no_last_message": "缺少最终回复",
  "agentic:inference_error": "推理阶段出错",
  "irrelevance_error:decoder_success": "不应调用时调用了工具",
  "relevance_error:decoder_failed": "缺少可解析的工具调用",
  "value_error:string": "字符串参数值不匹配",
  "context_length_exceeded": "超过上下文长度",
  "malformed_tool_call": "工具调用结构不完整",
  "out_of_memory": "显存不足",
  "connection_error": "推理连接错误",
  "timeout": "推理超时",
  "rate_limit": "请求速率受限",
  "http_error": "推理 HTTP 错误",
  "other_inference_error": "其他推理异常",
  "unspecified": "未记录错误类型",
};

export function statusFor(row) {
  if (row.inference_kind) return "inference";
  if (!row.generated) return "missing";
  if (row.prerequisite) return "prerequisite";
  if (row.verdict === 1) return "passed";
  if (row.verdict === 0) return "failed";
  return "unscored";
}

export function query(path, params) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") search.set(key, value);
  }
  return `${path}?${search}`;
}

export async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : `请求失败（${response.status}）`);
  }
  return data;
}

export function useResource(url, revision = 0) {
  const [state, setState] = useState({});
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    request(url, { signal: controller.signal }).then(
      (data) => setState({ url, revision, data }),
      (error) => {
        if (error.name !== "AbortError") setState({ url, revision, error: error.message });
      },
    );
    return () => controller.abort();
  }, [url, revision]);
  if (state.url === url && state.revision === revision) return state;
  return { loading: Boolean(url) };
}

function readLocation() {
  return Object.fromEntries(new URLSearchParams(window.location.search));
}

export function useLocation() {
  const [location, setLocation] = useState(readLocation);
  useEffect(() => {
    const onPop = () => setLocation(readLocation());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  const navigate = (patch, replace = false) => {
    const next = { ...readLocation(), ...patch };
    for (const key of Object.keys(next)) {
      if (next[key] === undefined || next[key] === null || next[key] === "" || next[key] === 1) delete next[key];
    }
    window.history[replace ? "replaceState" : "pushState"](null, "", query("/", next));
    setLocation(next);
  };
  return [location, navigate];
}
